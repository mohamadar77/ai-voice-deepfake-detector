"""The training treatment I2'' (design 4.2, #84). Made-up audio only."""

from __future__ import annotations

import dataclasses
import inspect
from pathlib import Path

import numpy as np
import pytest
import yaml

from voice_detector import edge_policy as ep
from voice_detector.crop_policy import crop_rng

pytest.importorskip("librosa")

ROOT = Path(__file__).resolve().parents[1]
TREATMENT = ROOT / "configs" / "silence" / "edge_policy.yaml"
SR = 16000
LENGTH = 64000
FADE = 160


@pytest.fixture
def settings() -> ep.TreatmentSettings:
    return ep.load_treatment_settings(TREATMENT, sample_rate_hz=SR)


@pytest.fixture
def pool() -> ep.RoomTonePool:
    rng = np.random.default_rng(3)
    segments = [rng.normal(0, 1e-4, n).astype(np.float32) for n in (4000, 9000, 70000)]
    return ep.RoomTonePool(segments, sha256="0" * 64, fade=FADE)


def speech(core: float, lead: float = 0.5, trail: float = 0.4, *, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a, b, c = (int(round(v * SR)) for v in (lead, core, trail))
    wave = rng.normal(0, 1e-4, a + b + c)
    wave[a : a + b] += 0.3 * np.sin(2 * np.pi * 220 * np.arange(b) / SR)
    return wave.astype(np.float32)


def fixed_plan(monkeypatch, share: float, lead_fraction: float = 0.5, side: str = "start"):
    """Make every draw of the plan the given one; filler draws stay random."""

    class Draws:
        def __init__(self) -> None:
            self.rng = np.random.default_rng(1)

        def uniform(self, low: float, high: float) -> float:
            return share

        def random(self) -> float:
            return lead_fraction

        def integers(self, *args):
            if args == (len(ep.SIDES),):
                return ep.SIDES.index(side)
            return self.rng.integers(*args)

    return Draws()


def test_the_committed_values_are_the_recorded_ones():
    assert yaml.safe_load(TREATMENT.read_text(encoding="utf-8")) == {
        "version": "edge-policy-v1",
        "declared_on": "2026-12-30",
        "sample_rate_hz": 16000,
        "cut": {"top_db": 30.0, "frame_length": 400, "hop_length": 160, "min_core_seconds": 0.3},
        "pool": {"min_segment_seconds": 0.25},
        "crossfade_seconds": 0.01,
        "window_seconds": 4.0,
        "max_non_speech_share": 0.65,
    }


@pytest.mark.parametrize(
    "change",
    [{"seed": 1}, {"version": "edge-policy-v2"}, {"max_non_speech_share": 1.0}, {"cut": {}}],
)
def test_settings_with_an_unknown_or_wrong_value_are_refused(tmp_path, change):
    raw = {**yaml.safe_load(TREATMENT.read_text(encoding="utf-8")), **change}
    path = tmp_path / "edge_policy.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError):
        ep.load_treatment_settings(path, sample_rate_hz=SR)


def test_no_label_id_or_row_can_reach_the_treatment():
    for function in (ep.treat_window, ep.clip_plan, ep.plan_window, ep.natural_unit, ep.cut_edges):
        names = set(inspect.signature(function).parameters)
        assert names <= {"waveform", "rng", "pool", "settings", "core_samples"} | {
            "crop_rng",
            "n_samples",
        }


# 4800 samples is the shortest usable core; the rest straddle budgets and the window.
CORES = (4800, 4801, 22399, 22400, 22401, 40000, 63999, 64000, 64001, 90000)
SHARES = (0.0, 1e-9, 0.3, 0.65)


@pytest.mark.parametrize("share", SHARES)
@pytest.mark.parametrize("core", CORES)
def test_the_plan_fills_exactly_one_window(settings, monkeypatch, core, share):
    for side in ep.SIDES:
        plan = ep.plan_window(core, fixed_plan(monkeypatch, share, 0.3, side), settings)
        piece = plan.core_to - plan.core_from
        unit = plan.lead + piece + plan.trail
        assert plan.core_from >= 0 and plan.core_to <= core and min(plan.lead, plan.trail) >= 0
        assert unit <= LENGTH
        if core < plan.budget:
            assert piece == core
            assert plan.lead == round(0.3 * (plan.lead + plan.trail))
        else:
            assert unit == LENGTH and piece == plan.budget
            # The kept side: the real start or end, with all the filler beside it.
            assert (plan.core_from, plan.trail) == (0, 0) if side == "start" else (
                plan.core_to,
                plan.lead,
            ) == (core, 0)


@pytest.mark.parametrize("share", SHARES)
@pytest.mark.parametrize("seconds", [0.35, 1.0, 1.4, 3.9, 4.0, 4.5, 6.0])
def test_a_treated_window_is_exactly_four_seconds(settings, pool, monkeypatch, seconds, share):
    treated = ep.treat_window(speech(seconds), fixed_plan(monkeypatch, share), pool, settings)
    record = treated.record
    assert treated.window.size == LENGTH
    piece = record.source_stop - record.source_start
    assert treated.unit.size == record.unit_samples == record.plan.lead + piece + record.plan.trail
    np.testing.assert_array_equal(treated.window, ep.tile_to(treated.unit, LENGTH))
    assert record.tiles == LENGTH / record.unit_samples


def test_the_core_starts_and_ends_mid_crossfade(settings, pool, monkeypatch):
    clip = speech(1.0)
    treated = ep.treat_window(clip, fixed_plan(monkeypatch, 0.5), pool, settings)
    record = treated.record
    assert record.plan.lead and record.plan.trail
    assert record.core_start == record.plan.lead + 80
    assert record.core_stop == record.plan.lead + (record.source_stop - record.source_start) - 80
    # Between the two crossfades the clip's own samples are untouched.
    inner = clip[record.source_start + FADE : record.source_stop - FADE]
    start = record.plan.lead + FADE
    np.testing.assert_array_equal(treated.unit[start : start + inner.size], inner)


def test_without_filler_there_is_no_junction(settings, pool, monkeypatch):
    clip = speech(1.0)
    treated = ep.treat_window(clip, fixed_plan(monkeypatch, 0.0), pool, settings)
    record = treated.record
    np.testing.assert_array_equal(treated.unit, clip[record.source_start : record.source_stop])
    assert (record.core_start, record.core_stop) == (0, treated.unit.size)
    assert record.segment_samples == ()


def test_a_long_core_is_cut_unless_it_is_exactly_the_budget(settings, pool, monkeypatch):
    long = ep.treat_window(speech(6.0), fixed_plan(monkeypatch, 0.25), pool, settings)
    assert long.record.cut_at_edge
    core = ep.cut_edges(speech(2.0), settings).core.size
    exact = ep.treat_window(
        speech(2.0), fixed_plan(monkeypatch, 1 - core / LENGTH), pool, settings
    )
    assert exact.record.plan.budget == core and not exact.record.cut_at_edge


@pytest.mark.parametrize("seconds", [0.5, 0.9, 1.3, 1.7, 2.1, 2.9])
def test_a_partial_last_tile_counts_as_cut_only_inside_the_core(
    settings, pool, monkeypatch, seconds
):
    record = ep.treat_window(
        speech(seconds), fixed_plan(monkeypatch, 0.2), pool, settings
    ).record
    rest = LENGTH % record.unit_samples
    assert record.cut_at_edge == (record.core_start < rest < record.core_stop)


def test_a_short_core_is_left_to_the_caller(settings, pool):
    treated = ep.treat_window(speech(0.2), ep.training_rng(1, "a", 0), pool, settings)
    assert treated == ep.Treated(None, None, None) and treated.skipped == "short_core"


@pytest.mark.parametrize(
    "clip",
    [
        np.zeros(SR, dtype=np.float32),
        np.concatenate([speech(1.0, 0.0, 0.0), np.zeros(SR, dtype=np.float32)]),
        speech(1.0, 0.0, 0.0),
    ],
    ids=["all zeros", "trailing exact zeros", "nothing to cut"],
)
def test_edge_case_clips_give_a_finite_window(settings, pool, clip):
    treated = ep.treat_window(clip, ep.training_rng(1, "a", 0), pool, settings)
    assert treated.window.size == LENGTH and np.isfinite(treated.window).all()


def test_the_same_seed_source_repeats_and_any_other_differs(settings, pool):
    clip = speech(1.2)

    def window(rng):
        return ep.treat_window(clip, rng, pool, settings).window

    base = window(ep.training_rng(20261004, "a", 0))
    np.testing.assert_array_equal(base, window(ep.training_rng(20261004, "a", 0)))
    others = [
        ep.training_rng(20261004, "a", 1),
        ep.training_rng(20261005, "a", 0),
        ep.training_rng(20261004, "b", 0),
        ep.probe_rng(20261004, "a", 0),  # even with the same seed and number
        ep.probe_rng(20261228, "a", 0),
        ep.probe_rng(20261228, "a", 1),
    ]
    for rng in others:
        assert not np.array_equal(base, window(rng))


def test_the_treatment_and_the_crop_draw_differently():
    assert ep.training_rng(1, "a", 0).random() != crop_rng(1, "a", 0).random()


def test_the_three_draws_do_not_depend_on_the_core_length(settings):
    for clip_id in "abcdefgh":  # both sides must turn up among these
        plans = [
            ep.plan_window(n, ep.training_rng(1, clip_id, 0), settings) for n in (5000, 90000)
        ]
        assert len({(p.share, p.lead_fraction, p.side, p.budget) for p in plans}) == 1
    sides = {ep.plan_window(5000, ep.training_rng(1, c, 0), settings).side for c in "abcdefgh"}
    assert sides == set(ep.SIDES)


def tone_as_e0_ran_it(segments, n: int, rng: np.random.Generator) -> np.ndarray:
    """``RoomTonePool.tone`` as it was when E0 ran (#174)."""

    segment = segments[rng.integers(len(segments))]
    if segment.size >= n:
        start = rng.integers(segment.size - n + 1)
        return segment[start : start + n].copy()
    out = segment
    while out.size < n:
        out = ep.join([out, segment], FADE)
    return out[:n].copy()


def test_the_pool_draw_is_still_e0s_tone(pool):
    """E0's edits call ``tone``: neither its audio nor its random draws may change."""

    for n in (100, 4000, 8000, 30000, 150000):
        ours, theirs = np.random.default_rng(n), np.random.default_rng(n)
        np.testing.assert_array_equal(
            pool.tone(n, ours), tone_as_e0_ran_it(pool._segments, n, theirs)
        )
        assert ours.random() == theirs.random()


def test_the_pool_draw_is_the_tone_draw(pool):

    for n in (100, 4000, 8000, 30000):
        ours, expected = np.random.default_rng(n), np.random.default_rng(n)
        audio, size, loops = pool.draw(n, ours)
        np.testing.assert_array_equal(audio, pool.tone(n, expected))
        assert audio.size == n and (loops > 0) == (size < n)
        assert ours.random() == expected.random()


@pytest.mark.parametrize("n", [100, 64000, 64001, 100000])
def test_the_untreated_unit_is_the_crop_v2_window(n):
    clip = np.arange(n, dtype=np.float32)
    unit, start = ep.natural_unit(clip, crop_rng(1, "a", 2), LENGTH)
    if n <= LENGTH:
        assert start == 0 and unit is clip
    else:
        assert start == crop_rng(1, "a", 2).integers(0, n - LENGTH + 1)
        np.testing.assert_array_equal(unit, clip[start : start + LENGTH])


@pytest.mark.parametrize("n", [100, 30000, 64000, 90000])
def test_tiling_and_cropping_match_training(n):
    pytest.importorskip("torch")
    from voice_detector.cnn_dataset import _random_crop, repeat_pad

    clip = np.arange(n, dtype=np.float32)
    np.testing.assert_array_equal(ep.tile_to(clip, LENGTH), repeat_pad(clip, LENGTH))
    unit, _ = ep.natural_unit(clip, crop_rng(1, "a", 2), LENGTH)
    np.testing.assert_array_equal(
        ep.tile_to(unit, LENGTH), _random_crop(clip, LENGTH, crop_rng(1, "a", 2))
    )


def test_the_pool_digest_is_the_one_e0_recorded(settings):
    """The treatment's settings build the same pool as the probe settings."""

    probes = ep.load_edge_settings(
        ROOT / "configs" / "silence" / "probes.yaml", sample_rate_hz=SR
    )
    rows = [{"clip_id": "a", "label": "bonafide", "official_split": "train"}]
    kwargs = {"label": "bonafide"}
    a = ep.build_room_tone_pool(rows, lambda _: speech(1.0), settings=settings, **kwargs)
    b = ep.build_room_tone_pool(rows, lambda _: speech(1.0), settings=probes, **kwargs)
    assert a.sha256 == b.sha256
    assert dataclasses.is_dataclass(settings) and not hasattr(settings, "seed")
