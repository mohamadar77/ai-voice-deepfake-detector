"""Edge-silence edits for the development probes (#84). Made-up audio only."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest
import yaml

from voice_detector import edge_policy as ep

pytest.importorskip("librosa")

SR = 16000
SETTINGS_PATH = Path(__file__).resolve().parents[1] / "configs" / "silence" / "probes.yaml"
FADE = 160


@pytest.fixture
def settings() -> ep.EdgeSettings:
    return ep.load_edge_settings(SETTINGS_PATH, sample_rate_hz=SR)


def clip(
    lead: float = 0.8,
    core: float = 1.0,
    trail: float = 0.5,
    *,
    floor: float = 1e-4,
    pitch: float = 220.0,
    seed: int = 0,
) -> np.ndarray:
    """A tone burst between two stretches of quiet noise."""

    rng = np.random.default_rng(seed)
    a, b, c = (int(round(v * SR)) for v in (lead, core, trail))
    wave = rng.normal(0, floor, a + b + c)
    wave[a : a + b] += 0.3 * np.sin(2 * np.pi * pitch * np.arange(b) / SR)
    return wave.astype(np.float32)


def row(clip_id: str, label: str = "bonafide", **changes) -> dict:
    values = {
        "clip_id": clip_id,
        "label": label,
        "attack_id": "A01" if label == "spoof" else None,
        "official_split": "development",
        "development_role": "select",
    }
    return {**values, **changes}


def train_row(clip_id: str, label: str = "bonafide") -> dict:
    return row(clip_id, label, official_split="train", development_role=None)


def pool_of(settings, **clips: np.ndarray) -> ep.RoomTonePool:
    rows = [train_row(clip_id) for clip_id in clips]
    return ep.build_room_tone_pool(
        rows, lambda r: clips[r["clip_id"]], label="bonafide", settings=settings
    )


# -- settings ----------------------------------------------------------------


def test_the_committed_settings_are_the_designs(settings):
    assert (settings.top_db, settings.frame_length, settings.hop_length) == (30.0, 400, 160)
    assert settings.samples(settings.crossfade_seconds) == FADE
    assert settings.min_core_seconds == 0.3
    assert settings.min_segment_seconds == 0.25
    assert settings.add_seconds == 1.0
    assert settings.sample_rate_hz == SR


def test_the_probe_seed_is_no_training_seed(settings):
    study = yaml.safe_load(
        (SETTINGS_PATH.parents[1] / "cnn_study.yaml").read_text(encoding="utf-8")
    )
    seeds = study["budget"]["seeds"]
    # The design adds one more seed to the two declared here.
    assert settings.seed not in set(seeds) | {max(seeds) + 1}


def test_another_sample_rate_is_refused():
    with pytest.raises(ValueError, match="16000 Hz, not 8000 Hz"):
        ep.load_edge_settings(SETTINGS_PATH, sample_rate_hz=8000)


@pytest.mark.parametrize(
    "old, new, message",
    [
        ("silence-probes-v2", "silence-probes-v1", "v1 predates probe-dev"),
        ("seed: 20261228", "seed: 1.5", "seed must be an integer"),
        ("seed: 20261228", "seed: 20261228\nseed: 7", "duplicate key"),
        ('declared_on: "2026-12-28"\n', "", "exactly these keys"),
        ("top_db: 30.0", "top_db: true", "top_db must be a number"),
        ("add_seconds: 1.0", "add_seconds: 1.0\nextra: 1", "exactly these keys"),
        ("  hop_length: 160", "  hop: 160", "exactly these keys"),
        ("min_segment_seconds: 0.25", "min_segment_seconds: 0.02", "twice"),
        ("crossfade_seconds: 0.01", "crossfade_seconds: 0", "crossfade_seconds must be positive"),
    ],
)
def test_settings_that_cannot_be_honoured_are_refused(tmp_path, old, new, message):
    text = SETTINGS_PATH.read_text(encoding="utf-8")
    assert old in text
    changed = tmp_path / "probes.yaml"
    changed.write_text(text.replace(old, new), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        ep.load_edge_settings(changed, sample_rate_hz=SR)


def test_probe_settings_sit_where_no_evaluation_freeze_pins_them():
    from voice_detector.evaluation import compute_config_hashes

    hashes = compute_config_hashes(SETTINGS_PATH.parents[1])
    assert hashes, "the freeze pins the top-level settings"
    assert not [name for name in hashes if "probes" in name]


# -- cut ---------------------------------------------------------------------


def test_the_cut_splits_a_clip_without_changing_a_sample(settings):
    wave = clip()
    cut = ep.cut_edges(wave, settings)
    assert cut.usable
    assert np.array_equal(np.concatenate([cut.lead, cut.core, cut.trail]), wave)
    # One 10 ms hop and one 25 ms frame bound what stays around the burst.
    assert 0.8 * SR - 400 <= cut.lead.size <= 0.8 * SR
    assert 0.5 * SR - 400 <= cut.trail.size <= 0.5 * SR


@pytest.mark.parametrize("wave", [np.zeros(SR, np.float32), np.full(SR, 0.1, np.float32)])
def test_audio_with_nothing_quiet_has_no_edges(settings, wave):
    cut = ep.cut_edges(wave, settings)
    assert (cut.lead.size, cut.trail.size, cut.core.size) == (0, 0, SR)


def test_a_burst_at_the_first_or_last_sample_has_one_edge(settings):
    starts = ep.cut_edges(clip(lead=0.0), settings)
    ends = ep.cut_edges(clip(trail=0.0), settings)
    assert starts.lead.size == 0 and starts.trail.size > 0
    assert ends.trail.size == 0 and ends.lead.size > 0


def test_a_core_under_the_minimum_is_not_usable(settings):
    assert not ep.cut_edges(clip(core=0.2), settings).usable
    assert ep.cut_edges(clip(core=0.4), settings).usable


@pytest.mark.parametrize(
    "wave",
    [np.zeros(0, np.float32), np.zeros((2, 8), np.float32), np.array([np.nan], np.float32)],
)
def test_a_clip_that_cannot_be_read_is_refused(settings, wave):
    with pytest.raises(ValueError, match="clip"):
        ep.cut_edges(wave, settings)


# -- join --------------------------------------------------------------------


def test_each_junction_takes_one_crossfade_and_leaves_the_rest_alone():
    a, b, c = (np.full(1000, v, np.float32) for v in (0.1, 0.2, 0.3))
    out = ep.join([a, np.zeros(0, np.float32), b, c], FADE)
    assert out.size == 3000 - 2 * FADE and out.dtype == np.float32
    assert np.array_equal(out[: 1000 - FADE], a[: 1000 - FADE])
    assert np.array_equal(out[-(1000 - FADE) :], c[FADE:])


def test_the_crossfade_keeps_the_power_of_unrelated_noise():
    rng = np.random.default_rng(0)
    a, b = (rng.normal(0, 0.1, 40000).astype(np.float32) for _ in range(2))
    overlap = ep.join([a, b], 20000)[20000:40000]
    for quarter in np.split(overlap, 4):
        assert np.std(quarter) == pytest.approx(0.1, rel=0.05)


def test_the_crossfade_moves_smoothly_from_the_first_side_to_the_second():
    a, b = np.full(1000, 0.1, np.float32), np.full(1000, -0.1, np.float32)
    out = ep.join([a, b], FADE)
    assert np.all(np.diff(out) <= 1e-7) and np.abs(np.diff(out)).max() < 0.005
    assert out[1000 - FADE] == pytest.approx(0.1, abs=2e-3)
    assert out[999] == pytest.approx(-0.1, abs=2e-3)


def test_a_side_shorter_than_the_crossfade_is_still_joined():
    out = ep.join([np.ones(10, np.float32), np.ones(1000, np.float32)], FADE)
    assert out.size == 1000


# -- room tone ---------------------------------------------------------------


def test_the_pool_holds_the_edges_and_none_of_the_speech(settings):
    pool = pool_of(settings, a=clip(), b=clip(seed=1))
    assert len(pool) == 4
    for seed in range(20):
        tone = pool.tone(3000, np.random.default_rng(seed))
        assert tone.size == 3000 and np.abs(tone).max() < 1e-3


def test_short_edges_and_short_cores_give_no_segment(settings):
    pool = pool_of(settings, a=clip(trail=0.1), b=clip(core=0.2, seed=1))
    assert len(pool) == 1


def test_exact_zeros_at_the_ends_of_an_edge_are_not_room_tone(settings):
    padded = np.concatenate([np.zeros(4000, np.float32), clip(), np.zeros(8000, np.float32)])
    pool = pool_of(settings, a=padded)
    assert len(pool) == 2
    for seed in range(40):
        tone = pool.tone(2000, np.random.default_rng(seed))
        assert np.count_nonzero(tone) == tone.size
    all_zero_edges = np.concatenate(
        [np.zeros(SR, np.float32), clip(lead=0.0, trail=0.0), np.zeros(SR, np.float32)]
    )
    with pytest.raises(ValueError, match="empty"):
        pool_of(settings, a=all_zero_edges)


def test_a_long_segment_gives_a_random_stretch_of_it(settings):
    pool = pool_of(settings, a=clip(trail=0.0))
    assert len(pool) == 1
    draws = {pool.tone(2000, np.random.default_rng(seed)).tobytes() for seed in range(10)}
    assert len(draws) == 10


def test_a_short_segment_is_looped_to_length(settings):
    pool = pool_of(settings, a=clip(lead=0.3, trail=0.0, floor=1e-3))
    short = pool.tone(20000, np.random.default_rng(0))
    assert short.size == 20000
    # Looped room tone, not silence, fills the whole stretch.
    assert min(np.std(block) for block in np.split(short, 20)) > 5e-4


def test_a_pool_can_be_cut_from_spoof_clips_for_the_fake_tone(settings):
    clips = {"a": clip()}
    pool = ep.build_room_tone_pool(
        [train_row("a", "spoof")], lambda r: clips[r["clip_id"]], label="spoof", settings=settings
    )
    assert len(pool) == 2
    with pytest.raises(ValueError, match="spoof clips only"):
        ep.build_room_tone_pool(
            [train_row("a")], lambda r: clips["a"], label="spoof", settings=settings
        )


def test_a_clip_that_cannot_be_read_is_named_in_the_pool_error(settings):
    clips = {"a": clip(), "LA_T_7": np.zeros(0, np.float32)}
    with pytest.raises(ValueError, match="clip LA_T_7: .*non-empty"):
        pool_of(settings, **clips)


def test_every_segment_of_the_pool_gets_drawn(settings):
    levels = (1e-4, 3e-4, 1e-3)
    pool = pool_of(settings, **{f"c{i}": clip(trail=0.0, floor=v) for i, v in enumerate(levels)})
    drawn = {
        int(np.round(np.log10(np.std(pool.tone(2000, np.random.default_rng(seed)))) * 2))
        for seed in range(60)
    }
    assert len(drawn) == len(levels)


def test_a_looped_segment_is_crossfaded_at_every_seam():
    # A ramp ends far from where it starts, so a bare repeat would jump by almost 1.
    ramp = np.linspace(-0.5, 0.5, 4000, dtype=np.float32)
    pool = ep.RoomTonePool([ramp], sha256="x", fade=FADE)
    tone = pool.tone(20000, np.random.default_rng(0))
    assert np.abs(np.diff(tone)).max() < 0.02


@pytest.mark.parametrize(
    "bad",
    [
        row("x", official_split="evaluation", development_role=None),
        row("x"),
        train_row("x", "spoof"),
        train_row("a"),
    ],
)
def test_a_row_the_pool_may_not_use_is_refused_before_any_decoding(settings, bad):
    def never(_row):
        raise AssertionError("audio was decoded")

    with pytest.raises(ValueError, match="train partition|bonafide clips|twice"):
        ep.build_room_tone_pool([train_row("a"), bad], never, label="bonafide", settings=settings)


def test_the_pool_does_not_depend_on_the_order_of_the_rows(settings):
    clips = {"a": clip(), "b": clip(seed=1), "c": clip(seed=2)}
    rows = [train_row(name) for name in clips]
    load = lambda r: clips[r["clip_id"]]  # noqa: E731
    first = ep.build_room_tone_pool(rows, load, label="bonafide", settings=settings)
    again = ep.build_room_tone_pool(rows[::-1], load, label="bonafide", settings=settings)
    assert first.sha256 == again.sha256
    draws = [p.tone(500, np.random.default_rng(3)) for p in (first, again)]
    assert np.array_equal(*draws)


def test_the_pool_hash_follows_the_audio_and_the_rules(settings):
    base = pool_of(settings, a=clip())
    assert pool_of(settings, a=clip(seed=9)).sha256 != base.sha256
    stricter = dataclasses.replace(settings, min_segment_seconds=0.4)
    assert pool_of(stricter, a=clip()).sha256 != base.sha256


# -- donors ------------------------------------------------------------------


def donor_rows() -> list[dict]:
    return (
        [row(f"b{i}") for i in range(4)]
        + [row(f"s{i}", "spoof", attack_id="A01") for i in range(3)]
        + [row(f"t{i}", "spoof", attack_id="A02") for i in range(3)]
    )


def test_a_same_group_donor_is_another_clip_of_that_group(settings):
    index = ep.DonorIndex(donor_rows())
    for r in donor_rows():
        own = r["clip_id"]
        donors = {
            index.same_group(own, ep.clip_rng(settings, f"condition{i}", own)) for i in range(200)
        }
        # Every other clip of the group, and nothing else.
        assert donors == {x["clip_id"] for x in donor_rows() if x["clip_id"][0] == own[0]} - {own}


def test_a_blind_donor_is_half_bona_fide_and_never_the_clip_itself(settings):
    index = ep.DonorIndex(donor_rows())
    everyone = {r["clip_id"] for r in donor_rows()}
    for own in ("b0", "s0"):
        donors = [
            index.label_blind(own, ep.clip_rng(settings, f"condition{i}", own)) for i in range(4000)
        ]
        # Every other clip is a possible donor, spoof ones of both attacks included.
        assert set(donors) == everyone - {own}
        assert np.mean([d.startswith("b") for d in donors]) == pytest.approx(0.5, abs=0.03)


def test_clips_draw_their_own_donors_and_the_seed_moves_them(settings):
    index = ep.DonorIndex(donor_rows())
    names = [r["clip_id"] for r in donor_rows()]

    def draws(used: ep.EdgeSettings) -> list[str]:
        return [index.label_blind(n, ep.clip_rng(used, "shuffle-test", n)) for n in names]

    assert len(set(draws(settings))) > 3
    assert draws(settings) != draws(dataclasses.replace(settings, seed=1))
    first_values = [ep.clip_rng(settings, "c", n).integers(10**9) for n in names]
    assert len(set(first_values)) == len(names)


def test_donor_draws_are_the_same_in_every_process(settings):
    # Pinned values: a draw that depended on Python's salted hash would change between runs.
    index = ep.DonorIndex(donor_rows())
    fixed = dataclasses.replace(settings, seed=1)
    drawn = [
        index.label_blind(n, ep.clip_rng(fixed, "shuffle-test", n))
        for n in ("b0", "b1", "s0", "t0")
    ]
    assert drawn == ["s2", "s2", "b3", "b2"]


def test_a_clip_with_a_short_core_asks_for_a_donor_but_is_never_one(settings):
    index = ep.DonorIndex(donor_rows(), short_core=["b0", "s0"])
    for own in ("b0", "b1", "s0", "s1"):
        for i in range(200):
            rng = ep.clip_rng(settings, f"condition{i}", own)
            assert index.label_blind(own, rng) not in ("b0", "s0", own)
            assert index.same_group(own, rng) not in ("b0", "s0", own)


def test_the_short_cores_must_be_indexed_and_leave_enough_donors():
    with pytest.raises(ValueError, match="not in the rows"):
        ep.DonorIndex(donor_rows(), short_core=["b9"])
    with pytest.raises(ValueError, match="two donors"):
        ep.DonorIndex(donor_rows(), short_core=["s0", "s1"])


@pytest.mark.parametrize("stranger", ["LA_E_0000001", "", "b0 "])
def test_a_clip_outside_the_index_gets_no_donor(stranger):
    index = ep.DonorIndex(donor_rows())
    for ask in (index.label_blind, index.same_group):
        with pytest.raises(ValueError, match="not one of the select clips"):
            ask(stranger, np.random.default_rng(0))


def test_the_blind_donors_class_does_not_change_with_the_clips_own_label(settings):
    rows = donor_rows()
    relabelled = [
        {**r, "label": "spoof", "attack_id": "A02"} if r["clip_id"] == "b0" else r for r in rows
    ]
    as_real, as_fake = ep.DonorIndex(rows), ep.DonorIndex(relabelled)
    for i in range(2000):
        first, second = (
            index.label_blind("b0", ep.clip_rng(settings, f"condition{i}", "b0"))
            for index in (as_real, as_fake)
        )
        assert first.startswith("b") == second.startswith("b")


def test_donors_do_not_depend_on_the_order_of_the_rows(settings):
    pick = lambda rows: [  # noqa: E731
        ep.DonorIndex(rows).label_blind(r["clip_id"], ep.clip_rng(settings, "t", r["clip_id"]))
        for r in donor_rows()
    ]
    assert pick(donor_rows()) == pick(donor_rows()[::-1])


@pytest.mark.parametrize(
    "changes",
    [
        {"official_split": "evaluation", "development_role": None},
        {"official_split": "train", "development_role": None},
        {"development_role": "threshold"},
    ],
)
def test_donors_come_from_the_select_role_only(changes):
    with pytest.raises(ValueError, match="select role only"):
        ep.DonorIndex(donor_rows() + [row("x", **changes)])


@pytest.mark.parametrize(
    "rows, message",
    [
        ([row("a"), row("b")], "both bona fide and spoof"),
        (donor_rows() + [row("u", "spoof", attack_id="A03")], "two donors"),
        (donor_rows() + [row("b0")], "twice"),
        (donor_rows() + [row("u", "spoof", attack_id=None)], "attack_id"),
    ],
)
def test_a_donor_set_that_cannot_serve_every_clip_is_refused(rows, message):
    with pytest.raises(ValueError, match=message):
        ep.DonorIndex(rows)


# -- edits -------------------------------------------------------------------


def test_a_swap_puts_the_donors_edges_round_an_unchanged_core(settings):
    recipient = clip(lead=0.3, trail=0.2, pitch=220.0)
    donor = clip(lead=1.2, trail=0.7, pitch=900.0, floor=3e-4, seed=1)
    own, lent = ep.cut_edges(recipient, settings), ep.cut_edges(donor, settings)
    edit = ep.swap_edges(recipient, donor, settings)
    assert edit.edited
    assert edit.waveform.size == lent.lead.size + own.core.size + lent.trail.size - 2 * FADE
    assert np.array_equal(edit.waveform[: lent.lead.size - FADE], lent.lead[:-FADE])
    assert np.array_equal(edit.waveform[-(lent.trail.size - FADE) :], lent.trail[FADE:])
    start = lent.lead.size - FADE
    assert np.array_equal(
        edit.waveform[start + FADE : start + own.core.size - FADE], own.core[FADE:-FADE]
    )


def test_tone_replaces_the_edges_and_keeps_the_length(settings):
    wave = clip(floor=1e-4)
    pool = pool_of(settings, p=clip(floor=1e-3, seed=5))
    cut = ep.cut_edges(wave, settings)
    edit = ep.replace_edges_with_tone(wave, pool, np.random.default_rng(0), settings)
    assert edit.edited and edit.waveform.size == wave.size
    start, end = cut.lead.size, cut.lead.size + cut.core.size
    assert np.array_equal(edit.waveform[start + FADE : end - FADE], cut.core[FADE:-FADE])
    # The edges now carry the pool's level, ten times the clip's own.
    assert np.std(edit.waveform[: start - FADE]) == pytest.approx(1e-3, rel=0.2)
    assert np.std(edit.waveform[end + FADE :]) == pytest.approx(1e-3, rel=0.2)


def test_an_edge_that_is_not_there_gets_no_tone(settings):
    wave = clip(lead=0.0)
    edit = ep.replace_edges_with_tone(
        wave, pool_of(settings, p=clip(seed=5)), np.random.default_rng(0), settings
    )
    assert edit.waveform.size == wave.size
    assert np.array_equal(edit.waveform[:4000], wave[:4000])


def test_added_tone_goes_in_front_of_the_untouched_clip(settings):
    wave = clip()
    edit = ep.add_leading_tone(
        wave, pool_of(settings, p=clip(seed=5)), np.random.default_rng(0), settings
    )
    assert edit.waveform.size == wave.size + SR
    assert np.array_equal(edit.waveform[SR + FADE :], wave[FADE:])


def test_a_donor_with_a_short_core_is_refused(settings):
    # A loud click makes the much quieter speech count as silence.
    rng = np.random.default_rng(0)
    donor = rng.normal(0, 1e-5, 2 * SR).astype(np.float32)
    donor[2000:21000] += (0.005 * np.sin(2 * np.pi * 200 * np.arange(19000) / SR)).astype(
        np.float32
    )
    donor[30000:30080] = 0.9
    assert not ep.cut_edges(donor, settings).usable
    with pytest.raises(ValueError, match="too short"):
        ep.swap_edges(clip(), donor, settings)


def test_a_clip_with_no_edges_is_not_counted_as_edited(settings):
    bare = clip(lead=0.0, trail=0.0)
    pool = pool_of(settings, p=clip(seed=5))
    for edit in (
        ep.swap_edges(bare, clip(lead=0.0, trail=0.0, seed=2), settings),
        ep.replace_edges_with_tone(bare, pool, np.random.default_rng(0), settings),
    ):
        assert not edit.edited and edit.skipped == "no_edges"
        assert np.array_equal(edit.waveform, bare)
    # Giving it a donor's edges, or taking a clip's edges away, is an edit.
    assert ep.swap_edges(bare, clip(seed=2), settings).edited
    assert ep.swap_edges(clip(), bare, settings).edited


@pytest.mark.parametrize(
    "wave", [np.zeros(0, np.float32), np.zeros((2, 8), np.float32), np.array([np.nan], np.float32)]
)
def test_tone_is_not_added_to_a_clip_that_cannot_be_read(settings, wave):
    with pytest.raises(ValueError, match="clip"):
        ep.add_leading_tone(
            wave, pool_of(settings, p=clip(seed=5)), np.random.default_rng(0), settings
        )


def test_a_clip_with_a_short_core_is_left_as_it_is(settings):
    short = clip(core=0.2)
    pool = pool_of(settings, p=clip(seed=5))
    for edit in (
        ep.swap_edges(short, clip(seed=2), settings),
        ep.replace_edges_with_tone(short, pool, np.random.default_rng(0), settings),
    ):
        assert not edit.edited and edit.skipped == "short_core"
        assert np.array_equal(edit.waveform, short) and edit.waveform is not short


def test_the_same_seed_gives_the_same_audio_and_another_condition_does_not(settings):
    wave = clip()
    pool = pool_of(settings, p=clip(seed=5), q=clip(seed=6))

    def toned(condition: str) -> np.ndarray:
        rng = ep.clip_rng(settings, condition, "c1")
        return ep.replace_edges_with_tone(wave, pool, rng, settings).waveform

    assert np.array_equal(toned("tone-real"), toned("tone-real"))
    assert not np.array_equal(toned("tone-real"), toned("tone-fake"))
