"""The ``treated`` and ``treated-no-fill`` probe conditions (WP3b, #84). Made-up audio."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from test_silence_probes import PINS, PROBES, ROOT, SR, Env, refused

from voice_detector import edge_policy as ep
from voice_detector import silence_probes as sp
from voice_detector import silence_store as ss
from voice_detector.preprocessing import window_spans

pytest.importorskip("librosa")

V3 = ROOT / "configs" / "silence" / "probes_e1e2.yaml"
TREATMENT = ROOT / "configs" / "silence" / "edge_policy.yaml"
LENGTH = 64000
N_FFT = 400


def load(path: Path) -> sp.ProbeSettings:
    return sp.load_probe_settings(path, sample_rate_hz=SR)


def speech(*seconds: float, seed: int = 0) -> np.ndarray:
    lead, core, trail = seconds
    rng = np.random.default_rng(seed)
    a, b, c = (int(round(v * SR)) for v in (lead, core, trail))
    wave = rng.normal(0, 1e-4, a + b + c)
    wave[a : a + b] += 0.3 * np.sin(2 * np.pi * 220 * np.arange(b) / SR)
    return wave.astype(np.float32)


def context() -> sp.ConditionContext:
    rng = np.random.default_rng(5)
    pool = ep.RoomTonePool(
        [rng.normal(0, 1e-4, 8000).astype(np.float32)], sha256="0" * 64, fade=160
    )
    return sp.ConditionContext(
        load(V3), {}, lambda _: None, {}, pools={"bonafide": pool}, n_fft=N_FFT
    )


def edit(condition: str, waveform: np.ndarray, clip_id: str = "c"):
    return sp.edit_clip(condition, {"clip_id": clip_id}, waveform, context())


# -- settings ----------------------------------------------------------------


def test_v3_is_v2_plus_the_treated_conditions():
    v2 = yaml.safe_load(PROBES.read_text(encoding="utf-8"))
    v3 = yaml.safe_load(V3.read_text(encoding="utf-8"))
    assert v3.pop("edge_policy") == "edge_policy.yaml"
    assert v3.pop("version") == "silence-probes-v3" and v2.pop("version") == "silence-probes-v2"
    assert v3.pop("conditions") == [*v2.pop("conditions"), "treated", "treated-no-fill"]
    v2.pop("declared_on"), v3.pop("declared_on")
    assert v3 == v2


def test_v3_loads_with_its_treatment_and_v2_without_one():
    v3 = load(V3)
    assert v3.version == "silence-probes-v3"
    assert v3.conditions == ss.CONDITIONS + ss.TREATED_CONDITIONS
    assert v3.treatment == ep.load_treatment_settings(TREATMENT, sample_rate_hz=SR)
    v2 = load(PROBES)
    assert (v2.version, v2.treatment) == ("silence-probes-v2", None)
    assert v2.conditions == ss.CONDITIONS


def write_v3(tmp_path: Path, probes: dict[str, Any], treatment: dict[str, Any]) -> Path:
    base = yaml.safe_load(V3.read_text(encoding="utf-8"))
    rule = yaml.safe_load(TREATMENT.read_text(encoding="utf-8"))
    path = tmp_path / "probes_e1e2.yaml"
    path.write_text(yaml.safe_dump({**base, **probes}), encoding="utf-8")
    (tmp_path / "edge_policy.yaml").write_text(
        yaml.safe_dump({**rule, **treatment}), encoding="utf-8"
    )
    return path


@pytest.mark.parametrize(
    "probes, treatment",
    [
        ({"crossfade_seconds": 0.02}, {}),
        ({}, {"pool": {"min_segment_seconds": 0.5}}),
        ({"edge_policy": "../edge_policy.yaml"}, {}),
        ({"edge_policy": "missing.yaml"}, {}),
        ({"conditions": list(ss.CONDITIONS)}, {}),
    ],
)
def test_v3_settings_that_do_not_fit_are_refused(tmp_path, probes, treatment):
    refused("probe_settings_invalid", load, write_v3(tmp_path, probes, treatment))


def test_v2_does_not_accept_a_treated_condition(tmp_path):
    raw = yaml.safe_load(PROBES.read_text(encoding="utf-8"))
    raw["conditions"] = [*raw["conditions"], "treated"]
    path = tmp_path / "probes.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    refused("unknown_condition", load, path)


# -- which bundles -----------------------------------------------------------


def compare_settings(folder: Path) -> Path:
    """Filled compare settings beside a byte-identical copy of probes_e1e2.yaml."""

    from test_silence_compare import write_filled

    folder.mkdir(parents=True, exist_ok=True)
    return write_filled(folder)


@pytest.fixture
def env(tmp_path) -> Env:
    return Env(tmp_path)


def test_a_phase1_bundle_is_refused_before_it_is_hashed(env, monkeypatch):
    from voice_detector import hashing

    monkeypatch.setattr(
        hashing, "hash_directory", lambda _: pytest.fail("the bundle was hashed")
    )
    error = refused(
        "treated_refused_for_phase1",
        env.preflight,
        probes_path=V3,
        compare_settings_path=compare_settings(env.tmp / "compare"),
    )
    assert error.details["bundle"] == env.names[0]


def test_v3_needs_no_phase1_bundle(env):
    """With an E1 pin beside the Phase 1 pins, only the new bundle is passed."""

    new = env.names[1]
    env.edit_record(new, arm="control", family="augmented", checkpoint_role="natural_best")
    env.pin_as_study(new, stage="e1", checkpoint="natural_best")
    compare = compare_settings(env.tmp / "compare")
    pre = env.preflight(
        probes_path=V3, bundle_dirs=(env.bundles / new,), compare_settings_path=compare
    )
    assert [b.pin.name for b in pre.bundles] == [new]
    assert pre.hashes["edge_policy"] == load(V3).treatment_sha256
    assert pre.hashes["compare"] == hashlib.sha256(compare.read_bytes()).hexdigest()
    # Compare settings without the Phase 1 trim rises (as before Q5) are refused.
    from test_silence_compare import BLANK_TEXT

    blank = env.tmp / "blank"
    blank.mkdir()
    (blank / "probes_e1e2.yaml").write_bytes(V3.read_bytes())
    (blank / "compare_e1e2.yaml").write_text(BLANK_TEXT, encoding="utf-8")
    refused(
        "compare_settings_incomplete",
        env.preflight,
        probes_path=V3,
        bundle_dirs=(env.bundles / new,),
        compare_settings_path=blank / "compare_e1e2.yaml",
    )
    # v2 still wants every Phase 1 pin.
    refused("missing_bundles", env.preflight, bundle_dirs=(env.bundles / new,))


def test_the_committed_pins_have_no_stage_that_v3_accepts():
    assert {p.stage for p in sp.load_bundle_pins(PINS).values()} == {"phase1"}


# -- the edits ---------------------------------------------------------------


@pytest.mark.parametrize("seconds", [1.0, 4.0, 4.01, 9.0, 12.3])
@pytest.mark.parametrize("condition", ss.TREATED_CONDITIONS)
def test_the_joined_windows_are_the_scoring_windows(condition, seconds):
    clip = speech(0.3, seconds, 0.3)
    spans = window_spans(clip.size, window_samples=LENGTH, n_fft=N_FFT)
    edited, how = edit(condition, clip)
    assert how == ss.EDITED and edited.size == len(spans) * LENGTH
    again = window_spans(edited.size, window_samples=LENGTH, n_fft=N_FFT)
    assert again == tuple((k * LENGTH, (k + 1) * LENGTH) for k in range(len(spans)))


def test_each_treated_window_is_the_training_function_with_the_probe_seed():
    clip = speech(0.3, 9.0, 0.3)
    ctx = context()
    edited, _ = sp.edit_clip("treated", {"clip_id": "c"}, clip, ctx)
    for k in range(3):
        expected = ep.treat_window(
            clip,
            ep.probe_rng(ctx.settings.edge.seed, "c", k),
            ctx.pools["bonafide"],
            ctx.settings.treatment,
        )
        np.testing.assert_array_equal(edited[k * LENGTH : (k + 1) * LENGTH], expected.window)


@pytest.mark.parametrize("seconds", [1.0, 9.0])
def test_no_fill_repeats_exactly_the_core_the_treated_window_kept(seconds):
    clip = speech(0.3, seconds, 0.3)
    ctx = context()
    edited, _ = sp.edit_clip("treated-no-fill", {"clip_id": "c"}, clip, ctx)
    for k in range(edited.size // LENGTH):
        record = ep.treat_window(
            clip,
            ep.probe_rng(ctx.settings.edge.seed, "c", k),
            ctx.pools["bonafide"],
            ctx.settings.treatment,
        ).record
        piece = clip[record.source_start : record.source_stop]
        np.testing.assert_array_equal(
            edited[k * LENGTH : (k + 1) * LENGTH], ep.tile_to(piece, LENGTH)
        )


@pytest.mark.parametrize("condition", ss.TREATED_CONDITIONS)
def test_a_short_core_keeps_its_natural_audio(condition):
    assert edit(condition, speech(3.0, 0.2, 3.0)) == (None, "short_core")


def test_the_run_order_covers_every_condition_and_ends_with_tone_fake():
    assert sorted(sp.RUN_ORDER) == sorted(ss.CONDITIONS + ss.TREATED_CONDITIONS)
    assert sp.RUN_ORDER[-1] == "tone-fake"
    assert sp.RUN_ORDER.index("tone-real") < sp.RUN_ORDER.index("treated")


# -- a whole v3 run: store, report and rebuild ------------------------------


def test_a_v3_run_stores_reports_and_rebuilds_the_treated_conditions(tmp_path):
    import dataclasses
    import json

    from test_silence_rebuild import prepared, rebuild, report_of, score

    pre = prepared(tmp_path)  # preflight faked; its small settings are v2
    text = V3.read_text(encoding="utf-8")
    for old, new in (
        ("n_resamples: 10000", "n_resamples: 60"),
        ("spoof_per_attack: 500", f"spoof_per_attack: {pre.settings.spoof_per_attack}"),
    ):
        text = text.replace(old, new)
    v2_path = pre.inputs.probes_path
    path = v2_path.parent / "probes_e1e2.yaml"
    path.write_text(text, encoding="utf-8")
    (path.parent / "edge_policy.yaml").write_bytes(TREATMENT.read_bytes())
    pre.settings = load(path)
    pre.inputs = dataclasses.replace(pre.inputs, probes_path=path)
    pre.hashes = {**pre.hashes, "edge_policy": pre.settings.treatment_sha256}

    score(pre)
    report = report_of(pre)
    assert report["experiment"] == sp.TREATED_EXPERIMENT
    name = next(iter(report["models"]))
    assert set(ss.TREATED_CONDITIONS) <= set(report["models"][name]["conditions"])
    assert "Phase 1 checkpoints" not in " ".join(report["notes"])
    stored = ss.load_store(pre.out_dir)
    assert set(stored.scores) == set(ss.CONDITIONS + ss.TREATED_CONDITIONS)

    rebuild(pre, "check")
    assert json.loads(pre.report_path.read_text())["models"] == report["models"]
    refused("settings_changed", rebuild, pre, "check", probes=v2_path)
    (path.parent / "edge_policy.yaml").write_text(
        TREATMENT.read_text(encoding="utf-8") + "# edited\n", encoding="utf-8"
    )
    refused("settings_changed", rebuild, pre, "check")


@pytest.mark.parametrize("condition", ss.TREATED_CONDITIONS)
def test_a_row_label_does_not_change_the_edit(condition):
    clip = speech(0.3, 6.0, 0.3)
    edits = [
        sp.edit_clip(condition, {"clip_id": "c", "label": label}, clip, context())[0]
        for label in ep.LABELS
    ]
    np.testing.assert_array_equal(*edits)


def test_the_e0_settings_are_byte_for_byte_unchanged():
    """E0's report can only be rebuilt with this file."""

    import hashlib

    assert hashlib.sha256(PROBES.read_bytes()).hexdigest() == (
        "1ae867c35496d8e552ff4157e66b9529eb209af26225affeb37bdd2957e025c4"
    )
