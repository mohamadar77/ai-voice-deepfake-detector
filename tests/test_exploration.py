"""Synthetic-audio tests for the data exploration and shortcut audit (#6)."""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import sqlite3
from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
import yaml
from conftest import requires_librosa

from voice_detector import augmentation
from voice_detector import exploration as ex
from voice_detector.bootstrap import speaker_grouped_bootstrap
from voice_detector.cli import main
from voice_detector.manifest import write_manifest_sqlite
from voice_detector.metrics import compute_eer
from voice_detector.scoring import SCORE_DIRECTION

SR = 16000
SPEC_PATH = Path("configs/data_exploration.yaml")


@pytest.fixture(scope="module")
def spec() -> ex.ExplorationSpec:
    return ex.load_exploration_spec(SPEC_PATH)


def tone(seconds: float, amplitude: float = 0.3) -> np.ndarray:
    t = np.arange(round(SR * seconds)) / SR
    return (amplitude * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def silence(seconds: float) -> np.ndarray:
    return np.zeros(round(SR * seconds), dtype=np.float32)


def measure(waveform: np.ndarray, spec: ex.ExplorationSpec) -> ex.ClipMeasurement:
    return ex.measure_waveform(waveform, sample_rate_hz=SR, spec=spec)


# --- settings ---------------------------------------------------------------


def test_spec_reads_frozen_values_from_their_own_files(spec: ex.ExplorationSpec) -> None:
    frozen = yaml.safe_load(Path("configs/robustness_spec.yaml").read_text())["silence_trim"]
    assert spec.trim.top_db == frozen["top_db"]
    assert spec.trim.min_duration_seconds == frozen["min_duration_seconds"]
    bins = yaml.safe_load(Path("configs/evaluation_protocol.yaml").read_text())["duration_bins"]
    assert [b.bin_id for b in spec.duration_bins] == [b["bin_id"] for b in bins]
    assert spec.features == ex.ALLOWED_FEATURES


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("measurement", "surprise", 1),
        ("shortcut_baseline", "features", ["duration_seconds", "speaker_id"]),
        ("shortcut_baseline", "features", []),
        ("shortcut_baseline", "class_weight", "none"),
        ("bootstrap", "resampling_unit", "clip_id"),
    ],
)
def test_spec_refuses_unknown_keys_and_unsupported_values(
    tmp_path: Path, section: str, key: str, value: Any
) -> None:
    raw = yaml.safe_load(SPEC_PATH.read_text())
    raw[section][key] = value
    path = tmp_path / "spec.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError):
        ex.load_exploration_spec(path)


# --- measurement ------------------------------------------------------------


def test_spec_refuses_numbers_written_as_text(tmp_path: Path) -> None:
    declared = yaml.safe_load(SPEC_PATH.read_text())
    for section, keys in ex._NUMERIC_SETTINGS.items():
        for key in keys:
            raw = yaml.safe_load(SPEC_PATH.read_text())
            raw[section][key] = str(declared[section][key])
            path = tmp_path / "spec.yaml"
            path.write_text(yaml.safe_dump(raw))
            with pytest.raises(ValueError, match=f"{section}.{key} must be a number"):
                ex.load_exploration_spec(path)
    # YAML 1.1 reads an exponent without a decimal point as text.
    path.write_text(SPEC_PATH.read_text().replace("below: 0.5", "below: 45e-2"))
    with pytest.raises(ValueError, match="must be a number"):
        ex.load_exploration_spec(path)


@requires_librosa
def test_known_edges_are_measured_with_the_frozen_rule(spec: ex.ExplorationSpec) -> None:
    waveform = np.concatenate([silence(0.5), tone(1.0), silence(0.4)])
    m = measure(waveform, spec)
    # The rule reads short: 32-63 ms at the start and 63-96 ms at the end.
    assert 0.5 - 0.064 <= m.leading_silence_seconds <= 0.5 - 0.031
    assert 0.4 - 0.097 <= m.trailing_silence_seconds <= 0.4 - 0.062
    trimmed = augmentation.silence_trim(waveform, top_db=30.0, min_duration_seconds=0.3)
    removed = m.leading_silence_seconds + m.trailing_silence_seconds
    assert trimmed.samples_removed == round(removed * SR)
    assert m.edge_silence_ratio == pytest.approx(removed / 1.9)
    # tone() starts on an exact zero, so that sample extends the leading run.
    assert m.leading_zero_seconds == pytest.approx(0.5, abs=2 / SR)
    assert m.trailing_zero_seconds == pytest.approx(0.4, abs=2 / SR)
    assert not (m.trim_kept_original or m.near_silent or m.clipped)
    assert m.padded_start and m.padded_end


@requires_librosa
def test_a_single_zero_sample_is_not_padding(spec: ex.ExplorationSpec) -> None:
    m = measure(tone(1.0), spec)  # starts on an exact zero
    assert m.leading_zero_seconds == 1 / SR
    assert not (m.padded_start or m.padded_end)


@requires_librosa
def test_padding_and_quiet_noise_share_edges_but_not_zero_runs(
    spec: ex.ExplorationSpec,
) -> None:
    noise = (1e-3 * np.random.default_rng(0).standard_normal(round(0.5 * SR))).astype(np.float32)
    padded = measure(np.concatenate([silence(0.5), tone(1.0)]), spec)
    noisy = measure(np.concatenate([noise, tone(1.0)]), spec)
    assert padded.leading_silence_seconds == noisy.leading_silence_seconds
    assert padded.leading_zero_seconds >= 0.5
    assert noisy.leading_zero_seconds == 0.0


@requires_librosa
def test_all_zero_clip_has_no_measured_silence_but_is_near_silent(
    spec: ex.ExplorationSpec,
) -> None:
    m = measure(silence(1.0), spec)
    assert (m.leading_silence_seconds, m.trailing_silence_seconds) == (0.0, 0.0)
    assert m.near_silent
    assert (m.leading_zero_seconds, m.trailing_zero_seconds) == (1.0, 1.0)


@requires_librosa
@pytest.mark.parametrize(("dbfs", "near_silent"), [(-75.0, True), (-55.0, False)])
def test_near_silence_uses_the_peak(
    spec: ex.ExplorationSpec, dbfs: float, near_silent: bool
) -> None:
    assert measure(tone(1.0, 10 ** (dbfs / 20)), spec).near_silent is near_silent


@requires_librosa
def test_keep_original_clips_still_report_their_edges(spec: ex.ExplorationSpec) -> None:
    m = measure(np.concatenate([silence(0.5), tone(0.05), silence(0.5)]), spec)
    assert m.trim_kept_original and not m.shorter_than_trim_minimum
    assert m.leading_silence_seconds > 0.4 and m.trailing_silence_seconds > 0.4


@requires_librosa
def test_clip_shorter_than_one_frame(spec: ex.ExplorationSpec) -> None:
    m = measure(tone(0.05), spec)
    assert m.trim_kept_original and m.shorter_than_trim_minimum
    assert m.edge_silence_ratio == 0.0


@requires_librosa
def test_a_changed_trim_rule_stops_the_run(
    spec: ex.ExplorationSpec, monkeypatch: pytest.MonkeyPatch
) -> None:
    frozen = augmentation.silence_trim
    monkeypatch.setattr(
        augmentation, "silence_trim", lambda w, **kw: frozen(w, **{**kw, "top_db": 80.0})
    )
    quiet = (1e-3 * np.random.default_rng(0).standard_normal(round(0.5 * SR))).astype(np.float32)
    with pytest.raises(RuntimeError, match="frozen silence_trim rule"):
        measure(np.concatenate([quiet, tone(1.0)]), spec)


@requires_librosa
@pytest.mark.parametrize("rail", [32767, -32768])
@pytest.mark.parametrize(("run", "clipped"), [(2, False), (3, True)])
def test_clipping_needs_a_full_scale_run_in_real_flac(
    tmp_path: Path, spec: ex.ExplorationSpec, rail: int, run: int, clipped: bool
) -> None:
    samples = (tone(1.0) * 32767).astype(np.int16)
    samples[5000 : 5000 + run] = rail
    path = tmp_path / "clip.flac"
    sf.write(path, samples, SR, format="FLAC", subtype="PCM_16")
    assert measure(ex.default_decode(str(path), SR), spec).clipped is clipped


def test_full_scale_samples_of_both_signs_are_not_one_run(spec: ex.ExplorationSpec) -> None:
    mask = np.array([True, True, False, True, True, True, False])
    assert ex._longest_run(mask) == 3
    assert ex._longest_run(np.zeros(4, dtype=bool)) == 0


@requires_librosa
def test_alternating_full_scale_signs_are_not_clipping(
    tmp_path: Path, spec: ex.ExplorationSpec
) -> None:
    # +full, -full, +full in a row: three full-scale samples but no run of one
    # sign, so sign-aware detection must not fire (abs()-based detection would).
    samples = (tone(1.0) * 32767).astype(np.int16)
    samples[5000:5003] = [32767, -32768, 32767]
    path = tmp_path / "alternating.flac"
    sf.write(path, samples, SR, format="FLAC", subtype="PCM_16")
    assert measure(ex.default_decode(str(path), SR), spec).clipped is False


@pytest.mark.parametrize("bad", [np.zeros(0, np.float32), np.zeros((4, 2), np.float32)])
def test_unusable_waveforms_are_refused(spec: ex.ExplorationSpec, bad: np.ndarray) -> None:
    with pytest.raises(ValueError, match="non-empty mono"):
        measure(bad, spec)


def test_evaluation_rows_are_refused_before_any_decoding(
    spec: ex.ExplorationSpec, make_rows: Callable[..., list[dict[str, Any]]]
) -> None:
    decoded: list[str] = []

    def decode(path: str, _rate: int) -> np.ndarray:
        decoded.append(path)
        return tone(3.0)

    with pytest.raises(ex.ExplorationRefused) as refusal:
        ex.measure_clips(make_rows(), spec=spec, decode=decode)
    assert refusal.value.reason == "partition_not_measurable"
    assert refusal.value.details["partitions"] == ["evaluation"]
    assert decoded == []


def test_decoded_length_must_match_the_manifest(
    spec: ex.ExplorationSpec, make_row: Callable[..., dict[str, Any]]
) -> None:
    row = {**make_row("LA_T_1", speaker_id="LA_0001", official_split="train"), "local_path": "x"}
    with pytest.raises(RuntimeError, match="LA_T_1.*the manifest says 48000"):
        ex.measure_clips([row], spec=spec, decode=lambda _p, _r: tone(2.0))


# --- counts -----------------------------------------------------------------


def test_sql_counts_equal_python_counts(
    tmp_path: Path, make_rows: Callable[..., list[dict[str, Any]]]
) -> None:
    rows = make_rows()
    for row in rows:
        if row["official_split"] == "development":
            row["development_role"] = "select" if row["speaker_id"] > "LA_0005" else "threshold"
    rows[0]["checksum_sha256"] = rows[1]["checksum_sha256"]
    catalog = write_manifest_sqlite(rows, tmp_path / "manifest.sqlite")
    result = ex.run_catalog_queries(catalog)

    by_split = Counter((r["official_split"], r["label"]) for r in rows)
    for entry in result["partition_counts"]:
        split = entry["official_split"]
        members = [r for r in rows if r["official_split"] == split]
        assert entry["clips"] == len(members)
        assert entry["speakers"] == len({r["speaker_id"] for r in members})
        assert entry["bonafide"] == by_split[split, "bonafide"]
        assert entry["spoof"] == by_split[split, "spoof"]
    roles = {r["development_role"]: r for r in result["development_role_counts"]}
    assert (roles["select"]["speakers"], roles["threshold"]["speakers"]) == (15, 5)
    assert roles["select"]["spoof_per_bonafide"] == 3.0
    attacks = Counter((r["official_split"], r["attack_id"]) for r in rows if r["attack_id"])
    assert {
        (r["official_split"], r["attack_id"]): r["clips"] for r in result["attack_counts"]
    } == attacks
    assert sum(r["clips"] for r in result["audio_format_counts"]) == len(rows)
    assert result["repeated_checksums"] == [{"checksums": 1, "clips": 2}]


def test_catalog_is_opened_read_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    catalog = write_manifest_sqlite([], tmp_path / "manifest.sqlite")
    monkeypatch.setattr(ex, "catalog_queries", lambda: {"bad": "DELETE FROM clips"})
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        ex.run_catalog_queries(catalog)


def test_duration_counts_pool_the_evaluation_classes(
    spec: ex.ExplorationSpec, make_rows: Callable[..., list[dict[str, Any]]]
) -> None:
    rows = make_rows()
    evaluation = [r for r in rows if r["official_split"] == "evaluation"]
    evaluation[0]["duration_seconds"], evaluation[1]["duration_seconds"] = 0.5, 31.0
    counts = ex.duration_counts(rows, spec.duration_bins)
    assert set(counts["evaluation"]) == {"all_clips"}
    entry = counts["evaluation"]["all_clips"]
    assert entry["bins"]["lt_1s"] == 1 and entry["bins"]["gt_10s"] == 1
    assert (entry["below_serving_minimum"], entry["above_serving_maximum"]) == (1, 1)
    assert set(counts["train"]) == {"bonafide", "spoof"}


@pytest.mark.parametrize(
    ("duration", "expected"),
    [
        (0.99, "lt_1s"),
        (1.0, "1s_to_2s"),
        (2.0, "2s_to_4s"),
        (4.0, "4s_to_10s"),
        (10.0, "4s_to_10s"),
        (10.01, "gt_10s"),
    ],
)
def test_duration_bin_edges(spec: ex.ExplorationSpec, duration: float, expected: str) -> None:
    assert ex._bin_of(duration, spec.duration_bins) == expected


# --- class comparison and baseline ------------------------------------------


def make_records(
    *, attack_shift: dict[str, float], seed: int = 0, clips: int = 12
) -> list[dict[str, Any]]:
    """Records whose leading silence differs per attack. Two speakers are human only."""

    rng = np.random.default_rng(seed)
    records: list[dict[str, Any]] = []
    for split, speakers in (("train", 6), ("development", 8)):
        for speaker in range(speakers):
            human_only = split == "development" and speaker < 2
            groups = {None: 0.0} if human_only else {None: 0.0, **attack_shift}
            for attack, shift in groups.items():
                for _ in range(clips):
                    records.append(
                        {
                            "clip_id": f"{split}-{len(records)}",
                            "speaker_id": f"{split}-speaker-{speaker}",
                            "attack_id": attack,
                            "label": "spoof" if attack else "bonafide",
                            "official_split": split,
                            "development_role": None
                            if split == "train"
                            else ("threshold" if speaker == 7 else "select"),
                            "duration_seconds": rng.normal(3.0, 0.5),
                            "leading_silence_seconds": 1.0 + shift + rng.normal(0, 0.1),
                            "trailing_silence_seconds": rng.normal(0.5, 0.1),
                            "edge_silence_ratio": rng.uniform(0, 0.3),
                            "leading_zero_seconds": 0.0,
                            "trailing_zero_seconds": 0.0,
                            **{flag: False for flag in ex.FLAGS},
                        }
                    )
    return records


@pytest.fixture(scope="module")
def fast_spec(spec: ex.ExplorationSpec) -> ex.ExplorationSpec:
    return replace(spec, bootstrap=replace(spec.bootstrap, n_resamples=300))


def test_baseline_finds_a_planted_shortcut(fast_spec: ex.ExplorationSpec) -> None:
    result, scores = ex.run_shortcut_baseline(
        make_records(attack_shift={"A01": 0.6, "A02": 0.6}), fast_spec
    )
    assert result["select"]["eer"] < 0.02
    assert result["reading"] == "pooled_linear_shortcut_found"
    assert result["model"]["coefficients"]["leading_silence_seconds"] > 0
    assert set(result["select_per_attack"]) == {"A01", "A02"}
    # 7 select speakers, 2 of them without spoof clips; the threshold speaker is
    # only in the whole-development row.
    assert (result["select"]["speakers"], result["select"]["speakers_with_spoof"]) == (7, 5)
    assert result["select_speakers_with_both_classes"]["speakers"] == 5
    assert result["development_all"]["speakers"] == 8
    assert len(scores) == sum(result["development_all"][k] for k in ("bonafide", "spoof"))


def test_opposite_attacks_cancel_in_the_pooled_eer_but_not_per_attack(
    fast_spec: ex.ExplorationSpec,
) -> None:
    records = make_records(attack_shift={"A01": 0.6, "A02": -0.6})
    result, _ = ex.run_shortcut_baseline(records, fast_spec)
    assert result["reading"] == "no_pooled_linear_cue_found"
    train = ex.compare_classes([r for r in records if r["official_split"] == "train"])
    assert train["A01"]["auc_vs_bonafide"]["leading_silence_seconds"] > 0.95
    assert train["A02"]["auc_vs_bonafide"]["leading_silence_seconds"] < 0.05


@pytest.mark.parametrize(
    ("interval", "reading"),
    [
        ({"ci_lower": 0.10, "ci_upper": 0.30}, "pooled_linear_shortcut_found"),
        ({"ci_lower": 0.10, "ci_upper": 0.49}, "pooled_linear_shortcut_found"),
        ({"ci_lower": 0.60, "ci_upper": 0.90}, "pooled_linear_cue_reversed"),
        ({"ci_lower": 0.51, "ci_upper": 0.90}, "pooled_linear_cue_reversed"),
        ({"ci_lower": 0.40, "ci_upper": 0.60}, "no_pooled_linear_cue_found"),
        # The bound is read, not a point EER: a low centre with ci_upper >= 50% is
        # not "found".
        ({"ci_lower": 0.20, "ci_upper": 0.60}, "no_pooled_linear_cue_found"),
        # Strict inequalities: an interval that merely touches 50% is "no cue".
        ({"ci_lower": 0.30, "ci_upper": 0.50}, "no_pooled_linear_cue_found"),
        ({"ci_lower": 0.50, "ci_upper": 0.70}, "no_pooled_linear_cue_found"),
    ],
)
def test_read_pooled_interval_is_three_way(interval: dict[str, float], reading: str) -> None:
    assert ex.read_pooled_interval(interval, 0.5) == reading
    assert reading in ex._READINGS  # every reading can be rendered


@pytest.mark.parametrize(
    ("reading", "approved"),
    [
        (
            "pooled_linear_shortcut_found",
            "**Pooled linear shortcut found.** The whole interval is below 50%, so duration "
            "and edge silence alone separate the classes to some degree.",
        ),
        (
            "pooled_linear_cue_reversed",
            "**Pooled linear cue reversed.** The whole interval is above 50%, so the linear "
            "combination of duration and edge silence learned on train separates the "
            "development classes in the *opposite* direction \u2014 a real but inverted cue, "
            "not the absence of one. See the single measurements per attack above.",
        ),
        (
            "no_pooled_linear_cue_found",
            "**No pooled linear cue found.** The interval spans 50%, so duration and edge "
            "silence alone do not separate the classes in a consistent direction. This does "
            "not mean that there is no shortcut: attacks that differ from human speech in "
            "opposite directions can cancel in a pooled EER \u2014 see the single "
            "measurements per attack above.",
        ),
    ],
)
def test_reading_text_is_verbatim_at_half(reading: str, approved: str) -> None:
    assert ex.reading_text(reading, 0.5) == approved


def test_reading_text_tracks_the_threshold() -> None:
    found = ex.reading_text("pooled_linear_shortcut_found", 0.4)
    reversed_cue = ex.reading_text("pooled_linear_cue_reversed", 0.4)
    no_cue = ex.reading_text("no_pooled_linear_cue_found", 0.4)
    assert "below 40%" in found and "50%" not in found
    assert "above 60%" in reversed_cue and "50%" not in reversed_cue
    assert "below 40%" in no_cue and "above 60%" in no_cue and "50%" not in no_cue
    # A bound that is not a whole percentage is not rounded back to the chance line.
    assert "below 49.5%" in ex.reading_text("pooled_linear_shortcut_found", 0.495)


def _reading_split_records() -> list[dict[str, Any]]:
    """``select`` speakers show a clean leading-silence shortcut; the threshold
    speakers (not in ``select``) are the reverse, so ``select`` and
    ``development_all`` reach different readings."""

    rng = np.random.default_rng(0)
    records: list[dict[str, Any]] = []

    def add(split: str, speaker: str, role: str | None, label: str, lead: float) -> None:
        for _ in range(8):
            records.append(
                {
                    "clip_id": f"{split}-{len(records)}",
                    "speaker_id": f"{split}-{speaker}",
                    "attack_id": "A01" if label == "spoof" else None,
                    "label": label,
                    "official_split": split,
                    "development_role": role,
                    "duration_seconds": 3.0 + rng.normal(0, 0.05),
                    "leading_silence_seconds": lead + rng.normal(0, 0.02),
                    "trailing_silence_seconds": 0.5 + rng.normal(0, 0.02),
                    "edge_silence_ratio": 0.1,
                    "leading_zero_seconds": 0.0,
                    "trailing_zero_seconds": 0.0,
                    **{flag: False for flag in ex.FLAGS},
                }
            )

    for s in range(4):  # train learns: more leading silence => spoof
        add("train", f"t{s}", None, "bonafide", 0.5)
        add("train", f"t{s}", None, "spoof", 1.5)
    for s in range(2):  # select: same direction as train
        add("development", f"sel{s}", "select", "bonafide", 0.5)
        add("development", f"sel{s}", "select", "spoof", 1.5)
    for s in range(2):  # threshold: reversed
        add("development", f"thr{s}", "threshold", "bonafide", 1.5)
        add("development", f"thr{s}", "threshold", "spoof", 0.5)
    return records


def test_reading_uses_the_select_role_not_all_development(fast_spec: ex.ExplorationSpec) -> None:
    result, _ = ex.run_shortcut_baseline(_reading_split_records(), fast_spec)
    threshold = fast_spec.shortcut_if_ci_upper_below
    # select alone is a clean shortcut; the whole development set, with the
    # reversed threshold speakers pooled in, is not.
    assert result["select"]["eer_interval"]["ci_upper"] < threshold
    assert (
        ex.read_pooled_interval(result["development_all"]["eer_interval"], threshold)
        != "pooled_linear_shortcut_found"
    )
    assert result["reading"] == "pooled_linear_shortcut_found"


def test_baseline_is_fitted_on_train_only(fast_spec: ex.ExplorationSpec) -> None:
    records = make_records(attack_shift={"A01": 0.6})
    changed = [
        {**r, "leading_silence_seconds": 9.0} if r["official_split"] == "development" else r
        for r in records
    ]
    first, _ = ex.run_shortcut_baseline(records, fast_spec)
    second, _ = ex.run_shortcut_baseline(changed, fast_spec)
    assert first["model"] == second["model"]


def test_baseline_and_comparison_refuse_evaluation_records(
    fast_spec: ex.ExplorationSpec,
) -> None:
    records = make_records(attack_shift={"A01": 0.6})
    evaluation = [{**r, "official_split": "evaluation"} for r in records]
    with pytest.raises(ValueError, match="train and development"):
        ex.run_shortcut_baseline([*records, evaluation[0]], fast_spec)
    with pytest.raises(ValueError, match="class comparison needs one of"):
        ex.compare_classes(evaluation)


@pytest.mark.parametrize("name", ["speaker_id", "attack_id", "edge_silence_ratio", "label"])
def test_only_the_three_declared_features_can_be_inputs(name: str) -> None:
    with pytest.raises(ValueError, match="features must be"):
        ex.feature_matrix(make_records(attack_shift={"A01": 0.6}), ["duration_seconds", name])


def test_interval_matches_the_locked_evaluation_bootstrap(spec: ex.ExplorationSpec) -> None:
    rng = np.random.default_rng(3)
    speakers = np.repeat([f"s{i}" for i in range(6)], 20)
    is_spoof = np.tile([False, True], 60)
    scores = rng.normal(is_spoof * 1.0, 1.0)
    bootstrap = replace(spec.bootstrap, n_resamples=60)
    expected = speaker_grouped_bootstrap(
        [str(i) for i in range(120)],
        ["spoof" if s else "bonafide" for s in is_spoof],
        scores,
        list(speakers),
        metric_fn=lambda _ids, labels, values, **_: compute_eer(
            np.asarray(values)[np.asarray(labels) == "bonafide"],
            np.asarray(values)[np.asarray(labels) == "spoof"],
        ).eer,
        metric_name="eer",
        spec=bootstrap,
        score_direction=SCORE_DIRECTION,
    )
    interval = ex.speaker_interval(scores, is_spoof, speakers, bootstrap)
    assert interval["ci_lower"] == pytest.approx(expected.ci_lower)
    assert interval["ci_upper"] == pytest.approx(expected.ci_upper)
    assert interval["n_valid_resamples"] == 60


def test_interval_reports_resamples_without_spoof_speakers(spec: ex.ExplorationSpec) -> None:
    speakers = np.repeat(["a", "b", "c"], 10)
    is_spoof = np.arange(30) % 2 == 0
    is_spoof[10:] = False  # only speaker "a" has spoof clips
    interval = ex.speaker_interval(
        np.linspace(0, 1, 30), is_spoof, speakers, replace(spec.bootstrap, n_resamples=200)
    )
    assert 0 < interval["n_valid_resamples"] < 200
    assert np.isfinite([interval["ci_lower"], interval["ci_upper"]]).all()


@pytest.mark.parametrize(
    ("speakers", "is_spoof", "reason"),
    [
        (["a"] * 4, [True, False] * 2, "too_few_speakers_for_bootstrap"),
        (["a", "a", "b", "b"], [False] * 4, "no_resample_with_both_classes"),
    ],
)
def test_interval_refuses_cleanly_when_it_cannot_be_computed(
    spec: ex.ExplorationSpec, speakers: list[str], is_spoof: list[bool], reason: str
) -> None:
    with pytest.raises(ex.ExplorationRefused) as refusal:
        ex.speaker_interval(
            np.linspace(0, 1, 4),
            np.array(is_spoof),
            speakers,
            replace(spec.bootstrap, n_resamples=50),
        )
    assert refusal.value.reason == reason


def test_the_run_record_alone_requires_a_reason(tmp_path: Path) -> None:
    paths = [tmp_path / name for name in ("report.json", "scores.csv", "record.json")]
    paths[2].write_text(json.dumps({"rerun_history": [], "scores_sha256": None}))
    with pytest.raises(ex.ExplorationRefused) as refusal:
        ex._rerun_history(*paths, None)
    assert refusal.value.reason == "already_scored"
    assert ex._rerun_history(*paths, "why") == [
        {"previous_run_id": None, "previous_scores_sha256": None, "reason": "why"}
    ]


@pytest.mark.parametrize("text", ["", '{"rerun_history": [', "[]", '{"rerun_history": []}'])
def test_a_damaged_run_record_is_refused(tmp_path: Path, text: str) -> None:
    paths = [tmp_path / name for name in ("report.json", "scores.csv", "record.json")]
    paths[2].write_text(text)
    with pytest.raises(ex.ExplorationRefused) as refusal:
        ex._rerun_history(*paths, "why")
    assert refusal.value.reason == "unreadable_run_record"


# --- histogram helper --------------------------------------------------------


def test_histogram_by_class_routes_each_class_and_counts_all() -> None:
    values = np.concatenate([np.full(10, 0.10), np.full(6, 2.00)])
    spoof = np.concatenate([np.zeros(10, dtype=bool), np.ones(6, dtype=bool)])
    edges, counts = ex.histogram_by_class(values, spoof)
    assert np.all(np.diff(edges) > 0)
    assert counts["bonafide"].sum() == 10 and counts["spoof"].sum() == 6
    # Bona fide are the low values, spoof the high ones: a swapped mapping would
    # put bona fide in the high bins.
    assert np.flatnonzero(counts["bonafide"]).max() < np.flatnonzero(counts["spoof"]).min()


def test_histogram_counts_every_clip_including_long_ones() -> None:
    step = ex._TRIM_STEP_SECONDS
    values = np.concatenate([step * np.arange(1, 40, dtype=float), np.array([50.0, 99.0])])
    spoof = np.zeros(values.size, dtype=bool)
    _, counts = ex.histogram_by_class(values, spoof)
    # The two long clips are clamped into the last bin; none are dropped.
    assert counts["bonafide"].sum() == values.size


# --- privacy ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("see LA_D_1047731", "clip_id"),
        ("LA_E_A5452066 is extra", "clip_id"),
        ('"speaker": "LA_0069"', "speaker_id"),
        ("read from /root/data/raw", "absolute_path"),
        ('"/home/someone/x"', "absolute_path"),
        ("`~/clone/reports`", "absolute_path"),
        ("host:/root/x", "absolute_path"),
        ("ran on Lab-Host-01.", "hostname"),
    ],
)
def test_private_content_is_found(text: str, kind: str) -> None:
    assert ex.find_private_content(text, hostname="lab-host-01.example.org") == [kind]


def test_ordinary_report_text_is_not_private() -> None:
    text = (
        "`docs/data.md`, https://example.org/a/b, ASVspoof2019_LA_dev, 16 kHz / mono, "
        "A01, and/or either, 1/2/3 counts"
    )
    assert ex.find_private_content(text, hostname="lab-host-01") == []


# --- refusals that must be clean, not tracebacks ----------------------------


def test_missing_catalog_is_refused(
    tmp_path: Path, spec: ex.ExplorationSpec, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VOICE_DETECTOR_LA_ROOT", str(tmp_path))
    with pytest.raises(ex.ExplorationRefused) as refusal:
        ex.run_measure_stage(spec=spec, manifest_dir=tmp_path, out_dir=tmp_path, workers=1)
    assert refusal.value.reason == "catalog_not_found"


def test_report_refuses_when_the_flagged_list_is_missing(
    tmp_path: Path, spec: ex.ExplorationSpec
) -> None:
    (tmp_path / ex.MEASURE_RECORD_NAME).write_text("{}")
    (tmp_path / ex.TABLE_NAME).write_text("placeholder")
    # record and table present, flagged list absent -> a clean refusal.
    with pytest.raises(ex.ExplorationRefused) as refusal:
        ex._load_measurements(tmp_path, spec, "manifest-hash")
    assert refusal.value.reason == "not_measured"


# --- the whole command on a small synthetic LA folder -----------------------

TRAIN_SPEAKERS = ("LA_0101", "LA_0102")
DEV_SPEAKERS = tuple(f"LA_{i:04d}" for i in range(1, 9))
# Bona fide only, like 7 of the 15 real select speakers.
HUMAN_ONLY = "LA_0003"
ATTACKS = tuple(f"A0{i}" for i in range(1, 7))


def write_la_tree(root: Path) -> None:
    rng = np.random.default_rng(11)
    protocols = root / "ASVspoof2019_LA_cm_protocols"
    protocols.mkdir(parents=True)
    layout = {
        "train": ("T", "ASVspoof2019_LA_train", "train.trn", TRAIN_SPEAKERS, ATTACKS),
        "development": ("D", "ASVspoof2019_LA_dev", "dev.trl", DEV_SPEAKERS, ATTACKS),
        "evaluation": ("E", "ASVspoof2019_LA_eval", "eval.trl", ("LA_0201",), ("A07",)),
    }
    for letter, folder, name, speakers, attacks in layout.values():
        audio = root / folder / "flac"
        audio.mkdir(parents=True)
        lines = []
        for speaker in speakers:
            spoofed = () if speaker == HUMAN_ONLY else attacks
            for attack in (None, None, *spoofed):
                clip_id = f"LA_{letter}_{1000000 + len(lines)}"
                label = "spoof" if attack else "bonafide"
                lines.append(f"{speaker} {clip_id} - {attack or '-'} {label}")
                lead = rng.uniform(0.3, 0.4) if attack else rng.uniform(0.05, 0.15)
                waveform = np.concatenate([silence(lead), tone(rng.uniform(0.5, 0.9))])
                if letter == "E":  # unreadable on purpose, see the end-to-end test
                    waveform = tone(0.6)
                sf.write(audio / f"{clip_id}.flac", waveform, SR, format="FLAC", subtype="PCM_16")
        (protocols / f"ASVspoof2019.LA.cm.{name}.txt").write_text("\n".join(lines) + "\n")
    enrollment = root / "ASVspoof2019_LA_asv_protocols"
    enrollment.mkdir()
    (enrollment / "ASVspoof2019.LA.asv.dev.female.trn.txt").write_text("LA_0001 LA_D_A0000001\n")
    for name in ("LA_D_A0000001", "LA_D_A0000002"):  # the second is listed nowhere
        shutil.copy(audio / f"{clip_id}.flac", root / f"ASVspoof2019_LA_dev/flac/{name}.flac")


@requires_librosa
def test_end_to_end_on_a_synthetic_la_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    project, la_root = tmp_path / "project", tmp_path / "LA"
    shutil.copytree("configs", project / "configs")
    raw = yaml.safe_load(SPEC_PATH.read_text())
    raw["bootstrap"]["n_resamples"] = 100
    raw["reading_rule"]["shortcut_if_ci_upper_below"] = 0.4
    (project / SPEC_PATH).write_text(yaml.safe_dump(raw))
    write_la_tree(la_root)
    monkeypatch.chdir(project)
    monkeypatch.setenv("VOICE_DETECTOR_LA_ROOT", str(la_root))
    monkeypatch.delenv("VOICE_DETECTOR_ARTIFACTS_DIR", raising=False)
    monkeypatch.setattr(ex, "_CHUNK_SIZE", 20)

    def run(*args: str) -> tuple[int, dict[str, Any]]:
        code = main(list(args))
        return code, json.loads(capsys.readouterr().out)

    assert run("build-manifest", "--no-expected-counts")[0] == 0
    assert run("reserve-development")[0] == 0
    # A rebuilt manifest has no development roles until they are restored.
    assert run("build-manifest", "--no-expected-counts")[0] == 0
    code, refused = run("explore-data", "--stage", "measure")
    assert code == 1 and refused["reason"] == "manifest_not_verified"
    assert run("reserve-development")[1]["record_preserved"] is True
    code, refused = run("explore-data", "--stage", "report")
    assert code == 1 and refused["reason"] == "not_measured"
    code, refused = run("explore-data", "--stage", "measure", "--workers", "0")
    assert code == 1 and refused["reason"] == "invalid_workers"

    # Truncate the evaluation audio: the exploration must never open it.
    for path in (la_root / "ASVspoof2019_LA_eval/flac").iterdir():
        path.write_bytes(b"")
    code, one = run("explore-data", "--stage", "measure")
    assert code == 0
    assert one["clips_measured"] == {"development": 58, "train": 16}
    assert not {"class_comparison", "shortcut_baseline"} & set(one)
    code, two = run("explore-data", "--stage", "measure", "--workers", "2")
    assert code == 0 and two["table_sha256"] == one["table_sha256"]
    assert "catalog_sha256" in one
    assert one["tracked_files_clean"] in (True, False, None)  # None outside a repo

    code, result = run("explore-data", "--stage", "report")
    assert code == 0, result
    reports = {p.name: p.read_text() for p in Path("reports").iterdir()}
    assert set(reports) == {
        "data_exploration.json",
        "data_exploration.md",
        "data_exclusions.md",
        "dev_reservation_frozen.json",
    }
    report = json.loads(reports["data_exploration.json"])
    assert report["shortcut_baseline"]["select"]["eer"] == 0.0
    assert "The whole interval is below 40%" in reports["data_exploration.md"]
    assert set(report["class_comparison"]) == {"train", "development"}
    assert set(report["durations"]["evaluation"]) == {"all_clips"}
    assert report["dataset_files"]["development"] == {
        "protocol_clips": 58,
        "manifest_clips": 58,
        "protocol_clips_excluded": 0,
        "files_outside_manifest": 2,
        "of_which_asv_enrollment": 1,
    }
    assert "**0 of 77 protocol clips are excluded.**" in reports["data_exclusions.md"]
    for name, text in reports.items():
        if name != "dev_reservation_frozen.json":
            assert ex.find_private_content(text) == []
            assert str(tmp_path) not in text
    out = Path("artifacts/data_exploration")
    assert len(list((out / "figures").glob("*.png"))) == 2
    with (out / "shortcut_scores.csv").open() as handle:
        assert len(list(csv.DictReader(handle))) == 58

    # The select role is not scored again without a recorded reason.
    code, refused = run("explore-data", "--stage", "report")
    assert code == 1 and refused["reason"] == "already_scored"
    code, _ = run("explore-data", "--stage", "report", "--rerun-reason", "test of the trail")
    assert code == 0
    history = json.loads(Path("reports/data_exploration.json").read_text())["rerun_history"]
    assert [entry["reason"] for entry in history] == ["test of the trail"]
    assert "not the first run" in Path("reports/data_exploration.md").read_text()

    # The scores are on disk before anything else can fail after scoring.
    scores_file = out / "shortcut_scores.csv"
    scores_bytes = scores_file.read_bytes()
    provenance = json.loads(Path("reports/data_exploration.json").read_text())["provenance"]
    assert provenance["scores_sha256"] == hashlib.sha256(scores_bytes).hexdigest()
    scores_file.unlink()

    def no_git() -> str:
        raise RuntimeError("git failed after scoring")

    with monkeypatch.context() as patched:
        # The measure record check also asks for the commit, so fail only after scoring.
        real_baseline = ex.run_shortcut_baseline

        def score_then_break_git(*args: Any) -> Any:
            result = real_baseline(*args)
            patched.setattr(ex, "git_commit", no_git)
            return result

        patched.setattr(ex, "run_shortcut_baseline", score_then_break_git)
        with pytest.raises(RuntimeError, match="after scoring"):
            run("explore-data", "--stage", "report", "--rerun-reason", "broken git")
    assert scores_file.read_bytes() == scores_bytes
    capsys.readouterr()

    # Runs that score and then fail stay in the trail, although their scores are
    # identical to the ones behind the report already on disk.
    assert run("explore-data", "--stage", "report", "--rerun-reason", "recovered")[0] == 0
    unfinished = out / "unfinished_run.json"
    assert not unfinished.exists()
    before = json.loads(Path("reports/data_exploration.json").read_text())

    def no_figures(*args: Any) -> Any:
        raise RuntimeError("figures failed")

    with monkeypatch.context() as patched:
        patched.setattr(ex, "write_figures", no_figures)
        for reason in ("first crash", "second crash"):
            with pytest.raises(RuntimeError, match="figures failed"):
                run("explore-data", "--stage", "report", "--rerun-reason", reason)
    assert scores_file.read_bytes() == scores_bytes
    # No rerun without a reason while a run is unfinished.
    code, refused = run("explore-data", "--stage", "report")
    assert code == 1 and "unfinished" in refused
    assert run("explore-data", "--stage", "report", "--rerun-reason", "after crashes")[0] == 0
    assert not unfinished.exists()
    trail = json.loads(Path("reports/data_exploration.json").read_text())["rerun_history"]
    added = trail[len(before["rerun_history"]) :]
    assert trail[: len(before["rerun_history"])] == before["rerun_history"]
    assert [entry["reason"] for entry in added] == [
        "first crash",
        "second crash",
        "after crashes",
    ]
    assert added[0]["previous_run_id"] == before["provenance"]["run_id"]
    for entry in added[1:]:
        assert entry["previous_run_id"] is None
        assert entry["previous_scores_sha256"] == hashlib.sha256(scores_bytes).hexdigest()

    before = json.loads(Path("reports/data_exploration.json").read_text())

    def no_interval(*args: Any) -> Any:
        raise RuntimeError("bootstrap failed")

    with monkeypatch.context() as patched:
        patched.setattr(ex, "speaker_interval", no_interval)
        with pytest.raises(RuntimeError, match="bootstrap failed"):
            run("explore-data", "--stage", "report", "--rerun-reason", "stops while scoring")
    assert json.loads(unfinished.read_text())["scores_sha256"] is None
    assert run("explore-data", "--stage", "report", "--rerun-reason", "after that")[0] == 0
    trail = json.loads(Path("reports/data_exploration.json").read_text())["rerun_history"]
    added = trail[len(before["rerun_history"]) :]
    assert [entry["reason"] for entry in added] == ["stops while scoring", "after that"]
    assert added[1]["previous_scores_sha256"] is None
    summary = Path("reports/data_exploration.md").read_text()
    assert "stopped before its scores were recorded: after that" in summary

    # A report file that cannot be written leaves the record in place.
    real_write = ex._atomic_write

    def no_markdown(path: Path, text: str) -> None:
        if path.name == "data_exploration.md":
            raise RuntimeError("disk full")
        real_write(path, text)

    with monkeypatch.context() as patched:
        patched.setattr(ex, "_atomic_write", no_markdown)
        with pytest.raises(RuntimeError, match="disk full"):
            run("explore-data", "--stage", "report", "--rerun-reason", "no space")
    assert unfinished.exists()
    assert run("explore-data", "--stage", "report", "--rerun-reason", "space again")[0] == 0
    assert not unfinished.exists()

    # A rerun reason carrying private content is refused before scoring.
    code, refused = run(
        "explore-data", "--stage", "report", "--rerun-reason", "ran on /root/secret/path"
    )
    assert code == 1 and refused["reason"] == "private_content_in_rerun_reason"

    # Every integrity key in the measure record is checked, not only the table.
    record_path = out / "measure_record.json"
    saved_record = record_path.read_text()
    for key, bad in (
        ("git_commit", "0" * 40),
        ("manifest_hash", "tampered"),
        ("source_sha256", {"data_exploration": "x"}),
    ):
        record_path.write_text(json.dumps({**json.loads(saved_record), key: bad}))
        code, refused = run("explore-data", "--stage", "report", "--rerun-reason", "stale check")
        assert code == 1 and refused["reason"] == "measurements_are_stale"
        assert key in refused["changed"]
    record_path.write_text(saved_record)

    # The report-level privacy scan refuses a report that would carry private content.
    monkeypatch.setattr(ex, "render_exclusions", lambda report: "leaked /root/secret/data")
    code, refused = run("explore-data", "--stage", "report", "--rerun-reason", "privacy scan")
    assert code == 1 and refused["reason"] == "private_content_in_report"
    assert unfinished.exists()

    # A changed table is refused.
    with (out / "clip_measurements.csv").open("a") as handle:
        handle.write("\n")
    code, refused = run("explore-data", "--stage", "report", "--rerun-reason", "x")
    assert code == 1 and refused["changed"] == ["table_sha256"]
