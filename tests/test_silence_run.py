"""probe-dev's run on synthetic audio with fake scorers: subset, donors, pairing, store.

Torch-free. The fake scorer reads the same windows and columns as the CNN, so
the column split and the scoring path are exercised end to end.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from voice_detector import silence_probes as sp
from voice_detector import silence_store as ss
from voice_detector.preprocessing import window_spans


@dataclasses.dataclass(frozen=True)
class ColumnScores:  # the shape of cnn_scoring.ColumnScores, without importing torch
    window_scores: np.ndarray
    column_scores: np.ndarray
    spans: tuple


def repeat_pad(waveform: np.ndarray, target: int) -> np.ndarray:  # cnn_dataset.repeat_pad
    if waveform.size >= target:
        return waveform[:target]
    return np.tile(waveform, target // waveform.size + 1)[:target]


ROOT = Path(__file__).resolve().parents[1]
PROBES = ROOT / "configs" / "silence" / "probes.yaml"
SR = 16000
MEL = {"window_seconds": 4.0, "sample_rate_hz": SR, "n_fft": 400, "hop_length": 160}
GEOMETRY = sp.ColumnGeometry.from_mel(MEL)
GROUPS = ("bonafide", "A01", "A02")
PER_GROUP = 6


def shape_of(clip_id: str) -> tuple[float, float, float, float]:
    """(lead, core, trail, noise floor) seconds, fixed by the clip ID."""

    rng = random.Random(clip_id)
    if clip_id.endswith("_short"):
        return 0.4, 0.15, 0.3, 1e-3
    return rng.uniform(0.0, 0.9), rng.uniform(0.6, 4.5), rng.uniform(0.0, 0.5), 1e-3


def synth(clip_id: str) -> np.ndarray:
    lead, core, trail, floor = shape_of(clip_id)
    seed = int.from_bytes(clip_id.encode()[-8:].rjust(8, b"\0"), "big") % 2**32
    rng = np.random.default_rng(seed)
    a, b, c = (int(round(v * SR)) for v in (lead, core, trail))
    wave = rng.normal(0, floor, a + b + c)
    wave[a : a + b] += 0.3 * np.sin(2 * np.pi * 180 * np.arange(b) / SR)
    return wave.astype(np.float32)


def select_rows() -> list[dict[str, Any]]:
    rows = []
    for group in GROUPS:
        for i in range(PER_GROUP):
            suffix = "_short" if i == 0 and group == "A01" else ""
            rows.append(
                {
                    "clip_id": f"D_{group}_{i:02d}{suffix}",
                    "label": "bonafide" if group == "bonafide" else "spoof",
                    "attack_id": None if group == "bonafide" else group,
                    "speaker_id": f"S{i % 3}",
                    "official_split": "development",
                    "development_role": "select",
                    "local_path": "x",
                    "checksum_sha256": "0" * 64,
                }
            )
    return rows


def train_rows(label: str) -> list[dict[str, Any]]:
    return [
        {
            "clip_id": f"T_{label}_{i}",
            "label": label,
            "attack_id": None if label == "bonafide" else "A01",
            "speaker_id": "T0",
            "official_split": "train",
            "development_role": None,
            "local_path": "x",
            "checksum_sha256": "0" * 64,
        }
        for i in range(3)
    ]


class FakeScorer:
    """Columns score the mean absolute amplitude they read, scaled per model."""

    def __init__(self, scale: float) -> None:
        self.scale = scale
        self.threshold = 0.0

    def score_with_columns(self, waveform: np.ndarray) -> ColumnScores:
        spans = window_spans(waveform.size, window_samples=GEOMETRY.window_samples, n_fft=400)
        columns = []
        for start, stop in spans:
            window = repeat_pad(waveform[start:stop], GEOMETRY.window_samples)
            values = []
            for t in range(GEOMETRY.n_columns):
                p0, p1 = GEOMETRY.samples(t)
                values.append(self.scale * float(np.log(np.mean(np.abs(window[p0:p1])) + 1e-6)))
            columns.append(values)
        column_scores = np.array(columns, dtype=np.float64)
        return ColumnScores(column_scores.mean(axis=1), column_scores, spans)


class Bundle:
    def __init__(self, name: str) -> None:
        self.path = Path(name)
        self.pin = sp.BundlePin(name, "0" * 64, "phase1", "clean", 1)
        self.descriptor = type("D", (), {"threshold": 0.0, "run_record": {"mel_config": MEL}})()


class Decodes:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def __call__(self, row) -> np.ndarray:
        self.calls.append(str(row["clip_id"]))
        return synth(str(row["clip_id"]))


def make_preflight(tmp_path: Path, *, models=("m_a", "m_b"), rows=None, **inputs) -> sp.Preflight:
    settings = dataclasses.replace(
        sp.load_probe_settings(PROBES, sample_rate_hz=SR), spoof_per_attack=4
    )
    values = dict(
        probes_path=PROBES,
        bundle_dirs=(),
        pins_path=PROBES,
        manifest_dir=tmp_path,
        reservation_path=tmp_path,
        out_dir=tmp_path / "store",
        report_path=tmp_path / "report.json",
    )
    return sp.Preflight(
        inputs=sp.ProbeInputs(**{**values, **inputs}),
        settings=settings,
        trim_rule={"top_db": 30.0, "min_duration_seconds": 0.3},
        bundles=[Bundle(name) for name in models],
        tolerances=None,
        select=select_rows() if rows is None else rows,
        pool_rows={label: train_rows(label) for label in ("bonafide", "spoof")},
        out_dir=tmp_path / "store",
        report_path=tmp_path / "report.json",
        rerun_history=[],
    )


SCALES = {"m_a": 1.0, "m_b": -0.5}


def run(pre: sp.Preflight, decode=None) -> sp.ProbeResult:
    """A smoke-mode run: the fake models have no recorded metrics to gate on."""

    return sp.run_probes(
        pre,
        load_scorer=lambda bundle: FakeScorer(SCALES[bundle.pin.name]),
        decode=decode or Decodes(),
    )


def smoke(tmp_path: Path, **kwargs) -> sp.Preflight:
    return make_preflight(tmp_path, max_clips=PER_GROUP, **kwargs)


# -- test 3: the role check comes before any decode ----------------------------


@pytest.mark.parametrize(
    "change",
    [
        {"development_role": "threshold"},
        {"official_split": "evaluation", "development_role": None},
        {"official_split": "train", "development_role": None},
    ],
)
def test_a_row_outside_select_is_refused_before_any_decode(tmp_path, change):
    rows = select_rows()
    rows[3] = {**rows[3], **change}
    decode, loaded = Decodes(), []
    with pytest.raises(sp.ProbeRefused) as caught:
        sp.run_probes(
            make_preflight(tmp_path, rows=rows),
            load_scorer=lambda b: loaded.append(b) or FakeScorer(1.0),
            decode=decode,
        )
    assert caught.value.reason == "row_not_select"
    assert decode.calls == [] and loaded == []


def test_a_pool_row_outside_train_is_refused_before_any_decode(tmp_path):
    pre = make_preflight(tmp_path)
    pre.pool_rows["bonafide"][0] = {**pre.pool_rows["bonafide"][0], "official_split": "development"}
    decode = Decodes()
    with pytest.raises(sp.ProbeRefused) as caught:
        run(pre, decode)
    assert caught.value.reason == "pool_rows_invalid" and decode.calls == []


# -- test 12: the subset -----------------------------------------------------------


def test_the_subset_is_deterministic_and_ignores_row_order():
    settings = dataclasses.replace(
        sp.load_probe_settings(PROBES, sample_rate_hz=SR), spoof_per_attack=3
    )
    rows = select_rows()
    first = sp.draw_subset(rows, settings)
    shuffled = rows[:]
    random.Random(4).shuffle(shuffled)
    again = sp.draw_subset(shuffled, settings)
    assert [r["clip_id"] for r in first] == [r["clip_id"] for r in again]
    assert sp.subset_hash(first) == sp.subset_hash(again) == sp.subset_hash(list(reversed(first)))
    groups = [sp.clip_group(r) for r in first]
    assert groups.count("bonafide") == PER_GROUP and groups.count("A01") == 3
    # One attack's draw does not depend on the other attacks' clips.
    fewer = [r for r in rows if r["attack_id"] != "A02"] + [
        r for r in rows if r["attack_id"] == "A02"
    ][:3]
    kept = {r["clip_id"] for r in sp.draw_subset(fewer, settings) if r["attack_id"] == "A01"}
    assert kept == {r["clip_id"] for r in first if r["attack_id"] == "A01"}


def test_all_spoof_takes_every_select_spoof_clip():
    settings = sp.load_probe_settings(PROBES, sample_rate_hz=SR)
    assert len(sp.draw_subset(select_rows(), settings, all_spoof=True)) == len(select_rows())


def test_too_few_clips_of_an_attack_are_refused():
    settings = sp.load_probe_settings(PROBES, sample_rate_hz=SR)  # 500 per attack
    with pytest.raises(sp.ProbeRefused) as caught:
        sp.draw_subset(select_rows(), settings)
    assert caught.value.reason == "subset_invalid"


# -- test 13: donors -------------------------------------------------------------


def test_donors_do_not_depend_on_the_models_or_their_order(tmp_path):
    one = run(smoke(tmp_path / "a", models=("m_a", "m_b")))
    two = run(smoke(tmp_path / "b", models=("m_b", "m_a")))
    only = run(smoke(tmp_path / "c", models=("m_b",)))
    assert one.donor_sha256 == two.donor_sha256 == only.donor_sha256
    assert one.edits == two.edits == only.edits
    for condition in sp.CONDITIONS:
        assert one.scores[condition]["m_b"] == only.scores[condition]["m_b"]


def test_no_clip_is_its_own_donor_and_short_cores_never_donate(tmp_path):
    pre = smoke(tmp_path)
    facts = {
        str(r["clip_id"]): sp.clip_facts(
            r, synth(str(r["clip_id"])), pre.settings, pre.trim_rule, GEOMETRY
        )
        for r in pre.select
    }
    assert facts["D_A01_00_short"].short_core
    for condition in ("shuffle-control", "shuffle-test"):
        donors = sp.draw_donors(pre.select, facts, pre.settings, condition)
        assert all(clip != donor for clip, donor in donors.items())
        assert "D_A01_00_short" not in donors.values()
    control = sp.draw_donors(pre.select, facts, pre.settings, "shuffle-control")
    assert all(clip.split("_")[1] == donor.split("_")[1] for clip, donor in control.items())
    test = sp.draw_donors(pre.select, facts, pre.settings, "shuffle-test")
    assert any(clip.split("_")[1] != donor.split("_")[1] for clip, donor in test.items())


# -- test 14: pairing --------------------------------------------------------------


def test_every_condition_holds_the_same_clips_and_skipped_clips_keep_natural(tmp_path):
    result = run(smoke(tmp_path))
    clips = {str(r["clip_id"]) for r in result.subset}
    for condition in sp.CONDITIONS:
        for model in result.models:
            assert set(result.scores[condition][model]) == clips
        assert set(result.edits[condition]) == clips
    short = "D_A01_00_short"
    for condition in ("shuffle-control", "shuffle-test", "tone-real", "tone-fake"):
        assert result.edits[condition][short] == "short_core"
        for model in result.models:
            assert result.scores[condition][model][short] == result.scores["natural"][model][short]
    assert result.edits["trim-30"][short] == "kept_original"
    assert result.edits["add-1s"][short] == "edited"  # add-1s edits every clip


def test_the_store_holds_every_condition_with_its_hashes(tmp_path):
    result = run(smoke(tmp_path))
    meta = json.loads((tmp_path / "store" / ss.STORE_META_NAME).read_text())
    assert meta["subset_sha256"] == result.subset_sha256
    assert set(meta["donor_sha256"]) == {"shuffle-control", "shuffle-test"}
    assert set(meta["files_sha256"]) == {
        ss.FACTS_NAME,
        ss.COLUMN_MEANS_NAME,
        ss.NATURAL_SELECT_NAME,
        ss.RUN_NAME,
        *sp.CONDITIONS,
    }
    natural = ss.read_condition(tmp_path / "store", "natural")
    assert len(natural) == len(result.subset) * 2
    assert all(row["edges_left_out_score"] for row in natural if row["clip_id"] != "x")
    trims = ss.read_condition(tmp_path / "store", "trim-20")
    assert all(row["edges_left_out_score"] == "" for row in trims)


def test_the_spoof_pool_is_released_and_both_pools_are_described(tmp_path):
    result = run(smoke(tmp_path))
    assert set(result.pools) == {"bonafide", "spoof"}
    for label, entry in result.pools.items():
        assert entry["label"] == label
        assert entry["n_segments"] > 0
        assert "segments_per_group_and_side" in entry


def test_a_failed_gate_keeps_the_predictions_and_the_parity_table_only(tmp_path):
    pre = make_preflight(tmp_path)  # not smoke: the gate is checked
    pre.select = sp._limit(pre.select, PER_GROUP)
    with pytest.raises(sp.ProbeRefused) as caught:
        run(pre)  # the fake bundles record no dev_select_metrics
    assert caught.value.reason == "parity_failed"
    out = tmp_path / "store"
    written = sorted(p.name for p in out.iterdir())
    assert written == [ss.ATTEMPTS_DIR_NAME, ss.PARITY_NAME, ss.STORE_DIR_NAME]
    (attempt,) = ss.read_attempts(out)
    assert attempt["outcome"] == "parity_failed" and attempt["store_sha256"] is None
    kept = out / ss.STORE_DIR_NAME / f"{ss.NATURAL_SELECT_NAME}.csv"
    assert [p.name for p in kept.parent.iterdir()] == [kept.name]
    parity = json.loads((out / ss.PARITY_NAME).read_text())
    assert parity["natural_select_sha256"] == hashlib.sha256(kept.read_bytes()).hexdigest()
    assert len(kept.read_text().splitlines()) == 1 + 2 * len(pre.select)
    assert not (tmp_path / "report.json").exists()


def test_a_nonfinite_score_is_refused(tmp_path):
    class Broken(FakeScorer):
        def score_with_columns(self, waveform):
            result = super().score_with_columns(waveform)
            return ColumnScores(result.window_scores * np.nan, result.column_scores, result.spans)

    with pytest.raises(sp.ProbeRefused) as caught:
        sp.run_probes(smoke(tmp_path), load_scorer=lambda b: Broken(1.0), decode=Decodes())
    assert caught.value.reason == "nonfinite_score"


def test_the_store_holds_one_fact_row_per_select_clip(tmp_path):
    result = run(smoke(tmp_path))
    rows = ss.read_condition(tmp_path / "store", ss.FACTS_NAME)
    assert [r["clip_id"] for r in rows] == sorted(result.facts)
    short = next(r for r in rows if r["clip_id"] == "D_A01_00_short")
    assert short["short_core"] == "1" and short["n_windows"] == "1"
    assert all(len(r["edge_columns"].split(";")) == int(r["n_windows"]) for r in rows)


def test_a_rerun_sets_the_old_store_aside(tmp_path):
    run(smoke(tmp_path))
    stale = tmp_path / "store" / ss.STORE_DIR_NAME / "stale.csv"
    stale.write_text("from the first run")
    run(smoke(tmp_path))
    assert not stale.exists()
    (aside,) = (tmp_path / "store").glob("previous-*")
    assert (aside / ss.STORE_DIR_NAME / "stale.csv").is_file()
    assert (aside / ss.STORE_META_NAME).is_file()


def test_a_changed_store_file_is_refused_on_reading(tmp_path):
    run(smoke(tmp_path))
    path = tmp_path / "store" / ss.STORE_DIR_NAME / "trim-20.csv"
    path.write_text(path.read_text() + "\n")
    with pytest.raises(sp.ProbeRefused) as caught:
        ss.read_condition(tmp_path / "store", "trim-20")
    assert caught.value.reason == "store_mismatch"


def test_the_attempt_record_holds_the_outcome_and_the_store_hash(tmp_path):
    result = run(smoke(tmp_path))
    (attempt,) = ss.read_attempts(tmp_path / "store")
    assert (attempt["outcome"], attempt["store_sha256"]) == ("scored", result.store_sha256)
    assert attempt["run_id"] == ss.read_run(tmp_path / "store")[0]["run_id"]


def test_a_refusal_while_scoring_is_the_attempts_outcome(tmp_path):
    class Broken(FakeScorer):
        def score_with_columns(self, waveform):
            result = super().score_with_columns(waveform)
            return ColumnScores(result.window_scores * np.nan, result.column_scores, result.spans)

    with pytest.raises(sp.ProbeRefused):
        sp.run_probes(smoke(tmp_path), load_scorer=lambda b: Broken(1.0), decode=Decodes())
    (attempt,) = ss.read_attempts(tmp_path / "store")
    assert attempt["outcome"] == "nonfinite_score"


def test_a_pool_checksum_mismatch_keeps_its_reason(tmp_path):
    decode = Decodes()
    pre = smoke(tmp_path)
    train = {r["clip_id"] for rows in pre.pool_rows.values() for r in rows}

    def checked(row):
        if row["clip_id"] in train:
            raise sp.ProbeRefused("audio_checksum_mismatch", clip_id=row["clip_id"])
        return decode(row)

    with pytest.raises(sp.ProbeRefused) as caught:
        run(pre, decode=checked)
    assert caught.value.reason == "audio_checksum_mismatch"
