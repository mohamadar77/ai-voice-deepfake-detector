"""probe-dev (WP3a, #84): settings, pins, the gate and every refusal before decoding.

Torch-free: bundles hold run records and placeholder model files only. The
column split's torch tests are in ``test_cnn_scoring.py`` and run in CI.
"""

from __future__ import annotations

import json
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from test_eval_cli import _cnn_bundle, _lr_bundle, _metrics, _reserved

from voice_detector import edge_policy as ep
from voice_detector import silence_probes as sp
from voice_detector import silence_store as ss
from voice_detector.eval_scoring import ParityTolerances, dev_parity
from voice_detector.hashing import hash_directory
from voice_detector.manifest import (
    CodeState,
    build_catalog_meta,
    compute_manifest_hash,
    manifest_summary,
    write_manifest_sqlite,
)
from voice_detector.metrics import evaluate_clip_scores
from voice_detector.reservation import ROLE_SELECT
from voice_detector.scoring import DECISION_RULE, SCORE_DIRECTION

ROOT = Path(__file__).resolve().parents[1]
PROBES = ROOT / "configs" / "silence" / "probes.yaml"
PINS = ROOT / "configs" / "silence" / "bundle_pins.yaml"
ROBUSTNESS = ROOT / "configs" / "robustness_spec.yaml"
PROTOCOL = ROOT / "configs" / "evaluation_protocol.yaml"
STUDY = ROOT / "configs" / "cnn_study.yaml"
SR = 16000
CLEAN = CodeState("c" * 40, (), None)


def refused(reason: str, call, *args, **kwargs) -> sp.ProbeRefused:
    with pytest.raises(sp.ProbeRefused) as caught:
        call(*args, **kwargs)
    assert caught.value.reason == reason, caught.value
    return caught.value


def settings_text(**replace: str) -> str:
    text = PROBES.read_text(encoding="utf-8")
    for old, new in replace.items():
        assert old in text, old
        text = text.replace(old, new)
    return text


def write(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


# -- settings v2 (tests 4 and 23) --------------------------------------------


def test_the_committed_settings_are_the_designs():
    settings = sp.load_probe_settings(PROBES, sample_rate_hz=SR)
    assert settings.conditions == sp.CONDITIONS
    assert settings.spoof_per_attack == 500
    assert settings.trims == {"trim-30": 30.0, "trim-20": 20.0, "trim-40": 40.0}
    assert (settings.slw_min_windows, settings.slw_min_edge_share) == (2, 0.9)
    assert settings.target_fpr == 0.05
    assert (settings.n_resamples, settings.bootstrap_seed) == (10000, 20261228)
    assert settings.confidence_level == 0.95
    assert settings.readings == sp.Readings(0.03, 0.01, 0.05, 0.02, 0.02, 0.03)
    assert settings.edge.seed == 20261228
    assert ep.PROBES_VERSION == "silence-probes-v2"


def test_an_unknown_condition_is_refused(tmp_path):
    path = write(tmp_path, "p.yaml", settings_text(**{"add-1s]": "add-1s, codec]"}))
    error = refused("unknown_condition", sp.load_probe_settings, path, sample_rate_hz=SR)
    assert error.details["unknown"] == ["codec"]


@pytest.mark.parametrize(
    "old, new",
    [
        (", add-1s]", "]"),  # a condition left out
        ("[natural, shuffle-control", "[shuffle-control, natural"),
        ("tone-fake, add-1s]", "tone-fake, add-1s, add-1s]"),
        ("spoof_per_attack: 500", "spoof_per_attack: 0"),
        ("bonafide: all", "bonafide: 100"),
        ("donors: scored_clips", "donors: all_select"),
        ("trim-40: 40}", "trim-40: 40, trim-50: 50}"),
        ("min_edge_share: 0.9", "min_edge_share: 1.5"),
        ("target_fpr: 0.05", "target_fpr: 5"),
        ("condition: natural}", "condition: trim-30}"),
        ("unit: speaker", "unit: clip"),
        ("n_resamples: 10000", "n_resamples: 10000.5"),
        ("confidence_level: 0.95", "confidence_level: 95"),
        ("attack_lower: 0.02}", "attack_lower: 0.02, extra: 1}"),
        ("small: {pooled_upper: 0.02, attack: 0.03}", "small: {pooled_upper: 0.02}"),
        ("edge_column: any_overlap", "edge_column: majority"),
    ],
)
def test_settings_that_cannot_be_honoured_are_refused(tmp_path, old, new):
    path = write(tmp_path, "p.yaml", settings_text(**{old: new}))
    refused("probe_settings_invalid", sp.load_probe_settings, path, sample_rate_hz=SR)


def test_an_unknown_or_repeated_key_is_still_refused(tmp_path):
    unknown = write(tmp_path, "u.yaml", PROBES.read_text(encoding="utf-8") + "workers: 4\n")
    error = refused("probe_settings_invalid", sp.load_probe_settings, unknown, sample_rate_hz=SR)
    assert "exactly these keys" in error.details["detail"]
    repeated = write(tmp_path, "r.yaml", PROBES.read_text(encoding="utf-8") + "donors: x\n")
    error = refused("probe_settings_invalid", sp.load_probe_settings, repeated, sample_rate_hz=SR)
    assert "duplicate key" in error.details["detail"]


def test_a_v1_document_is_refused_with_its_own_reason(tmp_path):
    """The v1 file of #174, as merged: never read as v2."""

    v1 = "\n".join(
        [
            "version: silence-probes-v1",
            'declared_on: "2026-12-28"',
            "sample_rate_hz: 16000",
            "seed: 20261228",
            "cut: {top_db: 30.0, frame_length: 400, hop_length: 160, min_core_seconds: 0.3}",
            "pool: {min_segment_seconds: 0.25}",
            "crossfade_seconds: 0.01",
            "add_seconds: 1.0",
            "",
        ]
    )
    path = write(tmp_path, "v1.yaml", v1)
    with pytest.raises(ep.ProbeSettingsVersionError, match="v1 predates probe-dev"):
        ep.load_edge_settings(path, sample_rate_hz=SR)
    error = refused("probe_settings_invalid", sp.load_probe_settings, path, sample_rate_hz=SR)
    assert error.details["found_version"] == "silence-probes-v1"
    assert "silence-probes-v2" in error.details["hint"]
    # v1 keys under a v2 label are not v2 either.
    relabelled = write(tmp_path, "v1as2.yaml", v1.replace("-v1", "-v2"))
    refused("probe_settings_invalid", sp.load_probe_settings, relabelled, sample_rate_hz=SR)


# -- trims (tests 1 and 2) ----------------------------------------------------


def burst(lead=0.8, core=1.0, trail=0.5, floor=1e-3, seed=0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a, b, c = (int(round(v * SR)) for v in (lead, core, trail))
    wave = rng.normal(0, floor, a + b + c)
    wave[a : a + b] += 0.3 * np.sin(2 * np.pi * 220 * np.arange(b) / SR)
    return wave.astype(np.float32)


def test_trim_30_is_the_frozen_silence_trim_sample_for_sample():
    from voice_detector.eval_scoring import apply_condition, load_robustness_spec

    settings = sp.load_probe_settings(PROBES, sample_rate_hz=SR)
    rule = sp.check_trim_rule(settings, ROBUSTNESS)
    spec = load_robustness_spec(ROBUSTNESS, required=("silence_trim",))
    for seed in range(3):
        wave = burst(seed=seed)
        frozen = apply_condition(
            wave, clip_id="x", condition="silence_trim", spec=spec, sample_rate_hz=SR
        )
        ours = sp.trim_waveform(wave, settings.trims["trim-30"], rule, sample_rate_hz=SR)
        assert np.array_equal(ours.waveform, frozen.waveform)
        assert ours.kept_original == frozen.kept_original
        # The probe's finer 400/160 cut would leave a different core.
        assert not np.array_equal(ours.waveform, ep.cut_edges(wave, settings.edge).core)


def test_the_other_trims_change_only_top_db():
    settings = sp.load_probe_settings(PROBES, sample_rate_hz=SR)
    rule = sp.check_trim_rule(settings, ROBUSTNESS)
    wave = burst(floor=3e-3)
    lengths = [
        sp.trim_waveform(wave, settings.trims[name], rule, sample_rate_hz=SR).waveform.size
        for name in ("trim-20", "trim-30", "trim-40")
    ]
    assert lengths[0] <= lengths[1] <= lengths[2]


def test_a_changed_top_db_in_the_robustness_spec_is_refused(tmp_path):
    settings = sp.load_probe_settings(PROBES, sample_rate_hz=SR)
    text = ROBUSTNESS.read_text(encoding="utf-8")
    assert "  top_db: 30\n" in text
    drifted = write(
        tmp_path, "robustness_spec.yaml", text.replace("  top_db: 30\n", "  top_db: 25\n")
    )
    error = refused("trim_rule_drifted", sp.check_trim_rule, settings, drifted)
    assert (error.details["declared"], error.details["frozen"]) == (30.0, 25.0)


def test_a_trim_short_of_the_minimum_keeps_the_clip():
    settings = sp.load_probe_settings(PROBES, sample_rate_hz=SR)
    rule = sp.check_trim_rule(settings, ROBUSTNESS)
    wave = burst(core=0.1)
    result = sp.trim_waveform(wave, 30.0, rule, sample_rate_hz=SR)
    assert result.kept_original and np.array_equal(result.waveform, wave)


# -- subset and donor draws ------------------------------------------------------


def draw_rows() -> list[dict[str, Any]]:
    def row(clip_id: str, label: str, attack: str | None = None) -> dict[str, Any]:
        found = {"clip_id": clip_id, "label": label, "official_split": "development"}
        return {**found, "development_role": ROLE_SELECT, "speaker_id": "s", "attack_id": attack}

    rows = [row(f"b{i:03d}", "bonafide") for i in range(12)]
    return rows + [
        row(f"{a}_{i:03d}", "spoof", a) for a in ("A01", "A02", "A03") for i in range(20)
    ]


def test_the_draws_are_the_ones_made_before_they_were_shared_with_training():
    """The hashes were taken from the code before ``draw_subset_rows`` was split out."""

    edge = sp.load_probe_settings(PROBES, sample_rate_hz=SR).edge
    assert edge.seed == 20261228
    subset = sp.draw_subset_rows(draw_rows(), spoof_per_attack=7, seed=edge.seed)
    assert (len(subset), sp.subset_hash(subset)) == (
        33,
        "de7f6d5d938605a0315bdd3de35a58f29cb15b4cfb9f784eb07227d18f50d0ba",
    )
    short_core = [r["clip_id"] for r in subset if r["clip_id"].endswith("3")]
    drawn = {
        condition: sp.donor_hash(sp.draw_donor_ids(subset, short_core, edge.seed, condition))
        for condition in ("shuffle-test", "shuffle-control")
    }
    assert drawn == {
        "shuffle-test": "02bbd6c7fab9f925eb249055a1d6f32c8722739dbc07aa753c30822d333d8174",
        "shuffle-control": "cfad7066216d1528cf0b909766de2b8d721d631d31de45b3cc3047e3d6c9839f",
    }


# -- pins (test 6) --------------------------------------------------------------


def test_the_pins_are_the_freeze_records_cnn_hashes():
    pins = sp.load_bundle_pins(PINS)
    freeze = json.loads((ROOT / "reports" / "evaluation_freeze_g2.json").read_text())
    # the candidate_id and bundle_hash fields only
    frozen = {c["candidate_id"]: c["bundle_hash"] for c in freeze["candidates"]}
    assert len(pins) == 4
    assert {n: p.bundle_hash for n, p in pins.items()} == {n: frozen[n] for n in pins}
    assert {p.family for p in pins.values()} == {"clean", "augmented"}
    assert all(p.stage == "phase1" for p in pins.values())


@pytest.mark.parametrize(
    "old, new",
    [
        ("version: silence-bundle-pins-v1", "version: silence-bundle-pins-v0"),
        (
            "    stage: phase1\n    family: clean\n    seed: 20261004\n  cnn_clean_seed2",
            "    stage: phase2\n    family: clean\n    seed: 20261004\n  cnn_clean_seed2",
        ),
        ("    seed: 20261005\n  cnn_augmented_seed1", "    seed: x\n  cnn_augmented_seed1"),
        (
            "    family: augmented\n    seed: 20261005\n",
            "    family: augmented\n    seed: 20261005\n    arm: control\n",
        ),
        ('"7e4ba4695214', '"7E4BA4695214'),
    ],
)
def test_a_bad_pins_file_is_refused(tmp_path, old, new):
    text = PINS.read_text(encoding="utf-8")
    assert old in text
    path = write(tmp_path, "pins.yaml", text.replace(old, new, 1))
    refused("bundle_pins_invalid", sp.load_bundle_pins, path)


def study_pin(**fields: Any) -> dict[str, Any]:
    return {
        "bundle_hash": "a" * 64,
        "stage": "e2",
        "family": "clean",
        "seed": 20261004,
        "arm": "treated",
        "checkpoint": "shuffle_best",
        **fields,
    }


def write_pin(tmp_path: Path, entry: dict[str, Any]) -> Path:
    text = yaml.safe_dump({"version": sp.PINS_VERSION, "pins": {"b": entry}})
    return write(tmp_path, "pins.yaml", text)


def test_a_study_pin_names_its_arm_and_checkpoint(tmp_path):
    pin = sp.load_bundle_pins(write_pin(tmp_path, study_pin()))["b"]
    assert (pin.stage, pin.arm, pin.checkpoint) == ("e2", "treated", "shuffle_best")


@pytest.mark.parametrize(
    "fields",
    [
        {"arm": "control"},  # not the arm of E2
        {"checkpoint": "best"},
        {"arm": None},
        {"stage": "e3"},
        {"stage": "phase1"},  # a Phase 1 pin has neither arm nor checkpoint
        {"epoch": 3},
    ],
)
def test_a_bad_study_pin_is_refused(tmp_path, fields):
    path = write_pin(tmp_path, study_pin(**fields))
    refused("bundle_pins_invalid", sp.load_bundle_pins, path)


@pytest.mark.parametrize("key", ["arm", "checkpoint"])
def test_a_study_pin_without_arm_or_checkpoint_is_refused(tmp_path, key):
    entry = study_pin()
    del entry[key]
    refused("bundle_pins_invalid", sp.load_bundle_pins, write_pin(tmp_path, entry))


# -- output paths and reruns (tests 20, 21 and 22) -------------------------------


@pytest.fixture
def repo(tmp_path) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    (root / ".gitignore").write_text("artifacts/\n", encoding="utf-8")
    (root / "reports").mkdir()
    (root / "reports" / "tracked.json").write_text("{}", encoding="utf-8")
    (root / "artifacts").mkdir()
    subprocess.run(
        ["git", "-C", str(root), "add", ".gitignore", "reports/tracked.json"], check=True
    )
    return root


def test_ignored_and_outside_paths_are_accepted(repo, tmp_path):
    sp.check_output_paths(repo / "artifacts" / "store", repo / "artifacts" / "silence_probes.json")
    sp.check_output_paths(tmp_path / "outside" / "store", tmp_path / "outside" / "report.json")


@pytest.mark.parametrize(
    "report", ["reports/silence_probes.json", "reports/tracked.json", "silence_probes.json"]
)
def test_a_report_in_tracked_or_unignored_space_is_refused(repo, report):
    refused(
        "report_path_not_ignored",
        sp.check_output_paths,
        repo / "artifacts" / "store",
        repo / report,
    )


@pytest.mark.parametrize("out_dir", ["store", "reports", "."])
def test_a_store_in_tracked_or_unignored_space_is_refused(repo, tmp_path, out_dir):
    refused("out_dir_not_ignored", sp.check_output_paths, repo / out_dir, tmp_path / "r.json")


@pytest.mark.parametrize(
    "out_dir, report",
    [("o", "o"), ("o", "o/report.json"), ("o/r.json/store", "o/r.json"), ("o/x/..", "o")],
)
def test_overlapping_outputs_are_refused(tmp_path, out_dir, report):
    refused("output_paths_overlap", sp.check_output_paths, tmp_path / out_dir, tmp_path / report)


def test_any_store_file_makes_a_reason_necessary(tmp_path):
    out_dir, report = tmp_path / "store", tmp_path / "report.json"
    assert sp.rerun_history(out_dir, report, None) == []
    out_dir.mkdir()
    (out_dir / ss.STORE_META_NAME).write_text("{}", encoding="utf-8")
    refused("already_scored", sp.rerun_history, out_dir, report, None)
    (entry,) = sp.rerun_history(out_dir, report, "the store of a failed run")
    assert entry["untraced"] is True and len(entry["store_sha256"]) == 64


@pytest.mark.parametrize("content", ["{", "[]", "{}", '{"provenance": {"run_id": 7}}'])
def test_a_report_that_cannot_be_read_is_refused(tmp_path, content):
    report = tmp_path / "report.json"
    report.write_text(content, encoding="utf-8")
    refused("unreadable_report", sp.rerun_history, tmp_path / "store", report, "again")


# -- bundles and the whole preflight (tests 5 and 7, and 4.5) --------------------


def write_catalog(manifest_dir: Path, rows: list[dict[str, Any]]) -> None:
    rows = [{**row, "local_path": f"audio/{row['clip_id']}.flac"} for row in rows]
    summary = manifest_summary(rows, manifest_hash=compute_manifest_hash(rows), missing=[])
    meta = build_catalog_meta(summary, json.dumps(summary, sort_keys=True), with_checksum=True)
    catalog = manifest_dir / "manifest.sqlite"
    catalog.unlink(missing_ok=True)
    write_manifest_sqlite(rows, catalog, meta=meta)


SELECT_THRESHOLD = 0.5


def select_metrics() -> dict[str, Any]:
    """A complete ``dev_select_metrics`` block with the reservation's select counts.

    Two false alarms and five misses: unequal, so ``fp`` and ``fn`` cannot stand
    in for each other in the totals.
    """

    counts = _metrics(ROLE_SELECT)
    labels = ["bonafide"] * counts["n_bonafide"] + ["spoof"] * counts["n_spoof"]
    return evaluate_clip_scores(
        [str(i) for i in range(len(labels))],
        labels,
        np.array(
            [1.0] * 2
            + [0.0] * (counts["n_bonafide"] - 2)
            + [0.0] * 5
            + [1.0] * (counts["n_spoof"] - 5)
        ),
        threshold=SELECT_THRESHOLD,
        score_direction=SCORE_DIRECTION,
    ).as_dict()


class Env:
    """A synthetic catalog, reservation, bundles and pins in ``tmp_path``."""

    def __init__(self, tmp_path: Path) -> None:
        self.tmp = tmp_path
        rows, _record, record_bytes = _reserved()
        self.rows = rows
        self.reservation = tmp_path / "dev_reservation_frozen.json"
        self.reservation.write_bytes(record_bytes)
        self.manifest_dir = tmp_path / "manifest"
        write_catalog(self.manifest_dir, rows)
        self.bundles = tmp_path / "bundles"
        self.bundles.mkdir()
        self.names = ["cnn_clean_seed1", "cnn_augmented_seed1"]
        for name in self.names:
            _cnn_bundle(
                self.bundles,
                name,
                run_label=name,
                threshold={"value": SELECT_THRESHOLD, "decision_rule": DECISION_RULE},
                dev_select_metrics=select_metrics(),
            )
        self.write_pins()

    def write_pins(self, **override: dict[str, Any]) -> None:
        pins = {
            name: {
                "bundle_hash": hash_directory(self.bundles / name),
                "stage": "phase1",
                "family": "augmented" if "augmented" in name else "clean",
                "seed": 20261004,
            }
            for name in self.names
        }
        pins.update(override)
        self.pins = self.tmp / "pins.yaml"
        self.pins.write_text(
            yaml.safe_dump({"version": sp.PINS_VERSION, "pins": pins}), encoding="utf-8"
        )

    def inputs(self, **changes: Any) -> sp.ProbeInputs:
        values = dict(
            probes_path=PROBES,
            bundle_dirs=tuple(self.bundles / name for name in self.names),
            pins_path=self.pins,
            manifest_dir=self.manifest_dir,
            reservation_path=self.reservation,
            out_dir=self.tmp / "out" / "store",
            report_path=self.tmp / "out" / "silence_probes.json",
            all_spoof=True,  # the fixture has too few clips for the declared 500 per attack
            evaluation_protocol_path=PROTOCOL,
            robustness_spec_path=ROBUSTNESS,
            study_config_path=STUDY,
        )
        return sp.ProbeInputs(**{**values, **changes})

    def pin_as_study(self, name: str, **fields: Any) -> None:
        """Pin ``name`` as an E1 or E2 bundle whose arm follows its stage."""

        pins = yaml.safe_load(self.pins.read_text(encoding="utf-8"))["pins"]
        entry = {**pins[name], "family": "augmented" if "augmented" in name else "clean"}
        entry["arm"] = sp.PIN_ARM_OF_STAGE[fields["stage"]]
        self.write_pins(**{name: {**entry, **fields}})

    def preflight(self, **changes: Any) -> sp.Preflight:
        state = changes.pop("state", CLEAN)
        return sp.preflight(
            self.inputs(**changes),
            code_state=lambda: state,
            path_exists=lambda _: True,
            is_tracked=lambda *_: True,
        )

    def edit_record(self, name: str, **fields: Any) -> None:
        path = self.bundles / name / "cnn_run_record.json"
        record = json.loads(path.read_text())
        for key, value in fields.items():
            if value is None:
                record.pop(key, None)
            else:
                record[key] = value
        path.write_text(json.dumps(record))
        self.write_pins()


@pytest.fixture
def env(tmp_path) -> Env:
    return Env(tmp_path)


@pytest.fixture
def no_torch(monkeypatch):
    """Fail if anything tries to deserialise a model: torch must not be imported."""

    class Forbidden:
        def __getattr__(self, name):
            raise AssertionError(f"torch.{name} used before the bundle checks finished")

    monkeypatch.setitem(sys.modules, "torch", Forbidden())


def test_a_good_setup_passes_every_check(env, no_torch):
    checked = env.preflight()
    assert [b.pin.name for b in checked.bundles] == env.names
    assert checked.select and all(r["development_role"] == ROLE_SELECT for r in checked.select)
    assert set(checked.pool_rows) == {"bonafide", "spoof"}
    assert set(checked.hashes) >= {"probes", "bundle_pins", "reservation", "catalog", "manifest"}


STUDY_RECORD = {"arm": "control", "family": "clean", "checkpoint_role": "natural_best"}


def study_bundle(env: Env, **record: Any) -> Path:
    """``env``'s first bundle with a study record, pinned as the E1 clean natural-best."""

    name = env.names[0]
    env.edit_record(name, **{**STUDY_RECORD, **record})
    env.pin_as_study(name, stage="e1", checkpoint="natural_best")
    return env.bundles / name


def test_a_study_bundle_that_agrees_with_its_pin_passes(env, no_torch):
    study_bundle(env)
    bundle = env.preflight().bundles[0]
    assert (bundle.pin.stage, bundle.pin.arm, bundle.pin.checkpoint) == (
        "e1",
        "control",
        "natural_best",
    )


@pytest.mark.parametrize(
    "key, value",
    [
        ("arm", "treated"),
        ("family", "augmented"),
        ("checkpoint_role", "shuffle_best"),  # the two bundles of a run, swapped
        ("run_label", "another_run"),
        ("arm", None),
    ],
)
def test_a_study_record_that_differs_from_its_pin_is_refused(env, no_torch, key, value):
    study_bundle(env, **{key: value})
    error = refused("bundle_invalid", env.preflight)
    assert error.details["detail"] == f"{key} differs from its pin"


def test_an_unpinned_bundle_is_refused_before_anything_is_loaded(env, no_torch):
    extra = _cnn_bundle(env.bundles, "cnn_clean_seed2", run_label="seed2")
    refused("bundle_not_pinned", env.preflight, bundle_dirs=(extra,))


def test_a_wrong_hash_is_refused_before_the_run_record_is_read(env, no_torch):
    (env.bundles / env.names[0] / "cnn_run_record.json").write_text("not json")
    error = refused("bundle_hash_mismatch", env.preflight)
    assert error.details["bundle"] == env.names[0]


def test_an_lr_bundle_is_refused(env, no_torch):
    _lr_bundle(env.bundles)
    env.names = ["lr_baseline"]
    env.write_pins()
    refused("unsupported_model_family", env.preflight)


def test_a_mel_mismatch_is_refused(env):
    study = yaml.safe_load(STUDY.read_text())
    env.edit_record(env.names[0], mel_config={**study["mel"], "n_mels": 80})
    refused("mel_mismatch", env.preflight)


def test_a_bundle_of_another_reservation_is_refused(env):
    env.edit_record(env.names[0], reservation_record_sha256="0" * 64)
    refused("bundle_provenance_mismatch", env.preflight)


def test_missing_select_metrics_are_refused(env):
    # Without provenance and pinned, check_bundle_provenance returns before its counts.
    env.edit_record(
        env.names[0], reservation_record_sha256=None, manifest_hash=None, dev_select_metrics=None
    )
    refused("no_select_metrics", env.preflight)


def test_wrong_select_counts_are_refused_even_for_a_pinned_bundle(env):
    counts = select_metrics()
    env.edit_record(
        env.names[0],
        reservation_record_sha256=None,
        manifest_hash=None,
        dev_select_metrics={**counts, "n_spoof": counts["n_spoof"] + 1},
    )
    error = refused("select_counts_mismatch", env.preflight)
    assert error.details["recorded"][1] == counts["n_spoof"] + 1


def test_a_missing_catalog_is_refused(env):
    refused("catalog_not_found", env.preflight, manifest_dir=env.tmp / "nowhere")


def test_a_catalog_that_differs_from_the_reservation_is_refused(env):
    moved = [dict(row) for row in env.rows]
    first = next(row for row in moved if row["development_role"] == ROLE_SELECT)
    for row in moved:
        if row["speaker_id"] == first["speaker_id"]:
            row["development_role"] = "threshold"
    write_catalog(env.manifest_dir, moved)
    refused("reservation_mismatch", env.preflight)


def test_an_unreadable_reservation_is_refused(env):
    env.reservation.write_text("{}")
    refused("reservation_mismatch", env.preflight)


def test_changed_tracked_files_are_refused(env):
    refused("tracked_files_changed", env.preflight, state=CodeState("c" * 40, ("src/x.py",), None))
    refused("tracked_files_changed", env.preflight, state=CodeState("unknown", None, None))


def test_missing_audio_is_refused(env):
    with pytest.raises(sp.ProbeRefused) as caught:
        sp.preflight(
            env.inputs(),
            code_state=lambda: CLEAN,
            path_exists=lambda _: False,
            is_tracked=lambda *_: True,
        )
    assert caught.value.reason == "rows_invalid"
    assert "not found" in caught.value.details["detail"]


def test_settings_and_paths_are_checked_before_the_bundles(env, tmp_path):
    bad = write(tmp_path, "p.yaml", settings_text(**{"add-1s]": "add-1s, codec]"}))
    (env.bundles / env.names[0] / "cnn_run_record.json").write_text("not json")
    refused("unknown_condition", env.preflight, probes_path=bad)
    refused(
        "output_paths_overlap",
        env.preflight,
        out_dir=env.tmp / "o",
        report_path=env.tmp / "o" / "r.json",
    )


def test_select_rows_refuses_every_other_role():
    good = {"clip_id": "a", "official_split": "development", "development_role": "select"}
    sp.require_select_rows([good])
    for bad in (
        {**good, "development_role": "threshold"},
        {**good, "official_split": "evaluation", "development_role": None},
        {**good, "official_split": "train", "development_role": None},
    ):
        refused("row_not_select", sp.require_select_rows, [good, bad])


def test_pool_rows_must_be_train_and_of_their_label():
    good = {"clip_id": "t", "official_split": "train", "label": "bonafide"}
    sp.require_pool_rows([good], "bonafide")
    refused("pool_rows_invalid", sp.require_pool_rows, [good], "spoof")
    refused(
        "pool_rows_invalid",
        sp.require_pool_rows,
        [{**good, "official_split": "development"}],
        "bonafide",
    )


# -- the gate (test 7) -------------------------------------------------------------


TOLERANCES = ParityTolerances(roc_auc_abs=1e-5, eer_abs=1e-4, max_abs_confusion_delta_total=2)


class FakeBundle:
    def __init__(self, record: dict[str, Any], threshold: float = 0.0) -> None:
        self.descriptor = type("D", (), {"threshold": threshold, "run_record": record})()


def gate_case(n: int = 40) -> tuple[list[dict[str, Any]], np.ndarray, dict[str, Any]]:

    rng = np.random.default_rng(0)
    rows = [{"clip_id": f"c{i:03d}", "label": "spoof" if i % 2 else "bonafide"} for i in range(n)]
    scores = np.array([rng.normal(1.0 if i % 2 else -1.0) for i in range(n)])
    recorded = evaluate_clip_scores(
        [r["clip_id"] for r in rows],
        [r["label"] for r in rows],
        scores,
        threshold=0.0,
        score_direction="higher_more_spoof",
    ).as_dict()
    return rows, scores, recorded


def test_the_gate_passes_on_the_recorded_select_metrics():
    rows, scores, recorded = gate_case()
    entry = sp.gate_entry(scores, rows, FakeBundle({"dev_select_metrics": recorded}), TOLERANCES)
    assert entry["checked"] and entry["within_tolerance"]


def test_the_gate_fails_on_a_moved_score_missing_metrics_or_other_counts():
    rows, scores, recorded = gate_case()
    moved = scores.copy()
    moved[1] = -5.0  # one spoof clip now far below every bona fide clip
    entry = sp.gate_entry(moved, rows, FakeBundle({"dev_select_metrics": recorded}), TOLERANCES)
    assert entry["checked"] and not entry["within_tolerance"]

    full_only = {"dev_full_metrics": recorded}  # the wrong block is never read
    entry = sp.gate_entry(scores, rows, FakeBundle(full_only), TOLERANCES)
    assert entry == {"checked": False, "within_tolerance": False}

    fewer = {**recorded, "n_clips": recorded["n_clips"] + 1}
    entry = sp.gate_entry(scores, rows, FakeBundle({"dev_select_metrics": fewer}), TOLERANCES)
    assert not entry["within_tolerance"]


def test_dev_parity_keeps_its_signature():
    import inspect

    assert list(inspect.signature(dev_parity).parameters) == [
        "store_path",
        "bundle_root",
        "candidate_ids",
        "tolerances",
    ]


# -- review fixes --------------------------------------------------------------------


def attempt(env: Env, *, earlier: list) -> None:
    """One recorded attempt in the run's output folder, so that a reason is needed."""

    record = {"run_id": "a" * 32, "reason": None, "earlier": earlier}
    ss.write_attempt(env.tmp / "out" / "store", record)


@pytest.mark.parametrize("reason_text", ["data moved to /Users/x/data", "LA_D_1234567 failed"])
def test_a_private_rerun_reason_is_refused_before_scoring(env, no_torch, reason_text):
    attempt(env, earlier=[])
    refused("private_content_in_rerun_reason", env.preflight, rerun_reason=reason_text)


def test_a_private_reason_in_an_earlier_record_is_refused(env, no_torch):
    attempt(env, earlier=[{"run_id": "b" * 32, "reason": "see /Users/x/log"}])
    refused("private_content_in_rerun_reason", env.preflight, rerun_reason="clean reason")


@pytest.mark.parametrize("max_clips", [0, 1, 2])
def test_a_smoke_limit_too_small_for_donors_is_refused(env, no_torch, max_clips):
    refused("invalid_max_clips", env.preflight, max_clips=max_clips)


def test_untracked_settings_are_refused(env, no_torch):
    # The real git check: the Env's pins file is outside the repository.
    state = CodeState("c" * 40, (), str(ROOT))
    refused(
        "settings_not_tracked",
        sp.preflight,
        env.inputs(),
        code_state=lambda: state,
        path_exists=lambda _: True,
    )


def test_the_committed_settings_are_tracked():
    assert sp._is_tracked(PROBES, ROOT) and sp._is_tracked(PINS, ROOT)
    assert not sp._is_tracked(PROBES, None)


def test_a_missing_phase1_bundle_is_refused(env, no_torch):
    error = refused("missing_bundles", env.preflight, bundle_dirs=(env.bundles / env.names[0],))
    assert error.details["missing"] == [env.names[1]]


# -- the recorded metrics are checked before any audio (#84) ---------------------------

COUNT_FIELDS = (
    "n_clips",
    "n_bonafide",
    "n_spoof",
    "confusion.tn",
    "confusion.fp",
    "confusion.fn",
    "confusion.tp",
)
RATE_FIELDS = ("eer", "roc_auc")
MISSING = object()


def changed_metrics(field: str, value: Any) -> dict[str, Any]:
    metrics = select_metrics()
    *parents, key = field.split(".")
    target = metrics
    for parent in parents:
        target = target[parent]
    if value is MISSING:
        del target[key]
    else:
        target[key] = value
    return metrics


def refused_metrics(env: Env, metrics: dict[str, Any], field: str) -> None:
    env.edit_record(env.names[0], dev_select_metrics=metrics)
    error = refused("recorded_metrics_invalid", env.preflight)
    assert set(error.details) == {"bundle", "field", "problem"}
    assert (error.details["bundle"], error.details["field"]) == (env.names[0], field)


@pytest.mark.parametrize("field", [*COUNT_FIELDS, *RATE_FIELDS, "confusion"])
def test_a_missing_metric_field_is_refused(env, no_torch, field):
    refused_metrics(env, changed_metrics(field, MISSING), field)


@pytest.mark.parametrize("value", [None, True, "2", [1]])
@pytest.mark.parametrize("field", [*COUNT_FIELDS, *RATE_FIELDS])
def test_a_metric_of_the_wrong_type_is_refused(env, no_torch, field, value):
    refused_metrics(env, changed_metrics(field, value), field)


@pytest.mark.parametrize("value", [-1, 2.0])
@pytest.mark.parametrize("field", COUNT_FIELDS)
def test_a_count_that_is_not_a_non_negative_integer_is_refused(env, no_torch, field, value):
    refused_metrics(env, changed_metrics(field, value), field)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf"), -0.01, 1.01, 10**400])
@pytest.mark.parametrize("field", RATE_FIELDS)
def test_a_rate_that_is_not_finite_and_between_0_and_1_is_refused(env, no_torch, field, value):
    refused_metrics(env, changed_metrics(field, value), field)


@pytest.mark.parametrize("value", [None, [1, 2], "tn"])
def test_a_confusion_that_is_not_a_mapping_is_refused(env, no_torch, value):
    refused_metrics(env, changed_metrics("confusion", value), "confusion")


@pytest.mark.parametrize(
    "field, named",
    [
        ("n_clips", "n_clips"),
        ("confusion.tn", "confusion.tn+confusion.fp"),
        ("confusion.tp", "confusion.fn+confusion.tp"),
    ],
)
def test_counts_that_do_not_add_up_are_refused(env, no_torch, field, named):
    metrics = select_metrics()
    value = metrics
    for key in field.split("."):
        value = value[key]
    refused_metrics(env, changed_metrics(field, value + 1), named)


@pytest.mark.parametrize(
    "value, problem",
    [
        (MISSING, "missing"),
        (None, "not a number"),
        (True, "not a number"),
        ("0.5", "not a number"),
        (float("nan"), "not a finite number"),
        (float("inf"), "not a finite number"),
        (float("-inf"), "not a finite number"),
    ],
)
def test_a_recorded_threshold_that_is_missing_or_not_finite_is_refused(
    env, no_torch, value, problem
):
    env.edit_record(env.names[0], dev_select_metrics=changed_metrics("threshold", value))
    error = refused("recorded_metrics_invalid", env.preflight)
    assert error.details == {"bundle": env.names[0], "field": "threshold", "problem": problem}


@pytest.mark.parametrize("value", [np.nextafter(SELECT_THRESHOLD, 1.0).item(), -1.5, 10**400])
def test_metrics_taken_at_another_threshold_are_refused_before_any_decode(env, no_torch, value):
    env.edit_record(env.names[1], dev_select_metrics=changed_metrics("threshold", value))
    calls: list[Any] = []
    error = refused(
        "recorded_metrics_invalid",
        sp.run_probe_dev,
        env.inputs(),
        preflight_fn=lambda _inputs: env.preflight(),
        load_scorer=calls.append,
        decode=calls.append,
    )
    assert error.details == {
        "bundle": env.names[1],
        "field": "threshold",
        "problem": "differs from the bundle's threshold",
    }
    assert calls == []


def test_every_bundle_is_checked_not_only_the_first(env, no_torch):
    env.edit_record(env.names[1], dev_select_metrics=changed_metrics("eer", MISSING))
    error = refused("recorded_metrics_invalid", env.preflight)
    assert error.details["bundle"] == env.names[1]


def test_a_rate_at_either_bound_is_accepted(env, no_torch):
    env.edit_record(env.names[0], dev_select_metrics={**select_metrics(), "eer": 0, "roc_auc": 1})
    assert len(env.preflight().bundles) == len(env.names)


def test_a_bundle_with_provenance_and_no_select_metrics_is_named_as_such(env, no_torch):
    env.edit_record(env.names[0], dev_select_metrics=None)
    refused("no_select_metrics", env.preflight)


def test_invalid_metrics_stop_the_run_before_any_scorer_or_decode(env, no_torch):
    env.edit_record(env.names[0], dev_select_metrics=changed_metrics("eer", MISSING))
    calls: list[Any] = []
    refused(
        "recorded_metrics_invalid",
        sp.run_probe_dev,
        env.inputs(),
        preflight_fn=lambda _inputs: env.preflight(),
        load_scorer=calls.append,
        decode=calls.append,
    )
    assert calls == []


# -- what would otherwise fail after scoring is refused before it --------------------


def test_a_subset_that_cannot_be_drawn_is_refused_in_preflight(env, no_torch):
    error = refused("subset_invalid", env.preflight, all_spoof=False)
    assert error.details["declared"] == 500


def test_a_report_folder_that_cannot_be_made_is_refused_in_preflight(env, no_torch):
    (env.tmp / "out").mkdir()
    (env.tmp / "out" / "file").write_text("not a folder")
    report = env.tmp / "out" / "file" / "report.json"
    refused("output_not_writable", env.preflight, report_path=report)
    assert sorted(p.name for p in (env.tmp / "out").iterdir()) == ["file"]


def test_preflight_keeps_the_code_state_for_the_end_of_the_run(env, no_torch):
    assert env.preflight().code_state() is CLEAN


def test_an_attack_name_the_scan_would_refuse_stops_preflight(env, no_torch, monkeypatch):
    monkeypatch.setattr(sp, "clip_group", lambda row: "LA_0079")
    monkeypatch.setattr(sp, "plan_subset", lambda *_: ([], [], False))
    refused("private_content_in_report", env.preflight)


def test_report_text_that_the_scan_would_refuse_stops_preflight(env, no_torch, monkeypatch):
    monkeypatch.setattr(sp, "NOTES", (*sp.NOTES, "see LA_0079"))
    refused("private_content_in_report", env.preflight)


def test_a_host_named_like_a_setting_or_family_stops_preflight(env, no_torch, monkeypatch):
    settings = sorted(env.preflight().hashes)
    assert settings
    for host in (*settings, "augmented", "manifest.example.org"):
        monkeypatch.setattr(socket, "gethostname", lambda host=host: host)
        error = refused("private_content_in_report", env.preflight)
        assert error.details["kinds"] == ["hostname"], host


@pytest.mark.parametrize("command", [sp.check_probe_dev, sp.run_probe_dev])
def test_a_host_the_report_would_match_stops_before_any_load_or_decode(
    env, no_torch, monkeypatch, command
):
    monkeypatch.setattr(socket, "gethostname", lambda: "reservation")
    calls: list[Any] = []
    stubs = {"load_scorer": calls.append}
    stubs["verify" if command is sp.check_probe_dev else "decode"] = calls.append
    refused(
        "private_content_in_report",
        command,
        env.inputs(),
        preflight_fn=lambda _inputs: env.preflight(),
        **stubs,
    )
    assert calls == []
    assert not (env.tmp / "out").exists()


def test_a_catalog_that_cannot_be_read_is_refused(env, no_torch):
    (env.manifest_dir / "manifest.sqlite").write_bytes(b"not a database" * 100)
    refused("catalog_unreadable", env.preflight)
