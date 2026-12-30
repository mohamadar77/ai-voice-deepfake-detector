"""CLI-level tests for eval-freeze, eval-score and eval-report guards (#35).

Torch-free: bundles hold only run records and placeholder model files, and every
path exercised here refuses or reports before any model or audio is touched.
"""

from __future__ import annotations

import functools
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from conftest import full_manifest_rows
from test_eval_scoring import _bundle, _cnn_record, _lr_record

from voice_detector import manifest as manifest_module
from voice_detector import reservation as r
from voice_detector.cli import main
from voice_detector.eval_ledger import open_ledger
from voice_detector.evaluation import (
    freeze_identity_hash,
    load_freeze_record,
    mark_scored,
    validate_freeze_record,
)
from voice_detector.manifest import (
    build_catalog_meta,
    compute_manifest_hash,
    manifest_summary,
    write_manifest_sqlite,
)
from voice_detector.prediction_store import (
    PredictionRow,
    compute_predictions_hash,
    create_prediction_store,
    set_metadata_once,
    write_predictions,
)
from voice_detector.preprocessing import PREPROCESSING_VERSION

EVALUATION_CONFIG = Path("configs/evaluation_protocol.yaml").resolve()
PROJECT_CONFIG = Path("configs/default.yaml").resolve()


@pytest.fixture(autouse=True)
def artifacts_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the project config's artifacts root at the test directory."""

    root = tmp_path / "artifacts"
    root.mkdir()
    monkeypatch.setenv("VOICE_DETECTOR_ARTIFACTS_DIR", str(root))
    return root


_COMMIT = "c" * 40
_VERSIONS = "{}"


@pytest.fixture(autouse=True)
def clean_code(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A fixed, unchanged code state, whatever the checkout running the tests holds."""

    state = manifest_module.CodeState(_COMMIT, (), str(tmp_path))
    monkeypatch.setattr(manifest_module, "code_state", lambda directory=None: state)


@functools.lru_cache(maxsize=1)
def _reserved() -> tuple[list[dict[str, Any]], dict[str, Any], bytes]:
    """The synthetic manifest with its reservation roles, and the frozen record."""

    spec = r.load_reservation_spec(Path(__file__).parents[1] / "configs/dev_reservation.yaml")
    plan = r.plan_reservation(full_manifest_rows(), spec)
    record = r.build_reservation_record(plan)
    return [dict(row) for row in plan.rows], record, json.dumps(record).encode()


def _metrics(role: str) -> dict[str, int]:
    speakers = [
        s for s in _reserved()[1]["coverage"]["per_speaker"] if s["development_role"] == role
    ]
    return {
        "n_bonafide": sum(s["n_bonafide"] for s in speakers),
        "n_spoof": sum(s["n_spoof"] for s in speakers),
    }


def _lr_provenance() -> dict[str, Any]:
    return {
        "train_split": "train",
        "dev_split": "development",
        "train_manifest_hash": _reserved()[1]["manifest_hash_after"],
        "train_preprocessing_version": PREPROCESSING_VERSION,
        "dev_select_metrics": _metrics(r.ROLE_SELECT),
        "dev_threshold_metrics": _metrics(r.ROLE_THRESHOLD),
    }


def _cnn_provenance() -> dict[str, Any]:
    _rows, record, data = _reserved()
    return {
        "reservation_record_sha256": hashlib.sha256(data).hexdigest(),
        "manifest_hash": record["manifest_hash_after"],
        "dev_select_metrics": _metrics(r.ROLE_SELECT),
        "dev_threshold_metrics": _metrics(r.ROLE_THRESHOLD),
    }


def _catalog(tmp_path: Path) -> Path:
    rows, _record, record_bytes = _reserved()
    (tmp_path / "dev_reservation_frozen.json").write_bytes(record_bytes)
    manifest_dir = tmp_path / "manifest"
    summary = manifest_summary(rows, manifest_hash=compute_manifest_hash(rows), missing=[])
    meta = build_catalog_meta(summary, json.dumps(summary, sort_keys=True), with_checksum=True)
    write_manifest_sqlite(rows, manifest_dir / "manifest.sqlite", meta=meta)
    return manifest_dir


def _lr_bundle(root: Path, name: str = "lr_baseline") -> Path:
    bundle = _bundle(root, name, "lr_run_record.json", _lr_record(**_lr_provenance()))
    (bundle / "lr_pipeline.joblib").write_bytes(b"placeholder")
    return bundle


def _cnn_bundle(root: Path, name: str = "cnn_clean_seed1", **over: Any) -> Path:
    study = yaml.safe_load(Path("configs/cnn_study.yaml").read_text(encoding="utf-8"))
    record = _cnn_record(mel_config=study["mel"], **{**_cnn_provenance(), **over})
    bundle = _bundle(root, name, "cnn_run_record.json", record)
    (bundle / "cnn_checkpoint.pt").write_bytes(b"placeholder")
    (bundle / "cnn_norm_stats.pt").write_bytes(b"placeholder")
    return bundle


def _freeze_args(manifest_dir: Path, out: Path, *bundles: Path, dry_run: bool = True) -> list[str]:
    args = [
        "eval-freeze",
        "--manifest-dir", str(manifest_dir),
        "--config", str(PROJECT_CONFIG),
        "--evaluation-config", str(EVALUATION_CONFIG),
        "--out", str(out),
        "--reservation-record", str(manifest_dir.parent / "dev_reservation_frozen.json"),
    ]
    for bundle in bundles:
        args += ["--bundle", str(bundle)]
    return args + (["--dry-run"] if dry_run else [])


def _freeze(tmp_path: Path, artifacts_root: Path) -> Path:
    out = tmp_path / "freeze.json"
    code = main(
        _freeze_args(
            _catalog(tmp_path), out, _lr_bundle(artifacts_root), _cnn_bundle(artifacts_root),
            dry_run=False,
        )
    )
    assert code == 0
    return out


class TestFreeze:
    def test_dry_run_declares_family_and_rule_from_bundle_content(
        self, tmp_path: Path, artifacts_root: Path, capsys
    ):
        code = main(
            _freeze_args(
                _catalog(tmp_path), tmp_path / "f.json",
                _lr_bundle(artifacts_root), _cnn_bundle(artifacts_root),
            )
        )
        assert code == 0
        draft = json.loads(capsys.readouterr().out)
        declared = {c["candidate_id"]: c for c in draft["candidates"]}
        assert declared["lr_baseline"]["model_family"] == "logistic_regression"
        assert declared["lr_baseline"]["aggregation_rule"] == "mean_window_decision_function"
        assert declared["cnn_clean_seed1"]["model_family"] == "cnn"
        assert declared["cnn_clean_seed1"]["aggregation_rule"] == "mean_window_logit"
        assert declared["cnn_clean_seed1"]["seed"] == 20261004

    def test_silence_trim_is_a_frozen_condition(
        self, tmp_path: Path, artifacts_root: Path, capsys
    ):
        main(_freeze_args(_catalog(tmp_path), tmp_path / "f.json", _lr_bundle(artifacts_root)))
        draft = json.loads(capsys.readouterr().out)
        assert draft["conditions"] == [
            "clean", "codec_opus_24k", "noise_20db", "noise_10db", "silence_trim",
        ]

    @pytest.mark.parametrize(
        "make",
        [
            lambda root: _bundle(
                root, "cnn_x", "cnn_run_record.json", _cnn_record(schema_version="mystery-v9")
            ),
            lambda root: _bundle(
                root, "lr_x", "lr_run_record.json",
                {k: v for k, v in _lr_record().items() if k != "seed"},
            ),
        ],
    )
    def test_invalid_bundle_is_refused(self, tmp_path: Path, artifacts_root: Path, capsys, make):
        code = main(_freeze_args(_catalog(tmp_path), tmp_path / "f.json", make(artifacts_root)))
        assert code == 1
        assert json.loads(capsys.readouterr().out)["reason"] == "bundle_invalid"

    def test_bundle_without_model_files_is_refused(
        self, tmp_path: Path, artifacts_root: Path, capsys
    ):
        bare = _bundle(artifacts_root, "lr_bare", "lr_run_record.json", _lr_record())
        code = main(_freeze_args(_catalog(tmp_path), tmp_path / "f.json", bare))
        assert code == 1
        assert "lr_pipeline.joblib" in json.loads(capsys.readouterr().out)["detail"]

    def test_bundle_outside_artifacts_root_is_refused(
        self, tmp_path: Path, artifacts_root: Path, capsys
    ):
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        code = main(
            _freeze_args(_catalog(tmp_path), tmp_path / "f.json", _lr_bundle(elsewhere))
        )
        assert code == 1
        assert json.loads(capsys.readouterr().out)["reason"] == "bundle_outside_artifacts_root"

    def test_cnn_bundle_with_other_mel_than_study_is_refused(
        self, tmp_path: Path, artifacts_root: Path, capsys
    ):
        bad = _bundle(artifacts_root, "cnn_x", "cnn_run_record.json",
                      _cnn_record(mel_config={"n_mels": 80}))
        code = main(_freeze_args(_catalog(tmp_path), tmp_path / "f.json", bad))
        assert code == 1
        assert "cnn_study.yaml" in json.loads(capsys.readouterr().out)["detail"]


class TestScoreGuards:
    def _score(self, tmp_path: Path, record: Path, *extra: str) -> list[str]:
        return [
            "eval-score",
            "--manifest-dir", str(tmp_path / "manifest"),
            "--config", str(PROJECT_CONFIG),
            "--freeze-record", str(record),
            "--store", str(tmp_path / "p.db"),
            *extra,
        ]

    def test_without_catalog_is_refused(self, tmp_path: Path, capsys):
        code = main(
            [
                "eval-score",
                "--manifest-dir", str(tmp_path / "nowhere"),
                "--config", str(PROJECT_CONFIG),
                "--freeze-record", str(tmp_path / "f.json"),
                "--store", str(tmp_path / "p.db"),
            ]
        )
        assert code == 1
        assert json.loads(capsys.readouterr().out)["reason"] == "catalog_not_found"

    def test_unknown_partition_is_rejected_by_argparse(self):
        with pytest.raises(SystemExit):
            main(["eval-score", "--partition", "test"])

    def test_evaluation_partition_needs_a_dev_store(
        self, tmp_path: Path, artifacts_root: Path, capsys
    ):
        record = _freeze(tmp_path, artifacts_root)
        capsys.readouterr()
        code = main(self._score(tmp_path, record, "--partition", "evaluation"))
        assert code == 1
        assert json.loads(capsys.readouterr().out)["reason"] == "dev_store_required"
        assert not (tmp_path / "p.db").exists()

    def test_evaluation_partition_needs_a_passed_parity(
        self, tmp_path: Path, artifacts_root: Path, capsys
    ):
        record_path = _freeze(tmp_path, artifacts_root)
        capsys.readouterr()
        record = load_freeze_record(record_path)
        dev = _full_store(tmp_path, record, "development", parity=False)
        code = main(
            self._score(tmp_path, record_path, "--partition", "evaluation", "--dev-store", str(dev))
        )
        assert code == 1
        assert json.loads(capsys.readouterr().out)["reason"] == "parity_not_passed"

    def test_zero_torch_threads_is_refused(self, tmp_path: Path, artifacts_root: Path, capsys):
        record = _freeze(tmp_path, artifacts_root)
        capsys.readouterr()
        code = main(self._score(tmp_path, record, "--torch-threads", "0"))
        assert code == 1
        assert json.loads(capsys.readouterr().out)["reason"] == "invalid_torch_threads"


def _provenance(**over: str | None) -> dict[str, str | None]:
    return {
        "provenance_git_commit": _COMMIT,
        "provenance_dependency_versions": _VERSIONS,
        "provenance_tracked_clean": "true",
        **over,
    }


def _full_store(
    tmp_path: Path,
    record,
    partition: str,
    *,
    parity: bool = True,
    subset: str = "full",
    provenance: dict[str, str | None] | None = None,
) -> Path:
    """A complete synthetic store: every candidate x condition over four clips."""

    store = create_prediction_store(tmp_path / f"{partition}.db")
    set_metadata_once(store, "freeze_identity", freeze_identity_hash(record))
    set_metadata_once(store, "partition", partition)
    set_metadata_once(store, "subset", subset)
    for key, value in (provenance or _provenance()).items():
        if value is not None:
            set_metadata_once(store, key, value)
    if parity:
        set_metadata_once(store, "dev_parity", "passed")
    rows = [
        PredictionRow(
            clip_id=f"{partition[:3]}_{i}", candidate_id=c.candidate_id, condition=cond,
            clip_score=float(i) - 1.5 + 0.1 * k, label="bonafide" if i < 2 else "spoof",
            speaker_id=f"spk{i % 2}", attack_id=None if i < 2 else "A07",
            official_split=partition, duration_seconds=2.0, n_windows=1,
            threshold=c.threshold, decision=i >= 2,
        )
        for c in record.candidates
        for k, cond in enumerate(record.conditions)
        for i in range(4)
    ]
    write_predictions(store, rows, freeze_record_hash=freeze_identity_hash(record))
    if partition == "evaluation":
        _claim_run(record, store)
    return store


def _claim_run(record, store: Path) -> str:
    """Put a hand-built evaluation store into the ledger, as a completed run."""

    with open_ledger(create=True) as ledger:
        run_id = ledger.claim(
            frozenset({"synthetic"}),
            freeze_identity=freeze_identity_hash(record),
            manifest_hash=record.manifest_hash,
            store_path=str(store.resolve()),
            reason="test store",
            git_commit="0" * 40,
        )
        ledger.record(
            run_id, "completed", {"predictions_hash": compute_predictions_hash(store)}
        )
    set_metadata_once(store, "evaluation_run_id", run_id)
    return run_id


class TestReport:
    def _report(
        self, record: Path, store: Path, out: Path, *extra: str, bootstrap: bool = True
    ) -> list[str]:
        return [
            "eval-report",
            "--freeze-record", str(record),
            "--store", str(store),
            "--out-dir", str(out),
            *(["--bootstrap"] if bootstrap else []),
            *extra,
        ]

    @pytest.fixture
    def record_path(self, tmp_path: Path, artifacts_root: Path, capsys) -> Path:
        path = _freeze(tmp_path, artifacts_root)
        capsys.readouterr()
        raw = json.loads(path.read_text())
        raw["bootstrap"]["n_resamples"] = 20  # enough here, and much faster
        path.write_text(json.dumps(raw), encoding="utf-8")
        return path

    def test_missing_store(self, tmp_path: Path, record_path: Path, capsys):
        code = main(self._report(record_path, tmp_path / "none.db", tmp_path / "out"))
        assert code == 1
        assert json.loads(capsys.readouterr().out)["reason"] == "store_not_found"

    def test_store_without_partition_metadata_is_refused(
        self, tmp_path: Path, record_path: Path, capsys
    ):
        store = create_prediction_store(tmp_path / "legacy.db")
        code = main(self._report(record_path, store, tmp_path / "out"))
        assert code == 1
        assert json.loads(capsys.readouterr().out)["reason"] == "store_partition_unknown"

    def test_store_scored_under_another_freeze_is_refused(
        self, tmp_path: Path, record_path: Path, capsys
    ):
        store = create_prediction_store(tmp_path / "p.db")
        set_metadata_once(store, "partition", "evaluation")
        set_metadata_once(store, "freeze_identity", "someone-else")
        code = main(self._report(record_path, store, tmp_path / "out"))
        assert code == 1
        assert json.loads(capsys.readouterr().out)["reason"] == "store_freeze_mismatch"

    def test_smoke_subset_store_is_refused(self, tmp_path: Path, record_path: Path, capsys):
        record = load_freeze_record(record_path)
        store = _full_store(tmp_path, record, "development", subset="max_clips=5")
        code = main(self._report(record_path, store, tmp_path / "out"))
        assert code == 1
        assert json.loads(capsys.readouterr().out)["reason"] == "subset_store"

    def test_development_store_gives_a_rehearsal_and_leaves_the_record_alone(
        self, tmp_path: Path, record_path: Path, capsys
    ):
        record = load_freeze_record(record_path)
        store = _full_store(tmp_path, record, "development")
        before = record_path.read_text()
        code = main(self._report(record_path, store, tmp_path / "out"))
        assert code == 0
        assert json.loads(capsys.readouterr().out)["status"] == "rehearsal_report"
        assert record_path.read_text() == before
        assert load_freeze_record(record_path).state == "FROZEN"
        report = json.loads((tmp_path / "out" / "evaluation_report.json").read_text())
        assert report["provenance"]["rehearsal"] is True
        assert report["primary_partition"] == "development"

    def test_evaluation_store_needs_the_dev_store(
        self, tmp_path: Path, record_path: Path, capsys
    ):
        record = load_freeze_record(record_path)
        store = _full_store(tmp_path, record, "evaluation")
        code = main(self._report(record_path, store, tmp_path / "out"))
        assert code == 1
        assert json.loads(capsys.readouterr().out)["reason"] == "dev_store_required"
        assert load_freeze_record(record_path).state == "FROZEN"

    def test_dev_store_without_parity_cannot_support_a_locked_report(
        self, tmp_path: Path, record_path: Path, capsys
    ):
        record = load_freeze_record(record_path)
        evaluation = _full_store(tmp_path, record, "evaluation")
        dev = _full_store(tmp_path, record, "development", parity=False)
        code = main(self._report(record_path, evaluation, tmp_path / "out",
                                 "--dev-store", str(dev)))
        assert code == 1
        assert json.loads(capsys.readouterr().out)["reason"] == "parity_not_passed"
        assert load_freeze_record(record_path).state == "FROZEN"

    def test_locked_report_advances_the_record_and_uses_both_stores(
        self, tmp_path: Path, record_path: Path, capsys
    ):
        record = load_freeze_record(record_path)
        evaluation = _full_store(tmp_path, record, "evaluation")
        dev = _full_store(tmp_path, record, "development")
        code = main(self._report(record_path, evaluation, tmp_path / "out",
                                 "--dev-store", str(dev)))
        assert code == 0
        assert json.loads(capsys.readouterr().out)["status"] == "reported"
        assert load_freeze_record(record_path).state == "REPORTED"
        report = json.loads((tmp_path / "out" / "evaluation_report.json").read_text())
        assert report["primary_partition"] == "evaluation"
        assert report["provenance"]["rehearsal"] is False
        assert report["provenance"]["dev_predictions_hash"]
        first = report["results"][0]
        assert first["overall_metrics"]["n_clips"] == 4  # evaluation clips only, not 8

    def test_scored_record_rejects_a_different_store(
        self, tmp_path: Path, record_path: Path, capsys
    ):
        from voice_detector.evaluation import save_freeze_record

        record = load_freeze_record(record_path)
        save_freeze_record(mark_scored(record, "f" * 64), record_path)
        evaluation = _full_store(tmp_path, record, "evaluation")
        dev = _full_store(tmp_path, record, "development")
        code = main(self._report(record_path, evaluation, tmp_path / "out",
                                 "--dev-store", str(dev)))
        assert code == 1
        assert json.loads(capsys.readouterr().out)["reason"] == "store_hash_mismatch"


def test_report_with_invalid_worker_count_is_refused(tmp_path: Path, capsys):
    code = main(
        [
            "eval-report",
            "--freeze-record", str(tmp_path / "f.json"),
            "--store", str(tmp_path / "p.db"),
            "--workers", "0",
        ]
    )
    assert code == 1
    assert json.loads(capsys.readouterr().out)["reason"] == "invalid_workers"


class TestTagSliceRecordIsNotTouched:
    """A command that cannot read clip tags must fail before it changes anything."""

    @pytest.fixture
    def v2_record(self, tmp_path: Path, artifacts_root: Path, capsys) -> Path:
        path = _freeze(tmp_path, artifacts_root)
        capsys.readouterr()
        raw = json.loads(path.read_text())
        raw.update(
            schema_version="evaluation-v2",
            clip_tags_sha256="a" * 64,
            primary_slice="vcc",
            slices=[{
                "slice_id": "vcc", "description": "vcc", "partition": "evaluation",
                "bonafide_pool": "same_partition",
                "clip_filter": {"where": {"source": ["vcc2018"]}},
            }],
        )
        path.write_text(json.dumps(raw), encoding="utf-8")
        return path

    def test_eval_report_leaves_it_frozen(self, tmp_path: Path, v2_record: Path):
        record = validate_freeze_record(
            json.loads(v2_record.read_text()), allow_tag_slices=True
        )
        evaluation = _full_store(tmp_path, record, "evaluation")
        dev = _full_store(tmp_path, record, "development")
        before = v2_record.read_text()

        code = main([
            "eval-report", "--freeze-record", str(v2_record),
            "--store", str(evaluation), "--dev-store", str(dev),
            "--out-dir", str(tmp_path / "out"), "--bootstrap",
        ])

        assert code == 1

        assert v2_record.read_text() == before
        assert not (tmp_path / "out").exists()

    def test_eval_score_writes_no_store(self, tmp_path: Path, v2_record: Path):
        code = main([
            "eval-score", "--freeze-record", str(v2_record),
            "--manifest-dir", str(tmp_path / "manifest"),
            "--config", str(PROJECT_CONFIG),
            "--store", str(tmp_path / "p.db"), "--partition", "development",
        ])
        assert code == 1
        assert not (tmp_path / "p.db").exists()


def _reason(capsys) -> str:
    return json.loads(capsys.readouterr().out)["reason"]


class TestFreezeGaps:
    """Each refusal closes a way changed data, code or settings reached a result."""

    def _frozen(self, tmp_path: Path, artifacts_root: Path, capsys) -> Path:
        path = _freeze(tmp_path, artifacts_root)
        capsys.readouterr()
        return path

    def _score(self, tmp_path: Path, record: Path, *extra: str, config: Path = PROJECT_CONFIG):
        return main([
            "eval-score", "--manifest-dir", str(tmp_path / "manifest"),
            "--config", str(config), "--freeze-record", str(record),
            "--store", str(tmp_path / "p.db"), *extra,
        ])

    def test_the_record_pins_what_was_checked(self, tmp_path: Path, artifacts_root: Path, capsys):
        record = load_freeze_record(self._frozen(tmp_path, artifacts_root, capsys))
        rows, _record, data = _reserved()
        assert record.analysis_fields_sha256 == manifest_module.compute_analysis_fields_hash(rows)
        assert record.reservation_record_sha256 == hashlib.sha256(data).hexdigest()
        assert record.preprocessing_fingerprint.startswith(PREPROCESSING_VERSION + ";")

    def test_changed_attack_or_speaker_is_refused_at_scoring(
        self, tmp_path: Path, artifacts_root: Path, capsys
    ):
        record = self._frozen(tmp_path, artifacts_root, capsys)
        for field, value in (("attack_id", "A08"), ("speaker_id", "LA_9999")):
            rows = [dict(row) for row in _reserved()[0]]
            rows[-1][field] = value
            summary = manifest_summary(rows, manifest_hash=compute_manifest_hash(rows), missing=[])
            meta = build_catalog_meta(summary, json.dumps(summary), with_checksum=True)
            write_manifest_sqlite(rows, tmp_path / "manifest" / "manifest.sqlite", meta=meta)
            assert self._score(tmp_path, record) == 1
            assert _reason(capsys) == "analysis_fields_mismatch"
        assert not (tmp_path / "p.db").exists()

    def test_other_preprocessing_settings_are_refused(
        self, tmp_path: Path, artifacts_root: Path, capsys
    ):
        record = self._frozen(tmp_path, artifacts_root, capsys)
        other = tmp_path / "other.yaml"
        raw = yaml.safe_load(PROJECT_CONFIG.read_text())
        raw["preprocessing"]["mfcc"]["n_fft"] = 1024
        other.write_text(yaml.safe_dump(raw), encoding="utf-8")
        # The frozen settings files are read from beside --config.
        for name in json.loads(record.read_text())["config_hashes"]:
            (tmp_path / name).write_text(Path("configs", name).read_text(), encoding="utf-8")
        assert self._score(tmp_path, record, config=other) == 1
        assert _reason(capsys) == "preprocessing_settings_mismatch"

    def test_evaluation_scoring_needs_a_record_with_the_pins(
        self, tmp_path: Path, artifacts_root: Path, capsys
    ):
        record = self._frozen(tmp_path, artifacts_root, capsys)
        raw = json.loads(record.read_text())
        for name in ("analysis_fields_sha256", "preprocessing_fingerprint",
                     "reservation_record_sha256"):
            del raw[name]
        record.write_text(json.dumps(raw), encoding="utf-8")
        assert self._score(tmp_path, record, "--partition", "evaluation") == 1
        assert _reason(capsys) == "record_predates_checks"

    @pytest.mark.parametrize(
        ("changed", "over", "reason"),
        [
            (("src/x.py",), {}, "tracked_files_changed"),
            (None, {}, "tracked_files_changed"),
            ((), {"provenance_git_commit": "d" * 40}, "provenance_mismatch"),
            ((), {"provenance_dependency_versions": '{"numpy": "0"}'}, "provenance_mismatch"),
            ((), {"provenance_tracked_clean": "false"}, "provenance_mismatch"),
            ((), {"provenance_tracked_clean": None}, "provenance_mismatch"),
        ],
    )
    def test_evaluation_scoring_needs_the_development_code(
        self, tmp_path: Path, artifacts_root: Path, capsys, monkeypatch,
        changed, over, reason,
    ):
        import voice_detector.runtime as runtime

        record_path = self._frozen(tmp_path, artifacts_root, capsys)
        monkeypatch.setattr(runtime, "scoring_library_versions", lambda ffmpeg=None: {})
        monkeypatch.setattr("voice_detector.cli._check_codec_tooling", lambda: "ffmpeg test")
        state = manifest_module.CodeState(_COMMIT, changed, str(tmp_path))
        monkeypatch.setattr(manifest_module, "code_state", lambda directory=None: state)
        dev = _full_store(
            tmp_path, load_freeze_record(record_path), "development", provenance=_provenance(**over)
        )
        code = self._score(
            tmp_path, record_path, "--partition", "evaluation", "--dev-store", str(dev)
        )
        assert code == 1
        assert _reason(capsys) == reason
        assert not (tmp_path / "p.db").exists()

    def test_a_locked_report_needs_intervals(
        self, tmp_path: Path, artifacts_root: Path, capsys
    ):
        record_path = self._frozen(tmp_path, artifacts_root, capsys)
        record = load_freeze_record(record_path)
        evaluation = _full_store(tmp_path, record, "evaluation")
        dev = _full_store(tmp_path, record, "development")
        before = record_path.read_text()
        args = TestReport()._report(
            record_path, evaluation, tmp_path / "out", "--dev-store", str(dev), bootstrap=False
        )
        assert main(args) == 1
        assert _reason(capsys) == "bootstrap_required"
        assert record_path.read_text() == before

    @pytest.mark.parametrize(
        ("field", "value"), [("confidence_level", 95), ("n_resamples", 0), ("seed", -1)]
    )
    def test_unusable_bootstrap_settings_are_refused(
        self, tmp_path: Path, artifacts_root: Path, capsys, field, value
    ):
        record_path = self._frozen(tmp_path, artifacts_root, capsys)
        raw = json.loads(record_path.read_text())
        raw["bootstrap"][field] = value
        record_path.write_text(json.dumps(raw), encoding="utf-8")
        record = load_freeze_record(record_path)
        evaluation = _full_store(tmp_path, record, "evaluation")
        before = record_path.read_text()
        args = TestReport()._report(record_path, evaluation, tmp_path / "out")
        assert main(args) == 1
        assert _reason(capsys) == "bootstrap_invalid"
        assert record_path.read_text() == before

    @pytest.mark.parametrize(
        ("store_over", "changed", "reason"),
        [
            ({"provenance_git_commit": "d" * 40}, (), "provenance_mismatch"),
            ({"provenance_git_commit": None}, (), "provenance_mismatch"),
            ({"provenance_tracked_clean": "false"}, (), "provenance_mismatch"),
            ({}, ("src/voice_detector/metrics.py",), "tracked_files_changed"),
        ],
    )
    def test_a_locked_report_checks_the_stores_and_its_own_code(
        self, tmp_path: Path, artifacts_root: Path, capsys, monkeypatch,
        store_over, changed, reason,
    ):
        record_path = self._frozen(tmp_path, artifacts_root, capsys)
        record = load_freeze_record(record_path)
        evaluation = _full_store(tmp_path, record, "evaluation")
        dev = _full_store(tmp_path, record, "development", provenance=_provenance(**store_over))
        state = manifest_module.CodeState(_COMMIT, changed, str(tmp_path))
        monkeypatch.setattr(manifest_module, "code_state", lambda directory=None: state)
        before = record_path.read_text()
        args = TestReport()._report(
            record_path, evaluation, tmp_path / "out", "--dev-store", str(dev)
        )
        assert main(args) == 1
        assert _reason(capsys) == reason
        assert record_path.read_text() == before

    def test_the_freeze_record_itself_does_not_count_as_changed(
        self, tmp_path: Path, artifacts_root: Path, capsys, monkeypatch
    ):
        record_path = self._frozen(tmp_path, artifacts_root, capsys)
        raw = json.loads(record_path.read_text())
        raw["bootstrap"]["n_resamples"] = 20
        record_path.write_text(json.dumps(raw), encoding="utf-8")
        record = load_freeze_record(record_path)
        evaluation = _full_store(tmp_path, record, "evaluation")
        dev = _full_store(tmp_path, record, "development")
        state = manifest_module.CodeState(_COMMIT, (record_path.name,), str(tmp_path))
        monkeypatch.setattr(manifest_module, "code_state", lambda directory=None: state)
        args = TestReport()._report(
            record_path, evaluation, tmp_path / "out", "--dev-store", str(dev)
        )
        assert main(args) == 0
        report = json.loads((tmp_path / "out" / "evaluation_report.json").read_text())
        provenance = report["provenance"]
        assert provenance["scoring_git_commit"] == provenance["report_git_commit"] == _COMMIT
        assert provenance["scoring_commit_differs_from_freeze"] is (record.git_commit != _COMMIT)

    @pytest.mark.parametrize(
        ("make", "reason"),
        [
            ({"train_split": "evaluation"}, "bundle_provenance_mismatch"),
            ({"dev_split": "train"}, "bundle_provenance_mismatch"),
            ({"train_manifest_hash": "e" * 64}, "bundle_provenance_mismatch"),
            ({"train_manifest_hash": None}, "bundle_provenance_mismatch"),
            ({"train_preprocessing_version": "mfcc-v1"}, "bundle_provenance_mismatch"),
            ({"reservation_record_sha256": "e" * 64}, "bundle_provenance_mismatch"),
            ({"dev_select_metrics": {"n_bonafide": 1, "n_spoof": 1}}, "bundle_provenance_mismatch"),
            ({"dev_threshold_metrics": None}, "bundle_provenance_mismatch"),
        ],
    )
    def test_lr_bundle_from_other_data_is_refused(
        self, tmp_path: Path, artifacts_root: Path, capsys, make, reason
    ):
        manifest_dir = _catalog(tmp_path)
        bundle = _bundle(
            artifacts_root, "lr_baseline", "lr_run_record.json",
            _lr_record(**{**_lr_provenance(), **make}),
        )
        (bundle / "lr_pipeline.joblib").write_bytes(b"placeholder")
        assert main(_freeze_args(manifest_dir, tmp_path / "f.json", bundle, dry_run=False)) == 1
        assert _reason(capsys) == reason
        assert not (tmp_path / "f.json").exists()

    def test_lr_trained_before_the_roles_were_added_is_accepted(
        self, tmp_path: Path, artifacts_root: Path, capsys
    ):
        manifest_dir = _catalog(tmp_path)
        before = _reserved()[1]["manifest_hash_before"]
        assert before != _reserved()[1]["manifest_hash_after"]
        bundle = _bundle(
            artifacts_root, "lr_baseline", "lr_run_record.json",
            _lr_record(**{**_lr_provenance(), "train_manifest_hash": before}),
        )
        (bundle / "lr_pipeline.joblib").write_bytes(b"placeholder")
        assert main(_freeze_args(manifest_dir, tmp_path / "f.json", bundle)) == 0

    @pytest.mark.parametrize(
        ("make", "reason"),
        [
            ({"reservation_record_sha256": None, "manifest_hash": None},
             "bundle_without_provenance"),
            ({"reservation_record_sha256": None}, "bundle_provenance_mismatch"),
            ({"manifest_hash": None}, "bundle_provenance_mismatch"),
            ({"reservation_record_sha256": "e" * 64}, "bundle_provenance_mismatch"),
            ({"manifest_hash": "e" * 64}, "bundle_provenance_mismatch"),
            ({"dev_select_metrics": {}}, "bundle_provenance_mismatch"),
        ],
    )
    def test_cnn_bundle_from_other_data_is_refused(
        self, tmp_path: Path, artifacts_root: Path, capsys, make, reason
    ):
        manifest_dir = _catalog(tmp_path)
        bundle = _cnn_bundle(artifacts_root, **make)
        assert main(_freeze_args(manifest_dir, tmp_path / "f.json", bundle)) == 1
        assert _reason(capsys) == reason

    def test_a_catalog_with_other_roles_is_refused(
        self, tmp_path: Path, artifacts_root: Path, capsys
    ):
        manifest_dir = _catalog(tmp_path)
        rows = [{**row, "development_role": None} for row in _reserved()[0]]
        write_manifest_sqlite(rows, manifest_dir / "manifest.sqlite")
        bundle = _lr_bundle(artifacts_root)
        assert main(_freeze_args(manifest_dir, tmp_path / "f.json", bundle)) == 1
        assert _reason(capsys) == "reservation_mismatch"

    def test_settings_that_scoring_reads_must_be_frozen(
        self, tmp_path: Path, artifacts_root: Path, capsys
    ):
        manifest_dir = _catalog(tmp_path)
        folder = tmp_path / "phase"
        folder.mkdir()
        (folder / "evaluation_protocol.yaml").write_text(EVALUATION_CONFIG.read_text())
        args = _freeze_args(manifest_dir, tmp_path / "f.json", _lr_bundle(artifacts_root))
        args[args.index("--evaluation-config") + 1] = str(folder / "evaluation_protocol.yaml")
        assert main(args) == 1
        assert _reason(capsys) == "settings_not_pinned"

    def test_a_record_that_leaves_out_a_settings_file_is_refused_at_scoring(
        self, tmp_path: Path, artifacts_root: Path, capsys
    ):
        record = self._frozen(tmp_path, artifacts_root, capsys)
        raw = json.loads(record.read_text())
        del raw["config_hashes"]["robustness_spec.yaml"]
        record.write_text(json.dumps(raw), encoding="utf-8")
        assert self._score(tmp_path, record) == 1
        assert _reason(capsys) == "settings_not_pinned"

    def test_an_evaluation_store_scored_from_changed_files_is_not_reported(
        self, tmp_path: Path, artifacts_root: Path, capsys
    ):
        record_path = self._frozen(tmp_path, artifacts_root, capsys)
        record = load_freeze_record(record_path)
        evaluation = _full_store(
            tmp_path, record, "evaluation",
            provenance=_provenance(provenance_tracked_clean="false"),
        )
        dev = _full_store(tmp_path, record, "development")
        before = record_path.read_text()
        args = TestReport()._report(
            record_path, evaluation, tmp_path / "out", "--dev-store", str(dev)
        )
        assert main(args) == 1
        assert _reason(capsys) == "provenance_mismatch"
        assert record_path.read_text() == before


class TestRefusalsGiveAReason:
    """A refusal is a JSON reason, not a traceback."""

    def test_a_record_with_an_unknown_field(self, tmp_path: Path, artifacts_root: Path, capsys):
        path = _freeze(tmp_path, artifacts_root)
        capsys.readouterr()
        raw = {**json.loads(path.read_text()), "added_later": 1}
        path.write_text(json.dumps(raw), encoding="utf-8")
        for args in (
            ["eval-score", "--freeze-record", str(path), "--manifest-dir",
             str(tmp_path / "manifest"), "--config", str(PROJECT_CONFIG),
             "--store", str(tmp_path / "p.db")],
            ["eval-report", "--freeze-record", str(path), "--store", str(tmp_path / "p.db")],
        ):
            assert main(args) == 1
            out = json.loads(capsys.readouterr().out)
            assert out["reason"] == "record_invalid"
            assert "added_later" in out["detail"]

    @pytest.mark.parametrize(
        "change",
        [
            lambda record: [record],
            lambda record: {k: v for k, v in record.items() if k != "coverage"},
            lambda record: {**record, "coverage": {"per_speaker": [{"speaker_id": "x"}]}},
            lambda record: {**record, "coverage": {"per_speaker": []}},
        ],
    )
    def test_a_broken_reservation_record(
        self, tmp_path: Path, artifacts_root: Path, capsys, change
    ):
        manifest_dir = _catalog(tmp_path)
        bundle = _lr_bundle(artifacts_root)
        record = change(dict(_reserved()[1]))
        (tmp_path / "dev_reservation_frozen.json").write_text(json.dumps(record))
        assert main(_freeze_args(manifest_dir, tmp_path / "f.json", bundle)) == 1
        assert _reason(capsys) == "reservation_invalid"

    @pytest.mark.parametrize(
        ("field", "value"), [("method", "bca"), ("resampling_unit", "source_id")]
    )
    def test_an_interval_kind_the_report_does_not_compute(
        self, tmp_path: Path, artifacts_root: Path, capsys, field, value
    ):
        manifest_dir = _catalog(tmp_path)
        folder = tmp_path / "settings"
        folder.mkdir()
        spec = yaml.safe_load(EVALUATION_CONFIG.read_text())
        spec["bootstrap"][field] = value
        (folder / "evaluation_protocol.yaml").write_text(yaml.safe_dump(spec))
        (folder / "robustness_spec.yaml").write_text(
            Path("configs/robustness_spec.yaml").read_text()
        )
        args = _freeze_args(manifest_dir, tmp_path / "f.json", _lr_bundle(artifacts_root))
        args[args.index("--evaluation-config") + 1] = str(folder / "evaluation_protocol.yaml")
        assert main(args) == 1
        assert _reason(capsys) == "settings_invalid"
