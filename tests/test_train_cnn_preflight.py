"""What ``train-cnn`` refuses before any training starts.

No PyTorch here: every refusal happens before the training module is imported, so
these tests replace that module with a stand-in. A synthetic catalog is frozen
with the real reservation code and checked with the real verification.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import types
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from voice_detector import reservation as r
from voice_detector.cli import _tracked_files_clean, main
from voice_detector.hashing import hash_directory, hash_file, is_occupied
from voice_detector.manifest import compute_manifest_hash, write_manifest_sqlite

Rows = Callable[..., list[dict[str, Any]]]


def _fake_training(monkeypatch: pytest.MonkeyPatch, train_and_save_cnn: Callable) -> None:
    module = types.ModuleType("voice_detector.cnn_train")
    module.train_and_save_cnn = train_and_save_cnn
    monkeypatch.setitem(sys.modules, "voice_detector.cnn_train", module)


@pytest.fixture
def no_training(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail the test if training is reached."""

    def reached(*args: Any, **kwargs: Any) -> None:
        pytest.fail("training started")

    _fake_training(monkeypatch, reached)


@pytest.fixture
def training_calls(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Stand in for training and record what the command handed to it."""

    calls: list[dict[str, Any]] = []

    def fake(train_rows: Any, dev_rows: Any, frozen_record: Any, study: Any, **kwargs: Any):
        calls.append({"train_rows": train_rows, "dev_rows": dev_rows, **kwargs})
        metrics = dict.fromkeys(
            (
                "eer",
                "roc_auc",
                "macro_f1",
                "balanced_accuracy",
                "human_false_positive_rate",
                "synthetic_detection_rate",
            ),
            0.0,
        )
        run_record = {
            "best_epoch": 1,
            "total_epochs": 1,
            "threshold": {"value": 0.0},
            "dev_full_metrics": metrics,
            "total_seconds": 0.0,
        }
        return run_record, {}

    _fake_training(monkeypatch, fake)
    return calls


@pytest.fixture
def frozen(make_rows: Rows, reservation_spec: r.ReservationSpec, tmp_path: Path):
    """A frozen reservation: the catalog rows carrying roles, and the record file."""

    plan = r.plan_reservation(make_rows(), reservation_spec)
    record = r.build_reservation_record(plan)
    record_path = tmp_path / "dev_reservation_frozen.json"
    record_path.write_text(json.dumps(record, indent=4) + "\n", encoding="utf-8")
    return [dict(row) for row in plan.rows], record_path


def _train(
    tmp_path: Path,
    rows: list[dict[str, Any]],
    record_path: Path,
    out_dir: Path | None = None,
) -> int:
    write_manifest_sqlite(rows, tmp_path / "manifest" / "manifest.sqlite")
    return main(
        [
            "train-cnn",
            "--manifest-dir",
            str(tmp_path / "manifest"),
            "--frozen-record",
            str(record_path),
            "--out-dir",
            str(out_dir or tmp_path / "bundle"),
        ]
    )


def _refusal(capsys: pytest.CaptureFixture[str]) -> str:
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "refused"
    return payload["reason"]


def _dev_row(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return next(row for row in rows if row["official_split"] == "development")


def test_a_matching_catalog_reaches_training_with_both_hashes(
    tmp_path: Path,
    frozen: tuple,
    training_calls: list[dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("platform.node", lambda: "sentinel-host")
    monkeypatch.setattr("socket.gethostname", lambda: "sentinel-host")
    rows, record_path = frozen
    assert _train(tmp_path, rows, record_path) == 0
    assert not list(tmp_path.glob(".*.tmp-*"))  # the write probe is removed

    (call,) = training_calls
    assert call["manifest_hash"] == compute_manifest_hash(rows)
    record_bytes = record_path.read_bytes()
    assert call["reservation_record_sha256"] == hashlib.sha256(record_bytes).hexdigest()
    assert {row["official_split"] for row in call["train_rows"]} == {"train"}
    assert {row["official_split"] for row in call["dev_rows"]} == {"development"}
    # An exact key set, so nothing such as a hostname can slip in unnoticed.
    assert set(call["environment"]) == {
        "python",
        "dependency_versions",
        "cpu_model",
        "cpu_count",
        "tracked_files_clean",
    }
    assert "torch" in call["environment"]["dependency_versions"]
    assert "sentinel-host" not in json.dumps(call["environment"])


def _change_one_role(rows: list[dict[str, Any]]) -> None:
    row = _dev_row(rows)
    other = {r.ROLE_SELECT: r.ROLE_THRESHOLD, r.ROLE_THRESHOLD: r.ROLE_SELECT}
    row["development_role"] = other[row["development_role"]]


def _drop_one_clip(rows: list[dict[str, Any]]) -> None:
    rows.remove(_dev_row(rows))


def _add_one_clip(rows: list[dict[str, Any]]) -> None:
    rows.append({**_dev_row(rows), "clip_id": "LA_D_extra"})


def _change_one_checksum(rows: list[dict[str, Any]]) -> None:
    _dev_row(rows)["checksum_sha256"] = "0" * 64


@pytest.mark.parametrize(
    "tamper", [_change_one_role, _drop_one_clip, _add_one_clip, _change_one_checksum]
)
def test_a_catalog_that_differs_from_the_record_is_refused(
    tmp_path: Path,
    frozen: tuple,
    no_training: None,
    capsys: pytest.CaptureFixture[str],
    tamper: Callable[[list[dict[str, Any]]], None],
) -> None:
    rows, record_path = frozen
    tamper(rows)
    assert _train(tmp_path, rows, record_path) == 1
    assert _refusal(capsys) == "reservation_mismatch"
    assert not (tmp_path / "bundle").exists()


def _move_a_speaker(record: dict[str, Any]) -> None:
    record["speakers"]["threshold"].append(record["speakers"]["select"].pop())


def _change_the_hash(record: dict[str, Any]) -> None:
    record["manifest_hash_after"] = "0" * 64


@pytest.mark.parametrize(
    ("edit", "reason"),
    [(_move_a_speaker, "unreadable_frozen_record"), (_change_the_hash, "reservation_mismatch")],
)
def test_an_edited_reservation_file_is_refused(
    tmp_path: Path,
    frozen: tuple,
    no_training: None,
    capsys: pytest.CaptureFixture[str],
    edit: Callable[[dict[str, Any]], None],
    reason: str,
) -> None:
    rows, record_path = frozen
    record = json.loads(record_path.read_text(encoding="utf-8"))
    edit(record)
    record_path.write_text(json.dumps(record), encoding="utf-8")
    assert _train(tmp_path, rows, record_path) == 1
    assert _refusal(capsys) == reason


def test_an_existing_bundle_is_refused_before_anything_is_read(
    tmp_path: Path, no_training: None, capsys: pytest.CaptureFixture[str]
) -> None:
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "cnn_run_record.json").write_text("{}", encoding="utf-8")
    before = hash_directory(bundle)
    # No catalog and no record exist, so reaching either one would raise.
    code = main(
        [
            "train-cnn",
            "--manifest-dir",
            str(tmp_path / "missing"),
            "--frozen-record",
            str(tmp_path / "missing.json"),
            "--out-dir",
            str(bundle),
        ]
    )
    assert code == 1
    assert _refusal(capsys) == "bundle_exists"
    assert hash_directory(bundle) == before


def test_an_empty_output_folder_is_accepted(
    tmp_path: Path, frozen: tuple, training_calls: list[dict[str, Any]]
) -> None:
    rows, record_path = frozen
    (tmp_path / "bundle").mkdir()
    assert _train(tmp_path, rows, record_path) == 0
    assert len(training_calls) == 1


def test_only_a_missing_path_or_empty_folder_is_free(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    assert not is_occupied(tmp_path / "missing")
    assert not is_occupied(empty)
    assert is_occupied(tmp_path)
    file = tmp_path / "file"
    file.write_text("x", encoding="utf-8")
    assert is_occupied(file)
    monkeypatch.setattr("os.path.ismount", lambda path: True)
    assert is_occupied(empty)


def test_a_missing_reservation_file_is_refused(
    tmp_path: Path, frozen: tuple, no_training: None, capsys: pytest.CaptureFixture[str]
) -> None:
    rows, _ = frozen
    assert _train(tmp_path, rows, tmp_path / "missing.json") == 1
    assert _refusal(capsys) == "unreadable_frozen_record"


def test_an_output_folder_under_a_file_is_refused_before_training(
    tmp_path: Path, frozen: tuple, no_training: None, capsys: pytest.CaptureFixture[str]
) -> None:
    rows, record_path = frozen
    (tmp_path / "file").write_text("x", encoding="utf-8")
    assert _train(tmp_path, rows, record_path, tmp_path / "file" / "bundle") == 1
    assert _refusal(capsys) == "bundle_unwritable"


@pytest.mark.skipif(os.geteuid() == 0, reason="root can write anywhere")
def test_an_empty_folder_in_a_read_only_parent_is_refused_before_training(
    tmp_path: Path, frozen: tuple, no_training: None, capsys: pytest.CaptureFixture[str]
) -> None:
    rows, record_path = frozen
    parent = tmp_path / "locked"
    (parent / "bundle").mkdir(parents=True)
    parent.chmod(0o500)
    try:
        assert _train(tmp_path, rows, record_path, parent / "bundle") == 1
    finally:
        parent.chmod(0o700)
    assert _refusal(capsys) == "bundle_unwritable"


def test_a_link_to_a_mount_point_is_occupied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mount = tmp_path / "mount"
    mount.mkdir()
    link = tmp_path / "link"
    link.symlink_to(mount)
    real = mount.resolve()
    monkeypatch.setattr("os.path.ismount", lambda path: Path(path) == real)
    assert is_occupied(link)


def test_hash_file_is_sha256_over_every_byte(tmp_path: Path) -> None:
    data = bytes(range(256)) * 1024  # several read chunks
    path = tmp_path / "file"
    path.write_bytes(data)
    assert hash_file(path) == hashlib.sha256(data).hexdigest()


def test_tracked_files_clean_follows_git(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))

    def git(*args: str) -> None:
        options = (
            "user.name=test",
            "user.email=test@example.invalid",
            "commit.gpgsign=false",
            f"core.hooksPath={os.devnull}",
        )
        command = ["git", *(part for option in options for part in ("-c", option)), *args]
        subprocess.run(command, check=True, capture_output=True)

    assert _tracked_files_clean() is None  # not a repository
    git("init", "-q")
    Path("tracked").write_text("a", encoding="utf-8")
    git("add", "tracked")
    git("commit", "-q", "-m", "first")
    Path("untracked").write_text("b", encoding="utf-8")
    assert _tracked_files_clean() is True
    Path("tracked").write_text("changed", encoding="utf-8")
    assert _tracked_files_clean() is False


def test_refusing_does_not_import_the_training_module(
    tmp_path: Path,
    frozen: tuple,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # A None entry makes any import of the module raise.
    monkeypatch.setitem(sys.modules, "voice_detector.cnn_train", None)
    rows, record_path = frozen
    _drop_one_clip(rows)
    assert _train(tmp_path, rows, record_path) == 1
    assert _refusal(capsys) == "reservation_mismatch"


# -- study runs (#84, WP4) -----------------------------------------------------

STUDY = "configs/silence/cnn_study_e1e2.yaml"
EDGE = "configs/silence/edge_policy.yaml"


def _study_train(tmp_path: Path, frozen: tuple, *extra: str, study: str = STUDY) -> int:
    rows, record_path = frozen
    write_manifest_sqlite(rows, tmp_path / "manifest" / "manifest.sqlite")
    return main(
        [
            "train-cnn",
            "--manifest-dir",
            str(tmp_path / "manifest"),
            "--frozen-record",
            str(record_path),
            "--study-config",
            study,
            *extra,
        ]
    )


def _study_flags(tmp_path: Path, arm: str = "control") -> list[str]:
    return [
        "--arm",
        arm,
        "--seed",
        "20261004",
        "--out-dir",
        str(tmp_path / "run"),
        "--check-report",
        str(tmp_path / "report.json"),
    ]


@pytest.mark.parametrize("flag", ["--arm", "--seed", "--out-dir", "--check-report"])
def test_a_study_run_needs_every_flag(
    tmp_path: Path, frozen: tuple, no_training: None, capsys, flag: str
) -> None:
    flags = _study_flags(tmp_path)
    at = flags.index(flag)
    del flags[at : at + 2]
    assert _study_train(tmp_path, frozen, *flags) == 1
    assert _refusal(capsys) == "study_flags_missing"
    assert not (tmp_path / "run").exists()


def test_a_study_run_takes_no_run_label(
    tmp_path: Path, frozen: tuple, no_training: None, capsys
) -> None:
    flags = [*_study_flags(tmp_path), "--run-label", "clean"]
    assert _study_train(tmp_path, frozen, *flags) == 1
    assert _refusal(capsys) == "run_label_refused"


@pytest.mark.parametrize(
    "flags",
    [["--arm", "control"], ["--edge-policy", EDGE], ["--check-report", "report.json"]],
)
def test_the_phase1_study_takes_no_study_flag(
    tmp_path: Path, frozen: tuple, no_training: None, capsys, flags: list[str]
) -> None:
    assert _study_train(tmp_path, frozen, *flags, study="configs/cnn_study.yaml") == 1
    assert _refusal(capsys) == "study_flags_refused"


def test_an_unknown_study_version_is_refused(
    tmp_path: Path, frozen: tuple, no_training: None, capsys
) -> None:
    other = tmp_path / "study.yaml"
    other.write_text("version: cnn-study-v9\n", encoding="utf-8")
    assert _study_train(tmp_path, frozen, study=str(other)) == 1
    assert _refusal(capsys) == "study_invalid"


@pytest.mark.parametrize("policy", [[], ["--edge-policy", "configs/silence/probes_e1e2.yaml"]])
def test_the_treated_arm_is_refused_without_its_edge_policy(
    tmp_path: Path, frozen: tuple, no_training: None, capsys, policy: list[str]
) -> None:
    pytest.importorskip("librosa")
    flags = [*_study_flags(tmp_path, "treated"), *policy]
    assert _study_train(tmp_path, frozen, *flags) == 1
    assert _refusal(capsys) == "edge_policy_invalid"
    assert not (tmp_path / "run").exists()
