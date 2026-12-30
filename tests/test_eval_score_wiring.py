"""``eval-score`` run to completion on synthetic files.

The other tests check each guard on its own. These check that the commands use
them. Scorers, the audio decoder and the codec are stand-ins, so no torch,
librosa or soundfile is needed.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import test_eval_cli as helpers
import yaml
from conftest import manifest_row
from test_eval_cli import artifacts_root, clean_code  # noqa: F401 - fixtures

from voice_detector import augmentation, eval_scoring, preprocessing
from voice_detector import manifest as mm
from voice_detector.cli import main
from voice_detector.eval_ledger import open_ledger
from voice_detector.evaluation import load_freeze_record
from voice_detector.features import preprocessing_fingerprint
from voice_detector.prediction_store import (
    completed_pairs,
    compute_predictions_hash,
    get_metadata,
)
from voice_detector.scoring import WaveformScore

_STORES = {"development": "dev.db", "evaluation": "eval.db"}
_DEVELOPMENT_CLIPS = 160


class _Scorer:
    sample_rate_hz = 16000
    on_score: Callable[[], None] = staticmethod(lambda: None)

    def __init__(self, threshold: float) -> None:
        self.threshold = threshold

    def score_waveform(self, waveform: np.ndarray) -> WaveformScore:
        type(self).on_score()
        return WaveformScore(clip_score=float(waveform.mean()), n_windows=1)


def _combined_rows() -> list[dict]:
    """The reserved manifest plus evaluation clips from two more speakers.

    The extra clips stand for a second dataset: they carry no development role,
    so the training manifest and this one differ.
    """

    extra = [
        manifest_row(
            f"X_{speaker}_{i}",
            speaker_id=speaker,
            official_split="evaluation",
            label="spoof" if i % 2 else "bonafide",
            attack_id="A07" if i % 2 else None,
        )
        for speaker in ("LA_0202", "LA_0203")
        for i in range(2)
    ]
    return [*helpers._reserved()[0], *extra]


@pytest.fixture
def run(tmp_path: Path, artifacts_root: Path, monkeypatch, capsys):  # noqa: F811
    configs = tmp_path / "configs"
    shutil.copytree(helpers.PROJECT_CONFIG.parent, configs)
    spec = yaml.safe_load((configs / "evaluation_protocol.yaml").read_text())
    spec["conditions"] = ["clean", "codec_opus_24k"]
    spec["bootstrap"]["n_resamples"] = 20
    (configs / "evaluation_protocol.yaml").write_text(yaml.safe_dump(spec))

    manifest_dir = helpers._catalog(tmp_path)
    (tmp_path / "audio").mkdir()
    rows = [
        {**row, "local_path": str(tmp_path / "audio" / row["clip_id"])}
        for row in _combined_rows()
    ]
    for row in rows:  # the fixture's checksum is the hash of the clip id
        Path(row["local_path"]).write_bytes(row["clip_id"].encode())
    mm.write_manifest_sqlite(
        rows,
        manifest_dir / "manifest.sqlite",
        meta={"manifest_hash": mm.compute_manifest_hash(rows)},
    )

    def load(source, audio):
        return np.frombuffer(source.read(), dtype=np.uint8).astype(np.float32) / 255

    codec_versions = ["ffmpeg 1"]
    monkeypatch.setattr(preprocessing, "load_waveform", load)
    monkeypatch.setattr(
        eval_scoring,
        "load_scorers",
        lambda record, root, pre_config: {
            c.candidate_id: _Scorer(c.threshold) for c in record.candidates
        },
    )
    monkeypatch.setattr(
        eval_scoring, "dev_parity", lambda *a: {"lr_baseline": {"within_tolerance": True}}
    )
    monkeypatch.setattr("voice_detector.cli._check_codec_tooling", lambda: codec_versions[-1])
    monkeypatch.setattr(
        augmentation,
        "codec_transform",
        lambda w, **k: SimpleNamespace(waveform=w / 2, samples_delta=0),
    )
    monkeypatch.setattr(_Scorer, "on_score", staticmethod(lambda: None))

    record = tmp_path / "freeze.json"
    common = ["--manifest-dir", str(manifest_dir), "--config", str(configs / "default.yaml")]
    freeze = [
        "eval-freeze", *common,
        "--evaluation-config", str(configs / "evaluation_protocol.yaml"),
        "--out", str(record),
        "--reservation-record", str(tmp_path / "dev_reservation_frozen.json"),
        "--bundle", str(helpers._lr_bundle(artifacts_root)),
    ]
    assert main(freeze) == 0
    capsys.readouterr()

    def score(partition: str, *extra: str):
        dev = ["--dev-store", str(tmp_path / "dev.db")] if partition == "evaluation" else []
        code = main([
            "eval-score", *common, "--freeze-record", str(record), "--partition", partition,
            "--store", str(tmp_path / _STORES[partition]), *dev, *extra,
        ])
        out = capsys.readouterr()
        return code, json.loads(out.out), out.err

    def report(store: str, *extra: str):
        code = main([
            "eval-report", "--freeze-record", str(record), "--store", str(tmp_path / store),
            "--out-dir", str(tmp_path / "report"), *extra,
        ])
        return code, json.loads(capsys.readouterr().out)

    return SimpleNamespace(
        score=score, report=report, record=record, tmp=tmp_path, codec_versions=codec_versions,
        configs=configs, freeze=freeze,
    )


def _at_call(number: int, action: Callable[[], None]) -> Callable[[], None]:
    calls: list[int] = []

    def on_score() -> None:
        calls.append(1)
        if len(calls) == number:
            action()

    return staticmethod(on_score)


def test_unchanged_input_passes_from_freeze_to_report(run):
    assert run.score("development")[0] == 0
    code, out = run.report("dev.db")  # a rehearsal needs no intervals
    assert (code, out["status"]) == (0, "rehearsal_report")
    assert run.score("evaluation", "--workers", "1")[0] == 0
    meta = get_metadata(run.tmp / "eval.db")
    assert meta["provenance_git_commit"] == helpers._COMMIT
    assert meta["provenance_tracked_clean"] == "true"
    assert json.loads(meta["provenance_dependency_versions"])["ffmpeg"] == "ffmpeg 1"

    code, out = run.report("eval.db", "--dev-store", str(run.tmp / "dev.db"), "--bootstrap")

    assert (code, out["state"]) == (0, "REPORTED")


def test_replaced_audio_is_refused(run):
    assert run.score("development")[0] == 0
    (run.tmp / "audio" / "LA_E_2").write_bytes(b"other")

    code, out, _ = run.score("evaluation")

    assert (code, out["reason"]) == (1, "audio_checksum_mismatch")
    assert completed_pairs(run.tmp / "eval.db") == {}
    assert load_freeze_record(run.record).state == "FROZEN"


def test_a_file_replaced_between_conditions_keeps_the_first(run, monkeypatch):
    target = run.tmp / "audio" / "LA_0001_D_A01"
    monkeypatch.setattr(
        _Scorer, "on_score", _at_call(_DEVELOPMENT_CLIPS, lambda: target.write_bytes(b"x"))
    )

    code, out, _ = run.score("development")

    assert (code, out["reason"]) == (1, "audio_checksum_mismatch")
    assert {condition for _c, condition in completed_pairs(run.tmp / "dev.db")} == {"clean"}


def test_a_commit_while_scoring_keeps_the_next_condition_out(run, monkeypatch):
    state = [mm.code_state()]
    monkeypatch.setattr(mm, "code_state", lambda directory=None: state[0])

    def commit() -> None:
        state[0] = state[0]._replace(commit="d" * 40)

    monkeypatch.setattr(_Scorer, "on_score", _at_call(_DEVELOPMENT_CLIPS + 1, commit))

    code, out, _ = run.score("development")

    assert (code, out["reason"]) == (1, "code_changed_during_run")
    assert f"git_commit: {helpers._COMMIT} -> {'d' * 40}" in out["detail"]
    assert {condition for _c, condition in completed_pairs(run.tmp / "dev.db")} == {"clean"}


def test_a_new_ffmpeg_while_scoring_keeps_the_next_condition_out(run, monkeypatch):
    monkeypatch.setattr(
        _Scorer,
        "on_score",
        _at_call(_DEVELOPMENT_CLIPS + 1, lambda: run.codec_versions.append("ffmpeg 2")),
    )

    code, out, _ = run.score("development")

    assert (code, out["reason"]) == (1, "code_changed_during_run")
    assert "ffmpeg: ffmpeg 1 -> ffmpeg 2" in out["detail"]
    assert {condition for _c, condition in completed_pairs(run.tmp / "dev.db")} == {"clean"}


def test_an_empty_store_left_by_a_refusal_is_explained(run, monkeypatch):
    state = [mm.code_state()]
    monkeypatch.setattr(mm, "code_state", lambda directory=None: state[0])

    def commit() -> None:
        state[0] = state[0]._replace(commit="d" * 40)

    monkeypatch.setattr(_Scorer, "on_score", _at_call(1, commit))
    assert run.score("development")[1]["reason"] == "code_changed_during_run"

    code, out, _ = run.score("development")

    assert (code, out["reason"]) == (1, "store_mismatch")
    assert "holds no predictions, so delete it" in out["detail"]


def test_a_dirty_development_run_warns_and_cannot_unlock_evaluation(run, monkeypatch):
    clean = mm.code_state()
    monkeypatch.setattr(
        mm, "code_state", lambda directory=None: clean._replace(changed=("a.py",))
    )
    code, _out, err = run.score("development")
    assert code == 0 and "cannot unlock" in err

    monkeypatch.setattr(mm, "code_state", lambda directory=None: clean)

    out = run.score("evaluation")[1]
    assert out["reason"] == "provenance_mismatch"
    assert "tracked_clean: false -> true" in out["detail"]


def test_a_report_without_any_interval_is_not_final(run):
    assert run.score("development")[0] == 0
    assert run.score("evaluation")[0] == 0
    # One speaker in evaluation: no speaker interval. Development keeps its twenty.
    with sqlite3.connect(run.tmp / "eval.db") as conn:
        conn.execute("UPDATE predictions SET speaker_id = 'one'")
    with open_ledger(create=False) as ledger:  # the store as if scored this way
        edited = compute_predictions_hash(run.tmp / "eval.db")
        ledger.record(ledger.runs()[0].run_id, "completed", {"predictions_hash": edited})

    code, out = run.report("eval.db", "--dev-store", str(run.tmp / "dev.db"), "--bootstrap")

    assert (code, out["reason"]) == (1, "no_usable_interval")
    assert load_freeze_record(run.record).state == "SCORED"


def test_workers_use_the_verifying_decoder(run):
    context = eval_scoring.production_worker_context(
        load_freeze_record(run.record), run.tmp, None, None
    )
    assert context.decode is eval_scoring.decode_verified


def test_the_example_local_settings_give_the_frozen_fingerprint(run):
    fingerprints = {
        preprocessing_fingerprint(
            preprocessing.PreprocessingConfig.from_mapping(
                yaml.safe_load((run.configs / name).read_text())
            )
        )
        for name in ("default.yaml", "example.local.yaml")
    }
    assert fingerprints == {load_freeze_record(run.record).preprocessing_fingerprint}
