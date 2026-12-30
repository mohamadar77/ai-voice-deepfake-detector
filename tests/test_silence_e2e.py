"""probe-dev's three forms through ``cli.main`` with nothing replaced but git (#84).

The real preflight, checksums, decoder, torch loader, scoring and report run on
synthetic audio and random-weight bundles. This proves the parts are wired
together, not that scoring is correct: the gate's recorded metrics come from the
same scorer the run then uses.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")
pytest.importorskip("torchaudio")
soundfile = pytest.importorskip("soundfile")

from conftest import full_manifest_rows  # noqa: E402
from test_eval_scoring import _cnn_record  # noqa: E402
from test_silence_rebuild import report_words  # noqa: E402
from test_silence_run import synth  # noqa: E402

from voice_detector import exploration  # noqa: E402
from voice_detector import manifest as m  # noqa: E402
from voice_detector import reservation as r  # noqa: E402
from voice_detector import silence_probes as sp  # noqa: E402
from voice_detector import silence_store as ss  # noqa: E402
from voice_detector.cli import main  # noqa: E402
from voice_detector.cnn_dataset import MelSpec  # noqa: E402
from voice_detector.cnn_pilot import CompactMelCNN  # noqa: E402
from voice_detector.cnn_scoring import load_cnn_scorer  # noqa: E402
from voice_detector.cnn_train import save_cnn_bundle  # noqa: E402
from voice_detector.evaluation import hash_directory  # noqa: E402
from voice_detector.metrics import evaluate_clip_scores  # noqa: E402
from voice_detector.preprocessing import AudioConfig, load_waveform  # noqa: E402
from voice_detector.scoring import (  # noqa: E402
    CNN_AGGREGATION_RULE,
    DECISION_RULE,
    SCORE_DIRECTION,
)

ROOT = Path(__file__).resolve().parents[1]
NAMES = ("cnn_clean_seed1", "cnn_augmented_seed1")


def _manifest(tmp: Path) -> tuple[list[dict[str, Any]], dict[str, Any], bytes]:
    """A catalog and reservation whose checksums are those of real audio files."""

    audio = tmp / "la" / "audio"
    audio.mkdir(parents=True)
    rows = [dict(row) for row in full_manifest_rows()]
    for row in rows:
        path = audio / f"{row['clip_id']}.flac"
        soundfile.write(path, synth(row["clip_id"]), 16000)
        row["checksum_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        row["local_path"] = f"audio/{row['clip_id']}.flac"
    spec = r.load_reservation_spec(ROOT / "configs" / "dev_reservation.yaml")
    plan = r.plan_reservation(rows, spec)
    record = r.build_reservation_record(plan)
    record_bytes = json.dumps(record).encode()
    (tmp / "reservation.json").write_bytes(record_bytes)
    rows = [dict(row) for row in plan.rows]
    summary = m.manifest_summary(rows, manifest_hash=m.compute_manifest_hash(rows), missing=[])
    meta = m.build_catalog_meta(summary, json.dumps(summary, sort_keys=True), with_checksum=True)
    m.write_manifest_sqlite(rows, tmp / "manifest" / "manifest.sqlite", meta=meta)
    return rows, record, record_bytes


def _bundles(tmp: Path, rows, record, record_bytes) -> None:
    """Two random-weight CNN bundles that reproduce their recorded select metrics."""

    study = yaml.safe_load((ROOT / "configs" / "cnn_study.yaml").read_text(encoding="utf-8"))
    mel = MelSpec(n_mels=study["mel"]["n_mels"], window_seconds=study["mel"]["window_seconds"])
    select = sorted(sp.select_rows(rows), key=lambda row: row["clip_id"])
    reserved = [
        s for s in record["coverage"]["per_speaker"] if s["development_role"] == r.ROLE_THRESHOLD
    ]
    pins = {}
    for seed, name in enumerate(NAMES):
        torch.manual_seed(seed)
        model = CompactMelCNN(n_mels=mel.n_mels, n_frames=mel.n_frames).eval()
        stats = torch.zeros(mel.n_mels), torch.ones(mel.n_mels)
        run = _cnn_record(
            mel_config=study["mel"],
            input_policy={
                "short_clip_handling": "repeat_pad",
                "eval_windowing": "option_d_deterministic",
                "eval_aggregation": CNN_AGGREGATION_RULE,
            },
            model={
                "class": "CompactMelCNN",
                "n_params": sum(p.numel() for p in model.parameters()),
            },
            normalization={
                "method": "per_channel_standardize",
                "mean": stats[0].tolist(),
                "std": stats[1].tolist(),
            },
            threshold={"value": 0.0, "decision_rule": DECISION_RULE},
            reservation_record_sha256=hashlib.sha256(record_bytes).hexdigest(),
            manifest_hash=record["manifest_hash_after"],
        )
        first = tmp / "first" / name
        first.parent.mkdir(exist_ok=True)
        save_cnn_bundle(model, run, stats, first)
        scorer = load_cnn_scorer(first)
        audio = AudioConfig(sample_rate_hz=16000)
        scores = np.array(
            [
                np.mean(
                    scorer.score_with_columns(
                        load_waveform(tmp / "la" / row["local_path"], audio)
                    ).window_scores
                )
                for row in select
            ]
        )
        run["threshold"]["value"] = float(np.median(scores))
        metrics = evaluate_clip_scores(
            [row["clip_id"] for row in select],
            [row["label"] for row in select],
            scores,
            threshold=run["threshold"]["value"],
            score_direction=SCORE_DIRECTION,
        ).as_dict()
        run["dev_select_metrics"] = metrics
        run["dev_threshold_metrics"] = {
            key: sum(s[key] for s in reserved) for key in ("n_bonafide", "n_spoof")
        }
        bundle = tmp / "bundles" / name
        bundle.parent.mkdir(exist_ok=True)
        save_cnn_bundle(model, run, stats, bundle)
        pins[name] = {
            "bundle_hash": hash_directory(bundle),
            "stage": "phase1",
            "family": "augmented" if "augmented" in name else "clean",
            "seed": run["seed"],
        }
    (tmp / "pins.yaml").write_text(
        yaml.safe_dump({"version": sp.PINS_VERSION, "pins": pins}), encoding="utf-8"
    )


def test_check_score_and_rebuild_run_together(tmp_path, monkeypatch, capsys):
    rows, record, record_bytes = _manifest(tmp_path)
    monkeypatch.setenv("VOICE_DETECTOR_LA_ROOT", str(tmp_path / "la"))
    _bundles(tmp_path, rows, record, record_bytes)
    probes = tmp_path / "probes.yaml"
    text = (ROOT / "configs" / "silence" / "probes.yaml").read_text(encoding="utf-8")
    assert text.count("n_resamples: 10000") == 1
    probes.write_text(text.replace("n_resamples: 10000", "n_resamples: 40"), encoding="utf-8")
    # Git is the one thing replaced: a clean tree, and settings it tracks.
    monkeypatch.setattr(m, "code_state", lambda directory=None: m.CodeState("e2e", (), None))
    monkeypatch.setattr(sp, "_is_tracked", lambda *_: True)
    monkeypatch.chdir(ROOT)
    out, report = tmp_path / "out" / "store", tmp_path / "out" / "report.json"
    common = ["probe-dev", "--probes", str(probes), "--out-dir", str(out), "--report", str(report)]
    inputs = ["--bundle-pins", str(tmp_path / "pins.yaml")]
    inputs += ["--manifest-dir", str(tmp_path / "manifest")]
    inputs += ["--reservation", str(tmp_path / "reservation.json"), "--all-spoof"]
    for name in NAMES:
        inputs += ["--bundle", str(tmp_path / "bundles" / name)]

    def command(*args: str) -> dict[str, Any]:
        code = main([*common, *args])
        printed = capsys.readouterr().out
        assert code == 0, printed
        return json.loads(printed)

    scanned: list[str] = []
    real = exploration.find_private_content
    monkeypatch.setattr(
        exploration,
        "find_private_content",
        lambda text, **kwargs: scanned.append(text) or real(text, **kwargs),
    )
    assert command(*inputs, "--check")["status"] == "check_ok"
    early = report_words("\n".join(scanned))
    assert not out.exists() and not report.exists()

    assert command(*inputs)["status"] == "complete"
    first = json.loads(report.read_text(encoding="utf-8"))
    assert all(entry["within_tolerance"] for entry in first["gate"].values())
    report.unlink()

    assert command("--stage", "report")["status"] == "complete"
    again = json.loads(report.read_text(encoding="utf-8"))
    for key in ("models", "subset", "edits", "gate", "room_tone"):
        assert again[key] == first[key], key

    command(*inputs, "--rerun-reason", "second")
    second = json.loads(report.read_text(encoding="utf-8"))
    assert [entry["run_id"] for entry in second["rerun_history"]] == [first["provenance"]["run_id"]]
    assert second["provenance"]["rerun_reason"] == "second"

    # Preflight saw every word that could match a host name, on the real settings and pins.
    stored = {k: v for k, v in ss.read_run(out)[0].items() if k != "hostname"}
    late = report_words(report.read_text(encoding="utf-8")) | report_words(
        sp.canonical_json(stored)
    )
    assert {"augmented", "bundle_pins"} <= late
    assert sorted(late - early - {"e2e", "second"}) == []
