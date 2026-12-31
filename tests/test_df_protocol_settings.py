"""The committed settings of the ASVspoof 2021 DF transfer test (``configs/phase2``).

They are pinned by the DF freeze, after which no value can change, so these tests state
the approved protocol (``docs/df-transfer-protocol.md``) a second time and compare.
"""

from __future__ import annotations

import hashlib
import json
import re
import shlex
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import test_eval_cli as helpers
import yaml
from conftest import manifest_row
from test_eval_cli import artifacts_root, clean_code  # noqa: F401 - fixtures

from voice_detector import eval_scoring, preprocessing
from voice_detector import manifest as mm
from voice_detector.cli import build_parser, main
from voice_detector.eval_preflight import load_wiring_check
from voice_detector.evaluation import (
    FreezeMismatchError,
    load_evaluation_spec,
    load_freeze_record,
)
from voice_detector.scoring import WaveformScore
from voice_detector.tags import ClipTags, clip_tags_sha256, write_clip_tags

CONFIGS = Path("configs").resolve()
PHASE2 = CONFIGS / "phase2"
SETTINGS = PHASE2 / "evaluation_protocol.yaml"
G2_RECORD = Path("reports/evaluation_freeze_g2.json").resolve()

TAGS_SHA256 = "b0b5e99a2a2f4244b833eea02b9fae174f19341fb59b866e13a24df8d9ded337"
CODECS = [
    "nocodec", "low_mp3", "high_mp3", "low_m4a", "high_m4a", "low_ogg", "high_ogg",
    "mp3m4a", "oggm4a",
]
VOCODERS = [
    "neural_vocoder_autoregressive", "neural_vocoder_nonautoregressive",
    "traditional_vocoder", "waveform_concatenation", "unknown",
]
VCC_VOCODERS = [v for v in VOCODERS if v != "waveform_concatenation"]
VCC = ["vcc2018", "vcc2020"]
UNSEEN = [f"A{n:02d}" for n in (7, 8, 9, 10, 11, 12, 13, 14, 15, 17, 18)]
KNOWN = ["A16", "A19"]
LA = {"source": ["asvspoof"]}

# Plan 3.3 and section 6: every slice and what it selects.
SLICES: dict[str, dict] = {
    "vcc": {"where": {"source": VCC}},
    "vcc2018": {"where": {"source": ["vcc2018"]}},
    "vcc2020": {"where": {"source": ["vcc2020"]}},
    "la2019": {"where": LA},
    "la2019_unseen": {"where": LA, "attack_ids": UNSEEN},
    "la2019_known": {"where": LA, "attack_ids": KNOWN},
    "la2019_nocodec": {"where": {**LA, "codec": ["nocodec"]}},
    "pooled": {},
    **{f"codec_{c}": {"where": {"codec": [c]}} for c in CODECS},
    **{f"vcc_codec_{c}": {"where": {"source": VCC, "codec": [c]}} for c in CODECS},
    **{f"vocoder_{v}": {"spoof_where": {"vocoder": [v]}} for v in VOCODERS},
    **{
        f"vcc_vocoder_{v}": {"where": {"source": VCC}, "spoof_where": {"vocoder": [v]}}
        for v in VCC_VOCODERS
    },
}

# Plan 3.7: the pooled Phase 1 evaluation EERs.
REFERENCE_EER = {
    "lr_baseline": 0.2153,
    "cnn_clean_seed1": 0.0745,
    "cnn_clean_seed2": 0.0618,
    "cnn_augmented_seed1": 0.1074,
    "cnn_augmented_seed2": 0.0694,
}


def _spec() -> dict:
    return load_evaluation_spec(SETTINGS)


def test_there_are_exactly_the_approved_slices():
    slices = _spec()["tag_slices"]
    selected = {
        s["slice_id"]: {k: v for k, v in s.items() if k not in ("slice_id", "description")}
        for s in slices
    }

    assert len(slices) == len(SLICES) == 35
    assert selected == SLICES
    assert all(s["description"].strip() for s in slices)


def test_the_primary_endpoint_is_the_vcc_slice_under_clean():
    spec = _spec()

    assert spec["primary_slice"] == "vcc"
    # The parity gate and the wiring check read the first condition.
    assert spec["conditions"] == ["clean", "silence_trim"]


def test_the_wiring_check_has_the_approved_targets_and_tolerance():
    check = _spec()["wiring_check"]
    published = json.loads(G2_RECORD.read_text(encoding="utf-8"))

    assert check == {
        "slice_id": "la2019_nocodec",
        "condition": "clean",
        "max_abs_eer_difference": 0.05,
        "reference_eer": REFERENCE_EER,
    }
    assert set(REFERENCE_EER) == {c["candidate_id"] for c in published["candidates"]}


def test_no_setting_is_left_to_be_ignored():
    """The loader refuses unknown top-level and slice keys only, and writes the code's
    conventions whatever the file says."""

    spec = _spec()

    assert set(spec) == {
        "version", "declared_on", "metrics_version", "score_direction", "decision_rule",
        "conditions", "primary_slice", "clip_tags", "bootstrap", "dev_parity",
        "wiring_check", "candidates", "tag_slices",
    }
    assert spec["candidates"] == []
    assert set(spec["clip_tags"]) == {"sha256", "values"}
    assert spec["clip_tags"]["sha256"] == TAGS_SHA256
    assert spec["clip_tags"]["values"] == {
        "source": ["asvspoof", *VCC],
        "codec": CODECS,
        "vocoder": VOCODERS,
        "attack_id": [f"A{n:02d}" for n in range(7, 20)],
    }


def test_the_pipeline_settings_equal_phase_1():
    phase1 = load_evaluation_spec(CONFIGS / "evaluation_protocol.yaml")
    spec = _spec()

    for key in ("metrics_version", "score_direction", "decision_rule", "dev_parity"):
        assert spec[key] == phase1[key], key
    assert spec["bootstrap"] == {k: v for k, v in phase1["bootstrap"].items() if k != "note"}


def test_the_copied_files_are_the_ones_phase_1_froze():
    """Audio, preprocessing, mel and silence-trim settings come from these copies. They
    are compared with the published record, not with the top-level files, which may move."""

    frozen = json.loads(G2_RECORD.read_text(encoding="utf-8"))["config_hashes"]
    copies = sorted(p.name for p in PHASE2.iterdir() if p != SETTINGS)

    assert copies == ["cnn_study.yaml", "default.yaml", "robustness_spec.yaml"]
    for name in copies:
        assert hashlib.sha256((PHASE2 / name).read_bytes()).hexdigest() == frozen[name], name


def test_the_phase_1_settings_and_record_are_untouched():
    record = load_freeze_record(G2_RECORD)
    settings = (CONFIGS / "evaluation_protocol.yaml").read_bytes()

    assert record.schema_version == "evaluation-v1"
    assert record.config_hashes["evaluation_protocol.yaml"] == (
        hashlib.sha256(settings).hexdigest()
    )


def test_a_repeated_key_in_the_settings_is_refused(tmp_path: Path):
    repeated = tmp_path / "evaluation_protocol.yaml"
    repeated.write_text(SETTINGS.read_text(encoding="utf-8") + "\nprimary_slice: pooled\n")

    with pytest.raises(ValueError, match="duplicate key 'primary_slice'"):
        load_evaluation_spec(repeated)


# ---------------------------------------------------------------------------
# The commands, on a synthetic test set that has every declared value
# ---------------------------------------------------------------------------


def _test_set() -> tuple[list[dict], dict[str, ClipTags]]:
    """Each dataset has four speakers, each with both classes under every codec."""

    rows, tags = [], {}
    for source in ("asvspoof", *VCC):
        la = source == "asvspoof"
        vocoders = VOCODERS if la else VCC_VOCODERS
        attacks = [f"A{n:02d}" for n in range(7, 20)]
        fakes = 0
        for speaker_number in range(4):
            speaker = f"{source}_spk{speaker_number}"
            for codec_number, codec in enumerate(CODECS):
                for label in ("bonafide", "spoof"):
                    spoof = label == "spoof"
                    clip_id = f"{source}_{speaker_number}_{codec}_{label}"
                    attack = (attacks[fakes % len(attacks)] if la else "VC1") if spoof else None
                    vocoder = vocoders[fakes % len(vocoders)] if spoof else None
                    fakes += spoof
                    # 2019 text-to-speech has no source recording.
                    recording = None if la and spoof else f"{source}_rec{codec_number}"
                    rows.append({
                        **manifest_row(
                            clip_id, speaker_id=speaker, official_split="evaluation",
                            label=label, attack_id=attack,
                        ),
                        "source_id": recording,
                    })
                    tags[clip_id] = ClipTags(speaker, attack, source, codec, vocoder, recording)
    return rows, tags


class _Scorer:
    sample_rate_hz = 16000

    def __init__(self, threshold: float) -> None:
        self.threshold = threshold

    def score_waveform(self, waveform: np.ndarray) -> WaveformScore:
        return WaveformScore(clip_score=float(waveform.mean()), n_windows=1)


def _load_waveform(source, audio) -> np.ndarray:
    return np.frombuffer(source.read(), dtype=np.uint8).astype(np.float32) / 255


def test_the_committed_settings_go_from_freeze_to_reported(
    tmp_path: Path, artifacts_root: Path, monkeypatch, capsys  # noqa: F811
):
    """Changed here: the tags hash and the wiring targets, which belong to the real test
    set and models, and the number of resamples, to keep the test fast."""

    rows, tags = _test_set()
    settings = tmp_path / "phase2"
    shutil.copytree(PHASE2, settings)
    spec = _spec()
    spec["clip_tags"]["sha256"] = clip_tags_sha256(tags)
    spec["bootstrap"]["n_resamples"] = 50
    # The stand-in scorer separates the classes, so every EER is near zero.
    spec["wiring_check"]["reference_eer"] = dict.fromkeys(REFERENCE_EER, 0.01)
    (settings / "evaluation_protocol.yaml").write_text(yaml.safe_dump(spec, sort_keys=False))

    manifest_dir = helpers._catalog(tmp_path)
    (tmp_path / "audio").mkdir()
    everything = []
    development = [r for r in helpers._reserved()[0] if r["official_split"] != "evaluation"]
    for row in [*development, *rows]:
        data = row["clip_id"].encode()  # what the fixtures' checksums are of
        if row["official_split"] == "evaluation" and row["label"] == "spoof":
            data += b"\xff" * 400
            row = {**row, "checksum_sha256": hashlib.sha256(data).hexdigest()}
        path = tmp_path / "audio" / row["clip_id"]
        path.write_bytes(data)
        everything.append({**row, "local_path": str(path)})
    catalog = manifest_dir / "manifest.sqlite"
    mm.write_manifest_sqlite(everything, catalog, meta={"built": "test"})
    write_clip_tags(catalog, tags)

    bundles = [
        helpers._lr_bundle(artifacts_root) if name == "lr_baseline"
        else helpers._cnn_bundle(artifacts_root, name)
        for name in REFERENCE_EER
    ]
    monkeypatch.setattr(preprocessing, "load_waveform", _load_waveform)
    monkeypatch.setattr(
        eval_scoring,
        "load_scorers",
        lambda record, root, pre_config: {
            c.candidate_id: _Scorer(c.threshold) for c in record.candidates
        },
    )
    monkeypatch.setattr(
        eval_scoring,
        "dev_parity",
        lambda *a: {name: {"within_tolerance": True} for name in REFERENCE_EER},
    )

    def run(*args) -> dict:
        code = main([str(a) for a in args])
        out = json.loads(capsys.readouterr().out)
        assert code == 0, out
        return out

    record = tmp_path / "evaluation_freeze_df.json"
    common = SimpleNamespace(
        manifest=["--manifest-dir", manifest_dir],
        config=["--config", settings / "default.yaml"],
        spec=["--evaluation-config", settings / "evaluation_protocol.yaml"],
    )
    run(
        "eval-freeze", *common.manifest, *common.config, *common.spec, "--out", record,
        "--reservation-record", tmp_path / "dev_reservation_frozen.json",
        *(a for bundle in bundles for a in ("--bundle", bundle)),
    )
    stores = {p: tmp_path / f"{p}.db" for p in ("development", "evaluation")}
    for partition, store in stores.items():
        dev = ["--dev-store", stores["development"]] if partition == "evaluation" else []
        run(
            "eval-score", *common.manifest, *common.config, "--freeze-record", record,
            "--partition", partition, "--store", store, *dev,
        )
    out = run(
        "eval-report", *common.manifest, *common.spec, "--freeze-record", record,
        "--store", stores["evaluation"], "--dev-store", stores["development"],
        "--out-dir", tmp_path / "report", "--bootstrap",
    )

    assert out["state"] == "REPORTED", out
    report = json.loads((tmp_path / "report" / "evaluation_report.json").read_text())
    assert report["primary_slice"] == "vcc"
    assert len(report["results"]) == len(REFERENCE_EER) * 2
    for result in report["results"]:
        by_id = {s["slice_id"]: s for s in result["slices"]}
        assert list(by_id) == [s["slice_id"] for s in spec["tag_slices"]]
        assert all(s["metrics"]["n_bonafide"] and s["metrics"]["n_spoof"] for s in by_id.values())
        assert by_id["vcc"]["bootstrap_ci_source_recording"] is not None


def test_a_wiring_slice_that_reaches_into_the_primary_slice_is_refused(tmp_path: Path):
    rows, tags = _test_set()
    spec = _spec()
    record = SimpleNamespace(
        primary_slice=spec["primary_slice"],
        conditions=spec["conditions"],
        candidates=[SimpleNamespace(candidate_id=name) for name in REFERENCE_EER],
        slices=[
            SimpleNamespace(
                slice_id=s["slice_id"],
                partition="evaluation",
                clip_filter={
                    k: v for k, v in s.items() if k not in ("slice_id", "description")
                },
            )
            for s in spec["tag_slices"]
        ],
    )

    assert load_wiring_check(spec, record, rows, tags).slice_id == "la2019_nocodec"

    spec["wiring_check"]["slice_id"] = "codec_nocodec"  # holds VCC clips too
    with pytest.raises(FreezeMismatchError, match="shares"):
        load_wiring_check(spec, record, rows, tags)


# ---------------------------------------------------------------------------
# The host runbook
# ---------------------------------------------------------------------------

# The full commands, so that a wrong, missing or default path is caught. Every path a command
# writes or reads is given: the defaults are shared Phase 1 paths.
_TEXT_FILES = """--settings configs/df/manifest.yaml
  --metadata $DF_KEYS/keys/DF/CM/trial_metadata.txt
  --source-map $DF_MAPS/ASVspoof2021_DF_VCTK_MetaInfo.tsv
  --source-map $DF_MAPS/ASVspoof2021_DF_VCC_MetaInfo.tsv"""
_MANIFEST = "--manifest-dir $RUN/artifacts/df_manifest"
_SPEC = "--evaluation-config configs/phase2/evaluation_protocol.yaml"
_RECORD = "reports/evaluation_freeze_df.json"
_DEV = "$RUN/stores/predictions_dev_df.db"
_DF = "$RUN/stores/predictions_df.db"
_SCORE = f"eval-score {_MANIFEST} --config configs/phase2/default.yaml --freeze-record {_RECORD}"
_BUNDLES = " ".join(f"--bundle $RUN/artifacts/{name}" for name in REFERENCE_EER)
RUNBOOK_COMMANDS = [
    f"build-df-manifest --metadata-only {_TEXT_FILES}",
    f"""build-df-manifest {_TEXT_FILES} --audio-dir $DF_AUDIO
      --la-manifest-dir $RUN/artifacts/la_manifest
      --reservation reports/dev_reservation_frozen.json
      --out-dir $RUN/artifacts/df_manifest""",
    f"""eval-freeze {_MANIFEST} --config configs/phase2/default.yaml {_SPEC}
      --reservation-record reports/dev_reservation_frozen.json
      --expect-candidates reports/evaluation_freeze_g2.json {_BUNDLES} --out {_RECORD}""",
    f"{_SCORE} --partition development --store {_DEV} --workers 30",
    f"{_SCORE} --partition evaluation --store {_DF} --dev-store {_DEV} --workers 30",
    f"""eval-report {_MANIFEST} {_SPEC} --freeze-record {_RECORD} --store {_DF}
      --dev-store {_DEV} --out-dir $RUN/report --bootstrap --workers 10""",
]


def _runbook_commands() -> list[list[str]]:
    text = Path("docs/reproduction.md").read_text(encoding="utf-8")
    section = text.split("\n## 13. ", 1)[1].split("\n## ", 1)[0]
    commands = []
    for block in re.findall(r"^```bash\n(.*?)^```", section, flags=re.M | re.S):
        for line in block.replace("\\\n", " ").splitlines():
            if "voice-detector " in line:
                words = shlex.split(line.split("voice-detector ", 1)[1])
                commands.append(words[: words.index("|")] if "|" in words else words)
    return commands


def test_the_runbook_has_exactly_these_commands_and_they_parse():
    commands = _runbook_commands()
    parser = build_parser()

    assert commands == [shlex.split(command) for command in RUNBOOK_COMMANDS]
    for command in commands:
        parser.parse_args(command)


def test_the_protocol_counts_every_slice():
    """The owner compares the freeze's preflight counts with this table."""

    text = Path("docs/df-transfer-protocol.md").read_text(encoding="utf-8")
    table = text.split("### Counts, computed", 1)[1].split("\n### ", 1)[0]
    rows = re.findall(r"^\| `(\w+)` \| ([\d,]+) \| ([\d,]+) \|", table, flags=re.M)

    assert [name for name, _, _ in rows] == [s["slice_id"] for s in _spec()["tag_slices"]]
    assert sum(int(n.replace(",", "")) for _, *counts in rows for n in counts) == 3_665_950
