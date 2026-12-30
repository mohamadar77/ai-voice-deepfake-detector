"""The checks before the one-way evaluation steps, run through the real commands.

A synthetic combined manifest: the reserved training and development rows, and an
evaluation partition made of three small datasets with clip tags. Scorers, the audio
decoder and the codec are stand-ins, so no torch, librosa or soundfile is needed.
"""

from __future__ import annotations

import ast
import dataclasses
import hashlib
import json
import os
import shutil
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import test_eval_cli as helpers
import yaml
from conftest import manifest_row
from test_eval_cli import artifacts_root, clean_code  # noqa: F401 - fixtures

from voice_detector import augmentation, eval_preflight, eval_report, eval_scoring, preprocessing
from voice_detector import manifest as mm
from voice_detector.cli import _has_an_interval, main
from voice_detector.eval_scoring import describe_bundle
from voice_detector.evaluation import (
    CandidateDeclaration,
    hash_directory,
    load_freeze_record,
    save_freeze_record,
)
from voice_detector.prediction_store import completed_pairs, get_metadata
from voice_detector.scoring import WaveformScore
from voice_detector.tags import ClipTags, clip_tags_sha256, write_clip_tags

SOURCES = ("asvspoof", "vcc2018", "vcc2020")
CLIP = "vcc2018_01"  # a fake clip of the primary slice


def _evaluation_clips() -> tuple[list[dict], dict[str, ClipTags]]:
    """Four speakers per dataset; every speaker has both classes in both its codecs."""

    rows, tags = [], {}
    for source in SOURCES:
        la = source == "asvspoof"
        for i in range(32):
            spoof = i % 2 == 1
            clip_id = f"{source}_{i:02d}"
            attack = ("A07" if i % 4 == 1 else "A16") if spoof else None
            recording = None if la and spoof else f"{source}_rec{i // 4}"
            speaker = f"{source}_spk{i // 8}"
            rows.append({
                **manifest_row(
                    clip_id, speaker_id=speaker, official_split="evaluation",
                    label="spoof" if spoof else "bonafide", attack_id=attack,
                ),
                "source_id": recording,
            })
            codec = "nocodec" if i % 8 < 4 else ("ogg" if la else "mp3")
            vocoder = ("traditional" if la else "neural") if spoof else None
            tags[clip_id] = ClipTags(speaker, attack, source, codec, vocoder, recording)
    return rows, tags


def _spec(tags: dict[str, ClipTags]) -> dict:
    return {
        "version": "evaluation-v2",
        "metrics_version": "metrics-v1",
        "score_direction": "higher_more_spoof",
        "decision_rule": "spoof if score >= threshold, compared in float64",
        "conditions": ["clean", "codec_opus_24k"],
        "primary_slice": "vcc",
        "clip_tags": {
            "sha256": clip_tags_sha256(tags),
            "values": {
                **{
                    field: sorted({getattr(t, field) for t in tags.values()} - {None})
                    for field in ("source", "codec", "vocoder")
                },
                "attack_id": ["A07", "A16", "A19"],
            },
        },
        "tag_slices": [
            {"slice_id": "vcc", "where": {"source": ["vcc2018", "vcc2020"]}},
            {"slice_id": "pooled"},
            {
                "slice_id": "la2019_nocodec",
                "where": {"source": ["asvspoof"], "codec": ["nocodec"]},
            },
            {"slice_id": "neural", "spoof_where": {"vocoder": ["neural"]}},
            {"slice_id": "la2019_unseen", "where": {"source": ["asvspoof"]}, "attack_ids": ["A07"]},
        ],
        "bootstrap": {
            "confidence_level": 0.95, "n_resamples": 200, "seed": 20261015,
            "resampling_unit": "speaker_id", "method": "percentile",
        },
        "dev_parity": {
            "roc_auc_abs_tolerance": 1.0e-5, "eer_abs_tolerance": 1.0e-4,
            "max_abs_confusion_delta_total": 2,
        },
        "wiring_check": {
            "slice_id": "la2019_nocodec", "condition": "clean",
            "max_abs_eer_difference": 0.05, "reference_eer": {"lr_baseline": 0.01},
        },
    }


class _Scorer:
    sample_rate_hz = 16000

    def __init__(self, threshold: float) -> None:
        self.threshold = threshold

    def score_waveform(self, waveform: np.ndarray) -> WaveformScore:
        return WaveformScore(clip_score=float(waveform.mean()), n_windows=1)


def _load_waveform(source, audio) -> np.ndarray:
    return np.frombuffer(source.read(), dtype=np.uint8).astype(np.float32) / 255


@pytest.fixture
def run(tmp_path: Path, artifacts_root: Path, monkeypatch, capsys):  # noqa: F811
    """The commands on a tag-slice test set; ``build`` writes it, changed if asked."""

    configs = tmp_path / "phase2"
    configs.mkdir()
    shutil.copy(helpers.PROJECT_CONFIG, configs)
    shutil.copy(helpers.PROJECT_CONFIG.parent / "robustness_spec.yaml", configs)
    manifest_dir = helpers._catalog(tmp_path)
    (tmp_path / "audio").mkdir()
    lr_bundle = helpers._lr_bundle(artifacts_root)
    record = tmp_path / "df.json"
    settings = configs / "evaluation_protocol.yaml"
    catalog = manifest_dir / "manifest.sqlite"

    monkeypatch.setattr(preprocessing, "load_waveform", _load_waveform)
    monkeypatch.setattr(
        eval_scoring,
        "load_scorers",
        lambda rec, root, pre_config: {
            c.candidate_id: _Scorer(c.threshold) for c in rec.candidates
        },
    )
    monkeypatch.setattr(
        eval_scoring, "dev_parity", lambda *a: {"lr_baseline": {"within_tolerance": True}}
    )
    monkeypatch.setattr("voice_detector.cli._check_codec_tooling", lambda: "ffmpeg 1")
    monkeypatch.setattr(
        augmentation,
        "codec_transform",
        lambda w, **k: SimpleNamespace(waveform=w / 2, samples_delta=0),
    )

    def build(rows=None, tags=None, spec=None, with_tags=True) -> None:
        clips, good = _evaluation_clips()
        clips = clips if rows is None else rows
        tags = good if tags is None else tags
        kept = [r for r in helpers._reserved()[0] if r["official_split"] != "evaluation"]
        everything = []
        for row in [*kept, *clips]:
            data = row["clip_id"].encode()  # what the fixtures' checksums are of
            if row["official_split"] == "evaluation" and row["label"] == "spoof":
                data += b"\xff" * 400  # louder, so the stand-in scorer separates the classes
                row = {**row, "checksum_sha256": hashlib.sha256(data).hexdigest()}
            path = tmp_path / "audio" / row["clip_id"]
            path.write_bytes(data)
            everything.append({**row, "local_path": str(path)})
        mm.write_manifest_sqlite(everything, catalog, meta={"built": "test"})
        if with_tags:
            write_clip_tags(catalog, tags)
        settings.write_text(yaml.safe_dump(spec or _spec(tags)))

    def call(*args) -> tuple[int, dict]:
        code = main([str(a) for a in args])
        return code, json.loads(capsys.readouterr().out)

    common = ["--manifest-dir", manifest_dir, "--config", configs / "default.yaml"]

    def freeze(*extra, bundles=None):
        return call(
            "eval-freeze", *common, "--evaluation-config", settings, "--out", record,
            "--reservation-record", tmp_path / "dev_reservation_frozen.json",
            *(a for b in bundles or [lr_bundle] for a in ("--bundle", b)), *extra,
        )

    def files() -> dict[str, str]:
        """Every file in the test folder, to show that a refusal wrote nothing."""

        return {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in tmp_path.rglob("*") if p.is_file()
        }

    def score(partition: str, *extra):
        dev = ["--dev-store", tmp_path / "development.db"] if partition == "evaluation" else []
        return call(
            "eval-score", *common, "--freeze-record", record, "--partition", partition,
            "--store", tmp_path / f"{partition}.db", *dev, *extra,
        )

    def report(*extra, partition="evaluation", inputs=True, out=tmp_path / "report"):
        given = ["--manifest-dir", manifest_dir, "--evaluation-config", settings] if inputs else []
        dev = ["--dev-store", tmp_path / "development.db"] if partition == "evaluation" else []
        return call(
            "eval-report", "--freeze-record", record, "--store", tmp_path / f"{partition}.db",
            "--out-dir", out, "--bootstrap", *dev, *given, *extra,
        )

    return SimpleNamespace(
        build=build, freeze=freeze, score=score, report=report, call=call, files=files,
        common=common, record=record, tmp=tmp_path, manifest_dir=manifest_dir, catalog=catalog,
        settings=settings, root=artifacts_root, lr_bundle=lr_bundle,
    )


def _refused(run, reason: str, command) -> dict:
    """``command`` exits 1 with ``reason`` and creates or changes no file."""

    before = run.files()
    code, out = command()
    assert (code, out["reason"]) == (1, reason), out
    assert run.files() == before
    return out


def _changed(tags, clip_id, **fields):
    return {**tags, clip_id: dataclasses.replace(tags[clip_id], **fields)}


def _without(tags, clip_id):
    return {k: v for k, v in tags.items() if k != clip_id}


def _freeze_modes():
    return pytest.mark.parametrize("extra", [(), ("--dry-run",)], ids=["freeze", "dry-run"])


# eval-freeze -----------------------------------------------------------------------------


@_freeze_modes()
def test_a_good_test_set_passes_and_prints_its_counts(run, extra):
    run.build()

    code, out = run.freeze(*extra)

    assert code == 0, out
    assert run.record.exists() is (not extra)
    slices = out["preflight"]["slices"]
    assert slices["vcc"] == {
        "n_bonafide": 32, "n_spoof": 32, "n_speakers": 8, "one_class_speaker_draws": 0,
        "n_source_recordings": 16, "one_class_recording_draws": 0,
        "n_clips_without_source_recording": 0,
    }
    # 2019 LA fakes link to no recording, so there are no recording draws.
    assert slices["pooled"]["n_clips_without_source_recording"] == 16
    assert slices["pooled"]["one_class_recording_draws"] is None
    assert (slices["neural"]["n_bonafide"], slices["neural"]["n_spoof"]) == (48, 32)
    assert slices["la2019_unseen"]["n_spoof"] == 8
    assert out["preflight"]["wiring_check"] == _spec(_evaluation_clips()[1])["wiring_check"]


def test_a_primary_slice_without_any_recording_needs_only_speaker_draws(run):
    rows, tags = _evaluation_clips()
    for row in rows:
        row["source_id"] = None
    tags = {k: dataclasses.replace(v, source_recording=None) for k, v in tags.items()}
    run.build(rows=rows, tags=tags)

    code, out = run.freeze()

    assert code == 0, out
    assert out["preflight"]["slices"]["vcc"]["one_class_recording_draws"] is None


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        pytest.param(
            lambda rows, tags, spec: {"with_tags": False}, "tags_not_found", id="no-table"
        ),
        pytest.param(
            lambda rows, tags, spec: spec["clip_tags"].update(sha256="a" * 64),
            "clip_tags_mismatch", id="hash",
        ),
        pytest.param(
            lambda rows, tags, spec: {"tags": _without(tags, CLIP)},
            "clip_tags_incomplete", id="untagged-clip",
        ),
        pytest.param(
            lambda rows, tags, spec: {"tags": {**tags, "ghost": tags[CLIP]}},
            "clip_tags_incomplete", id="tag-without-clip",
        ),
        pytest.param(
            lambda rows, tags, spec: {"tags": _changed(tags, CLIP, speaker_id="x")},
            "clip_tags_disagree", id="speaker",
        ),
        pytest.param(
            lambda rows, tags, spec: {"tags": _changed(tags, CLIP, attack_id="A19")},
            "clip_tags_disagree", id="attack",
        ),
        pytest.param(
            lambda rows, tags, spec: {"tags": _changed(tags, CLIP, source_recording="x")},
            "clip_tags_disagree", id="recording",
        ),
        pytest.param(
            lambda rows, tags, spec: spec["clip_tags"]["values"]["codec"].remove("mp3")
            or spec["tag_slices"][2]["where"].update(codec=["nocodec"]),
            "tag_values_undeclared", id="value-only-in-tags",
        ),
        pytest.param(
            lambda rows, tags, spec: spec["clip_tags"]["values"]["source"].append("vcc2O20")
            or spec["tag_slices"][0]["where"]["source"].append("vcc2O20"),
            "tag_values_undeclared", id="value-only-in-settings",
        ),
        pytest.param(
            lambda rows, tags, spec: spec["clip_tags"]["values"].update(vocoder=["neural"]),
            "tag_values_undeclared", id="vocoder-only-in-tags",
        ),
        pytest.param(
            lambda rows, tags, spec: spec["clip_tags"]["values"]["vocoder"].append("nueral"),
            "tag_values_undeclared", id="vocoder-only-in-settings",
        ),
        pytest.param(
            lambda rows, tags, spec: spec["tag_slices"][2]["where"].update(
                codec=["nocodec", "mp3"]
            ),
            "slice_value_unmatched", id="where",
        ),
        pytest.param(
            lambda rows, tags, spec: spec["tag_slices"][3].update(
                where={"source": ["vcc2018"]},
                spoof_where={"vocoder": ["neural", "traditional"]},
            ),
            "slice_value_unmatched", id="spoof-where",
        ),
        pytest.param(
            lambda rows, tags, spec: spec["tag_slices"][4].update(attack_ids=["A07", "A19"]),
            "slice_value_unmatched", id="attack-ids",
        ),
    ],
)
@_freeze_modes()
def test_a_broken_test_set_is_not_frozen(run, change, reason, extra):
    rows, tags = _evaluation_clips()
    spec = _spec(tags)
    over = change(rows, tags, spec) or {}
    if "tags" in over:
        spec["clip_tags"]["sha256"] = clip_tags_sha256(over["tags"])
    run.build(spec=spec, **over)

    _refused(run, reason, lambda: run.freeze(*extra))


def test_a_wrong_tags_hash_is_shown_in_full(run):
    tags = _evaluation_clips()[1]
    spec = _spec(tags)
    spec["clip_tags"]["sha256"] = "a" * 64
    run.build(spec=spec)

    out = _refused(run, "clip_tags_mismatch", run.freeze)

    assert "a" * 64 in out["detail"] and clip_tags_sha256(tags) in out["detail"]


def _relabel(rows, tags, keep):
    """Turn the spoof clips that ``keep`` rejects into bona fide ones."""

    for row in rows:
        clip_id = row["clip_id"]
        if row["label"] == "spoof" and not keep(row):
            row.update(label="bonafide", attack_id=None)
            tags[clip_id] = dataclasses.replace(tags[clip_id], attack_id=None, vocoder=None)


def _only_fakes_of_vcc(rows, tags):
    """No fake left in the 2019 no-codec clips."""

    _relabel(rows, tags, lambda row: not row["clip_id"].startswith("asvspoof"))


def _no_real_la(rows, tags):
    for row in [r for r in rows if r["clip_id"].startswith("asvspoof") and r["label"] != "spoof"]:
        rows.remove(row)
        del tags[row["clip_id"]]


def _one_speaker_has_the_fakes(rows, tags):
    """One of eight VCC speakers has all the fakes: many draws miss that speaker."""

    _relabel(
        rows, tags,
        lambda row: row["speaker_id"] == "vcc2018_spk0" or row["clip_id"].startswith("asvspoof"),
    )


def _regroup(rows, tags, groups):
    """Give the VCC clips new speakers and recordings; ``groups(i, is_fake)``."""

    for i, row in enumerate(r for r in rows if not r["clip_id"].startswith("asvspoof")):
        speaker, recording = groups(i, row["label"] == "spoof")
        row.update(speaker_id=speaker, source_id=recording)
        tags[row["clip_id"]] = dataclasses.replace(
            tags[row["clip_id"]], speaker_id=speaker, source_recording=recording
        )


def _one_vcc_speaker(rows, tags):
    _regroup(rows, tags, lambda i, fake: ("one", f"rec{i // 2}"))


def _partly_linked(rows, tags):
    next(r for r in rows if r["clip_id"] == CLIP)["source_id"] = None
    tags[CLIP] = dataclasses.replace(tags[CLIP], source_recording=None)


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (_only_fakes_of_vcc, "slice_one_class"),
        (_no_real_la, "slice_one_class"),
        (_one_speaker_has_the_fakes, "primary_slice_degenerate"),
        (_one_vcc_speaker, "primary_slice_degenerate"),
        (_partly_linked, "primary_slice_degenerate"),
    ],
)
@_freeze_modes()
def test_a_slice_that_cannot_be_reported_is_not_frozen(run, change, reason, extra):
    rows, tags = _evaluation_clips()
    change(rows, tags)
    run.build(rows=rows, tags=tags)

    _refused(run, reason, lambda: run.freeze(*extra))


@pytest.mark.parametrize("lumped", ["fake", "real"])
@pytest.mark.parametrize("grouping", ["speaker", "recording"])
def test_one_class_draws_of_either_grouping_are_not_frozen(run, grouping, lumped):
    """All VCC clips of one class come from one group, so many draws miss that class."""

    def groups(i, fake):
        one, many = "one" if fake == (lumped == "fake") else f"other_{i % 7}", f"many_{i // 2}"
        return (one, many) if grouping == "speaker" else (many, one)

    rows, tags = _evaluation_clips()
    _regroup(rows, tags, groups)
    run.build(rows=rows, tags=tags)

    out = _refused(run, "primary_slice_degenerate", run.freeze)

    other = "recording" if grouping == "speaker" else "speaker"
    assert f"'one_class_{other}_draws': 0" in out["detail"]


def test_the_freeze_counts_the_draws_the_report_makes(run):
    """2019 fakes from one speaker and one recording: many draws of those slices miss."""

    rows, tags = _evaluation_clips()
    _relabel(
        rows, tags,
        lambda row: not row["clip_id"].startswith("asvspoof") or row["speaker_id"].endswith("spk0"),
    )
    for row in rows:  # link every 2019 clip, so that its slices have recording draws
        if row["source_id"] is None:
            clip_id = row["clip_id"]
            row["source_id"] = "la_fakes" if row["label"] == "spoof" else clip_id
            tags[clip_id] = dataclasses.replace(tags[clip_id], source_recording=row["source_id"])
    run.build(rows=rows, tags=tags)
    code, out = run.freeze()
    assert code == 0, out
    counts = out["preflight"]["slices"]
    for partition in ("development", "evaluation"):
        assert run.score(partition)[0] == 0
    assert run.report()[0] == 0

    reported = json.loads(_report_path(run).read_text())["results"][0]["slices"]

    assert {entry["slice_id"] for entry in reported} == set(counts)
    for entry in reported:
        expected = counts[entry["slice_id"]]
        for key, draws in (
            ("bootstrap_ci", "one_class_speaker_draws"),
            ("bootstrap_ci_source_recording", "one_class_recording_draws"),
        ):
            assert entry[key]["n_valid_resamples"] == 200 - expected[draws], entry["slice_id"]
    for draws in ("one_class_speaker_draws", "one_class_recording_draws"):
        assert sum(c[draws] > 0 for c in counts.values()) >= 2, counts


# Settings without tag slices ---------------------------------------------------------------


def _older_spec() -> dict:
    spec = yaml.safe_load(helpers.EVALUATION_CONFIG.read_text())
    return {**spec, "conditions": ["clean"]}  # silence_trim needs librosa


@_freeze_modes()
def test_older_settings_are_not_frozen_on_a_tagged_test_set(run, extra):
    run.build(spec=_older_spec())

    _refused(run, "clip_tags_unused", lambda: run.freeze(*extra))


def test_an_older_record_is_not_run_on_a_tagged_test_set(run):
    """As frozen by code that did not look for tags."""

    run.build(spec=_older_spec(), with_tags=False)
    assert run.freeze()[0] == 0
    write_clip_tags(run.catalog, _evaluation_clips()[1])

    _refused(run, "clip_tags_unused", lambda: run.score("development"))
    _refused(run, "clip_tags_unused", lambda: run.report(partition="development"))
    _refused(
        run, "clip_tags_unused",
        lambda: run.report(
            "--manifest-dir", run.manifest_dir, partition="development", inputs=False
        ),
    )


@_freeze_modes()
def test_older_settings_with_a_wiring_check_are_not_frozen(run, extra):
    spec = {**_older_spec(), "wiring_check": _spec(_evaluation_clips()[1])["wiring_check"]}
    run.build(spec=spec, with_tags=False)

    out = _refused(run, "settings_invalid", lambda: run.freeze(*extra))

    assert "tag_slices" in out["detail"]


# --expect-candidates -----------------------------------------------------------------------


def _published(run, *bundles) -> Path:
    """A freeze record that already holds these bundles."""

    published = load_freeze_record(Path("reports/evaluation_freeze_g2.json"))
    declared = []
    for bundle in bundles:
        d = describe_bundle(bundle)
        declared.append(CandidateDeclaration(
            d.candidate_id, d.model_family, hash_directory(bundle), d.threshold, d.seed,
            d.run_label, d.aggregation_rule,
        ))
    record = dataclasses.replace(published, candidates=declared)
    return save_freeze_record(record, run.tmp / "published.json")


def _bare_cnn(run, name="cnn_clean_seed2") -> Path:
    """A CNN bundle that names no training data, as the four published ones do."""

    return helpers._cnn_bundle(
        run.root, name, reservation_record_sha256=None, manifest_hash=None
    )


@_freeze_modes()
def test_a_published_bundle_is_accepted_only_through_its_record(run, extra):
    cnn = _bare_cnn(run)
    published = _published(run, run.lr_bundle, cnn)
    run.build(spec=_wiring(reference_eer={"lr_baseline": 0.01, "cnn_clean_seed2": 0.01}))
    both = [run.lr_bundle, cnn]

    _refused(run, "bundle_without_provenance", lambda: run.freeze(*extra, bundles=both))
    code, out = run.freeze("--expect-candidates", published, *extra, bundles=both)

    assert code == 0, out
    assert out["expected_candidates"] == {
        "record": str(published),
        "sha256": hashlib.sha256(published.read_bytes()).hexdigest(),
    }


def _edit(published: Path, field: str, value) -> None:
    raw = json.loads(published.read_text())
    raw["candidates"][0][field] = value
    published.write_text(json.dumps(raw))


@pytest.mark.parametrize(
    "case", ["missing", "extra", "renamed", "threshold", "seed", "run_label", "bundle_hash"]
)
@_freeze_modes()
def test_other_candidates_than_the_expected_ones_are_refused(run, case, extra):
    cnn = _bare_cnn(run)
    published = _published(run, run.lr_bundle, cnn)
    bundles = [run.lr_bundle, cnn]
    named = "lr_baseline"
    if case == "missing":
        bundles, named = [run.lr_bundle], "cnn_clean_seed2"
    elif case == "extra":
        bundles.append(helpers._cnn_bundle(run.root, "cnn_clean_seed1"))  # with provenance
        named = "cnn_clean_seed1"
    elif case == "renamed":  # the same bytes under another name
        bundles = [run.lr_bundle, shutil.copytree(cnn, run.root / "cnn_clean_seed1")]
        record = json.loads((bundles[1] / "cnn_run_record.json").read_text())
        assert hash_directory(bundles[1]) == hash_directory(cnn), record
        named = "not expected ['cnn_clean_seed1']"
    else:
        other = {"threshold": 123.0, "seed": 123, "run_label": "other", "bundle_hash": "0" * 64}
        _edit(published, case, other[case])
        named = "changed"
    run.build()

    out = _refused(
        run, "candidates_mismatch",
        lambda: run.freeze("--expect-candidates", published, *extra, bundles=bundles),
    )

    assert named in out["detail"]


@pytest.mark.parametrize("content", [None, "{", "[]", "{}"], ids=["absent", "cut", "list", "empty"])
@_freeze_modes()
def test_an_unreadable_expected_record_is_refused(run, content, extra):
    path = run.tmp / "published.json"
    if content is not None:
        path.write_text(content)
    run.build()

    _refused(
        run, "expected_record_invalid",
        lambda: run.freeze("--expect-candidates", path, *extra),
    )


# eval-score and eval-report ----------------------------------------------------------------


def _state(run) -> str:
    return load_freeze_record(run.record, allow_tag_slices=True).state


def _frozen(run, **build) -> None:
    run.build(**build)
    code, out = run.freeze()
    assert code == 0, out


def _scored(run) -> None:
    _frozen(run)
    for partition in ("development", "evaluation"):
        code, out = run.score(partition)
        assert code == 0, out


def _report_path(run) -> Path:
    return run.tmp / "report" / "evaluation_report.json"


def test_a_tag_slice_test_set_goes_from_freeze_to_reported(run):
    _scored(run)

    code, out = run.report()

    assert (code, out["state"]) == (0, "REPORTED"), out
    report = json.loads(_report_path(run).read_text())
    first = report["results"][0]["slices"][0]
    assert first["slice_id"] == report["primary_slice"] == "vcc"
    assert (first["metrics"]["n_bonafide"], first["metrics"]["n_spoof"]) == (32, 32)
    assert first["bootstrap_ci"]["n_valid_resamples"] == 200
    assert first["bootstrap_ci_source_recording"]["n_valid_resamples"] == 200
    assert not _report_path(run).with_suffix(".tmp").exists()


@pytest.mark.parametrize("partition", ["development", "evaluation"])
@pytest.mark.parametrize("case", ["tags_not_found", "clip_tags_mismatch"])
def test_scoring_refuses_other_tags_before_it_makes_a_store(run, partition, case):
    _frozen(run)
    if case == "tags_not_found":
        with sqlite3.connect(run.catalog) as conn:
            conn.execute("DROP TABLE clip_tags")
    else:
        write_clip_tags(run.catalog, _changed(_evaluation_clips()[1], CLIP, codec="ogg"))

    _refused(run, case, lambda: run.score(partition))


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (_only_fakes_of_vcc, "slice_one_class"),
        (_one_vcc_speaker, "primary_slice_degenerate"),
        (lambda rows, tags: tags.pop(CLIP), "clip_tags_incomplete"),
        (lambda rows, tags: tags.update(_changed(tags, CLIP, speaker_id="x")),
         "clip_tags_disagree"),
    ],
    ids=["one-class", "degenerate", "incomplete", "disagree"],
)
def test_a_record_frozen_without_these_checks_is_refused(run, change, reason):
    """Step 2a's code could freeze a test set that nobody had compared with its tags."""

    rows, tags = _evaluation_clips()
    change(rows, tags)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(eval_preflight, "check_tags", lambda *a: None)
        patch.setattr(eval_preflight, "check_declared_values", lambda *a: None)
        patch.setattr(eval_preflight, "check_slices", lambda *a: {})
        patch.setattr(eval_preflight, "load_wiring_check", lambda *a: None)
        _frozen(run, rows=rows, tags=tags)

    _refused(run, reason, lambda: run.score("development"))
    _refused(run, reason, lambda: run.score("evaluation"))
    _refused(run, reason, run.report)


def test_a_misspelt_value_added_to_a_frozen_record_is_refused(run):
    _frozen(run)
    raw = json.loads(run.record.read_text())
    raw["slices"][0]["clip_filter"]["where"]["source"].append("vcc2O20")
    run.record.write_text(json.dumps(raw))

    _refused(run, "slice_value_unmatched", lambda: run.score("development"))
    _refused(run, "slice_value_unmatched", run.report)


@pytest.mark.parametrize(
    "given",
    [(), ("--manifest-dir",), ("--evaluation-config",)],
    ids=["neither", "manifest-only", "settings-only"],
)
def test_a_report_on_a_tag_slice_record_needs_both_inputs(run, given):
    _scored(run)
    values = {"--manifest-dir": run.manifest_dir, "--evaluation-config": run.settings}
    extra = [x for option in given for x in (option, values[option])]

    _refused(run, "tag_inputs_required", lambda: run.report(*extra, inputs=False))


def test_a_record_that_is_not_text_is_an_invalid_record(run):
    """The decode error has a ``reason`` of its own, which is not one of ours."""

    run.build()
    run.record.write_bytes(b"\xff\xfe")

    _refused(run, "record_invalid", lambda: run.score("development"))
    _refused(run, "record_invalid", run.report)


def _append(path: Path) -> None:
    path.write_text(path.read_text() + "# changed\n")


def _sql(path: Path, statement: str) -> None:
    with sqlite3.connect(path) as conn:
        conn.execute(statement)


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (lambda run: _append(run.settings), "config_hash_mismatch"),
        (
            lambda run: _sql(run.catalog, "UPDATE clips SET duration_seconds = 9"),
            "analysis_fields_mismatch",
        ),
        (
            lambda run: _sql(
                run.catalog, "UPDATE clips SET checksum_sha256 = '" + "0" * 64 + "'"
            ),
            "manifest_hash_mismatch",
        ),
        (
            lambda run: write_clip_tags(
                run.catalog, _changed(_evaluation_clips()[1], CLIP, codec="ogg")
            ),
            "clip_tags_mismatch",
        ),
        (lambda run: _sql(run.catalog, "DROP TABLE clip_tags"), "tags_not_found"),
        (lambda run: run.catalog.unlink(), "catalog_not_found"),
        (
            lambda run: _sql(
                run.tmp / "evaluation.db",
                f"UPDATE predictions SET speaker_id = 'x' WHERE clip_id = '{CLIP}'",
            ),
            "clip_tags_disagree",
        ),
    ],
    ids=["settings", "analysis", "manifest", "tags", "no-tags", "no-catalog", "store"],
)
def test_a_report_on_changed_inputs_leaves_the_record_frozen(run, change, reason):
    _scored(run)
    change(run)

    _refused(run, reason, run.report)

    assert _state(run) == "FROZEN"


@pytest.mark.parametrize(
    "statement",
    [
        "DELETE FROM predictions WHERE clip_id LIKE 'vcc2020%'",
        f"DELETE FROM predictions WHERE clip_id = '{CLIP}'",
        f"UPDATE predictions SET label = 'bonafide' WHERE clip_id = '{CLIP}'",
        f"UPDATE predictions SET official_split = 'development' WHERE clip_id = '{CLIP}'",
        f"UPDATE predictions SET condition = condition || '_x' WHERE clip_id = '{CLIP}'",
        f"UPDATE predictions SET candidate_id = 'other' WHERE clip_id = '{CLIP}'",
    ],
    ids=["a-dataset", "a-clip", "label", "partition", "condition", "candidate"],
)
def test_a_store_without_every_evaluation_clip_is_not_reported(run, statement):
    """The same number of clips for every pair, so only the manifest shows the gap."""

    _scored(run)
    _sql(run.tmp / "evaluation.db", statement)

    _refused(run, "store_clips_mismatch", run.report)

    assert _state(run) == "FROZEN"


@pytest.mark.parametrize("blocker", ["file", "folder", "read-only"])
def test_an_unusable_out_dir_is_found_before_the_record_is_scored(run, blocker):
    _scored(run)
    out = run.tmp / "report"
    if blocker == "file":
        out.write_text("in the way")
    elif blocker == "folder":
        (out / "evaluation_report.tmp").mkdir(parents=True)
    else:
        if os.geteuid() == 0:
            pytest.skip("root can write to a read-only folder")
        out.mkdir(mode=0o500)

    _refused(run, "out_dir_unwritable", run.report)

    assert _state(run) == "FROZEN"


def test_a_report_refuses_settings_under_another_name(run):
    _scored(run)
    other = run.settings.with_name("copy.yaml")
    shutil.copy(run.settings, other)

    _refused(
        run, "settings_not_pinned",
        lambda: run.report(
            "--manifest-dir", run.manifest_dir, "--evaluation-config", other, inputs=False
        ),
    )


def test_a_missing_record_is_not_reported_as_a_missing_catalog(run):
    run.build()

    with pytest.raises(FileNotFoundError, match="df.json"):
        run.report()


def test_an_older_record_is_checked_against_the_inputs_it_is_given(run):
    run.build(spec=_older_spec(), with_tags=False)
    assert run.freeze()[0] == 0
    run.score("development")
    _sql(run.catalog, "UPDATE clips SET duration_seconds = 9")

    _refused(
        run, "analysis_fields_mismatch", lambda: run.report(partition="development")
    )
    code, out = run.report(partition="development", inputs=False)  # as before
    assert (code, out["status"]) == (0, "rehearsal_report"), out


# The report folder -------------------------------------------------------------------------


def _rewrite(run, **provenance) -> None:
    report = json.loads(_report_path(run).read_text())
    report["provenance"].update(provenance)
    _report_path(run).write_text(json.dumps(report))


def _set_state(run, state: str) -> None:
    raw = json.loads(run.record.read_text())
    raw["state"] = state
    if state == "SCORED":
        raw.update(report_hash=None, reported_utc=None)
    run.record.write_text(json.dumps(raw))


def test_a_rehearsal_report_is_replaced_by_the_same_record(run):
    _scored(run)
    assert run.report(partition="development")[0] == 0
    assert run.report(partition="development")[0] == 0

    code, out = run.report()

    assert (code, out["state"]) == (0, "REPORTED"), out


@pytest.mark.parametrize(
    ("state", "partition", "advice"),
    [
        ("REPORTED", "evaluation", "this record's run is finished"),
        ("REPORTED", "development", "use another --out-dir"),
        ("SCORED", "development", "use another --out-dir"),
        ("FROZEN", "evaluation", "restore its REPORTED copy"),
    ],
)
def test_a_final_report_is_not_replaced(run, state, partition, advice):
    _scored(run)
    assert run.report()[0] == 0
    _set_state(run, state)

    out = _refused(run, "report_exists", lambda: run.report(partition=partition))

    assert advice in out["detail"]
    # Only a rehearsal may go to another folder.
    assert ("--out-dir" in out["detail"]) is (partition == "development")


def test_the_same_run_finishes_a_report_left_by_a_crash(run):
    _scored(run)
    assert run.report()[0] == 0
    _set_state(run, "SCORED")

    code, out = run.report()

    assert (code, out["state"]) == (0, "REPORTED"), out


@pytest.mark.parametrize("partition", ["development", "evaluation"])
def test_another_records_report_is_not_replaced(run, partition):
    """Even a rehearsal, so that only the identity can be what refuses it."""

    _scored(run)
    assert run.report(partition="development")[0] == 0
    _rewrite(run, freeze_identity="0" * 64)

    _refused(run, "report_exists", lambda: run.report(partition=partition))


@pytest.mark.parametrize("content", ["{", "[]", "{}", '{"provenance": {}}'])
def test_an_unreadable_report_is_left_alone(run, content):
    _scored(run)
    _report_path(run).parent.mkdir()
    _report_path(run).write_text(content)

    _refused(run, "report_unreadable", run.report)


def test_a_report_that_cannot_be_completed_leaves_the_earlier_one(run, monkeypatch):
    _scored(run)
    assert run.report(partition="development")[0] == 0
    before = _report_path(run).read_bytes()

    def fail(self, target):
        raise OSError("disk full")

    monkeypatch.setattr(Path, "replace", fail)

    with pytest.raises(OSError, match="disk full"):
        run.report(partition="development")

    assert _report_path(run).read_bytes() == before


# Intervals ---------------------------------------------------------------------------------


def test_a_report_without_its_primary_interval_is_not_final(run, monkeypatch):
    _scored(run)
    real = eval_report.compute_slice_metrics

    def without(*args, **kwargs):
        result = real(*args, **kwargs)
        return {**result, "bootstrap_ci": None} if result["slice_id"] == "vcc" else result

    monkeypatch.setattr(eval_report, "compute_slice_metrics", without)

    code, out = run.report()

    assert (code, out["reason"]) == (1, "no_usable_interval"), out
    assert _state(run) == "SCORED"


def test_a_failing_bootstrap_is_not_written_as_an_empty_interval(run, monkeypatch):
    _scored(run)

    def fail(*args, **kwargs):
        raise ValueError("bad setting")

    monkeypatch.setattr(eval_report, "grouped_eer_bootstrap", fail)

    with pytest.raises(ValueError, match="bad setting"):
        run.report()

    assert not _report_path(run).exists()
    assert _state(run) == "SCORED"


def test_the_primary_slice_needs_an_interval_in_every_result():
    good, bad = {"ci_lower": 0.1, "ci_upper": 0.2}, {"ci_lower": 0.1, "ci_upper": float("nan")}

    def entry(slice_id, interval):
        return {"slice_id": slice_id, "bootstrap_ci": interval}

    def report(*results):
        return {"results": [{"slices": [*found, entry("pooled", good)]} for found in results]}

    slices = [SimpleNamespace(slice_id=s, partition="evaluation") for s in ("vcc", "pooled")]
    one = [entry("vcc", good)]
    assert _has_an_interval(report(one, one), slices, "vcc")
    assert not _has_an_interval(report(one, [entry("vcc", bad)]), slices, "vcc")
    assert not _has_an_interval(report(one, [entry("vcc", None)]), slices, "vcc")
    assert not _has_an_interval(report(one, []), slices, "vcc")
    assert not _has_an_interval(report([*one, *one], []), slices, "vcc")
    assert not _has_an_interval({"results": []}, slices, "vcc")
    assert _has_an_interval(report([entry("vcc", bad)]), slices)  # older: any slice will do


def test_only_the_preflight_opens_tag_slice_records():
    source = Path(__file__).parents[1] / "src" / "voice_detector"
    calls = [
        path.name
        for path in sorted(source.rglob("*.py"))
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.keyword)
        and node.arg == "allow_tag_slices"
        and isinstance(node.value, ast.Constant)
        and node.value.value is True
    ]
    assert calls == ["eval_preflight.py"]


# The wiring check --------------------------------------------------------------------------


def _wiring(**block):
    spec = _spec(_evaluation_clips()[1])
    spec["wiring_check"].update(block)
    return spec


def _without_key(key):
    spec = _spec(_evaluation_clips()[1])
    del spec["wiring_check"][key]
    return spec


@pytest.mark.parametrize(
    "spec",
    [
        {**_spec(_evaluation_clips()[1]), "wiring_check": None},
        {**_spec(_evaluation_clips()[1]), "wiring_check": ["clean"]},
        _without_key("condition"),
        _wiring(extra=1),
        _wiring(slice_id="other"),
        _wiring(slice_id=["vcc"]),
        _wiring(condition="codec_opus_24k"),
        _wiring(reference_eer={}),
        _wiring(reference_eer={"lr_baseline": 0.01, "other": 0.01}),
        _wiring(reference_eer=[0.01]),
        _wiring(reference_eer={"lr_baseline": 0.6}),
        _wiring(reference_eer={"lr_baseline": 0.0}),
        _wiring(max_abs_eer_difference=0.5),
        _wiring(max_abs_eer_difference=5),
        _wiring(max_abs_eer_difference="1e-2"),
        _wiring(slice_id="vcc"),
        _wiring(slice_id="pooled"),
        _wiring(slice_id="neural"),
    ],
    ids=[
        "empty", "not-a-mapping", "key-missing", "extra-key", "unknown-slice", "slice-not-text",
        "later-condition", "no-reference", "extra-candidate", "reference-not-a-mapping",
        "reference-high", "reference-zero", "tolerance-high", "tolerance-integer",
        "tolerance-text", "primary-slice", "pooled-slice", "overlapping-slice",
    ],
)
@_freeze_modes()
def test_a_wrong_wiring_block_is_not_frozen(run, spec, extra):
    run.build(spec=spec)

    _refused(run, "wiring_check_invalid", lambda: run.freeze(*extra))


@pytest.mark.parametrize("slice_id", ["other", "vcc"])
def test_a_wrong_wiring_block_frozen_by_older_code_stops_scoring_and_report(run, slice_id):
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(eval_preflight, "load_wiring_check", lambda *a: None)
        _frozen(run, spec=_wiring(slice_id=slice_id))

    _refused(run, "wiring_check_invalid", lambda: run.score("development"))
    _refused(run, "wiring_check_invalid", run.report)


def test_a_passed_wiring_check_is_marked_and_passes_again_on_resume(run):
    _frozen(run)
    code, out = run.score("development")
    assert (code, out["wiring_check"]) == (0, None)
    assert "wiring_check" not in get_metadata(run.tmp / "development.db")

    for extra in ([], ["--resume"]):
        code, out = run.score("evaluation", *extra)
        assert code == 0, out
        assert out["wiring_check"] == {
            "lr_baseline": {
                "eer": 0.0, "reference_eer": 0.01, "abs_difference": 0.01,
                "within_tolerance": True,
            }
        }
        assert json.loads(Path(out["run_info"]).read_text())["wiring_check"] == out["wiring_check"]
    assert get_metadata(run.tmp / "evaluation.db")["wiring_check"] == "passed"


def test_a_test_set_without_a_wiring_check_needs_no_mark(run):
    spec = _spec(_evaluation_clips()[1])
    del spec["wiring_check"]
    run.build(spec=spec)
    assert run.freeze()[1]["preflight"]["wiring_check"] is None
    assert run.score("development")[0] == 0
    assert run.score("evaluation")[1]["wiring_check"] is None

    code, out = run.report()

    assert (code, out["state"]) == (0, "REPORTED"), out


def _reversed_scores(monkeypatch, spare: frozenset[str] = frozenset()) -> None:
    """What the check would see if the loader mixed the two classes up.

    The clips in ``spare`` keep their scores.
    """

    real = eval_preflight.read_predictions

    def flipped(*args, **kwargs):
        return [
            p if p.clip_id in spare else dataclasses.replace(p, clip_score=-p.clip_score)
            for p in real(*args, **kwargs)
        ]

    monkeypatch.setattr(eval_preflight, "read_predictions", flipped)


def test_the_wiring_check_measures_only_the_clips_of_its_slice(run, monkeypatch):
    """Every other clip is scored the wrong way round, and the check still passes."""

    _frozen(run)
    assert run.score("development")[0] == 0
    la2019_nocodec = frozenset(f"asvspoof_{i:02d}" for i in range(32) if i % 8 < 4)
    _reversed_scores(monkeypatch, spare=la2019_nocodec)

    code, out = run.score("evaluation")

    assert code == 0, out
    assert out["wiring_check"]["lr_baseline"]["eer"] == 0.0


def test_a_failed_wiring_check_stops_the_run_after_clean(run, monkeypatch):
    _frozen(run)
    assert run.score("development")[0] == 0
    _reversed_scores(monkeypatch)
    frozen = run.record.read_bytes()

    code, out = run.score("evaluation")
    assert (code, out["reason"]) == (1, "wiring_check_failed"), out
    assert out["wiring_check"]["lr_baseline"]["eer"] == 1.0
    # The ledger keeps the failure: the run is not continued.
    assert run.score("evaluation", "--resume")[1]["reason"] == "evaluation_run_failed"

    store = run.tmp / "evaluation.db"
    assert {condition for _c, condition in completed_pairs(store)} == {"clean"}
    assert "wiring_check" not in get_metadata(store)
    assert run.record.read_bytes() == frozen
    assert json.loads(Path(out["run_info"]).read_text())["wiring_check"] == out["wiring_check"]
    _refused(run, "incomplete_store", run.report)


def test_a_report_refuses_a_complete_store_that_failed_the_check(run, monkeypatch):
    """With one condition the failed store is complete, so only the mark is missing."""

    spec = _spec(_evaluation_clips()[1])
    _frozen(run, spec={**spec, "conditions": ["clean"]})
    assert run.score("development")[0] == 0
    _reversed_scores(monkeypatch)
    assert run.score("evaluation")[1]["reason"] == "wiring_check_failed"

    _refused(run, "wiring_check_not_passed", run.report)


@pytest.mark.parametrize(("reference", "passes"), [(0.05, True), (0.0501, False)])
def test_the_tolerance_includes_its_edge(run, reference, passes):
    _frozen(run, spec=_wiring(reference_eer={"lr_baseline": reference}))
    assert run.score("development")[0] == 0

    code, out = run.score("evaluation")

    assert (code == 0) is passes, out


def test_every_candidate_has_to_pass_the_wiring_check(run):
    bundles = [run.lr_bundle, helpers._cnn_bundle(run.root)]
    run.build(spec=_wiring(reference_eer={"lr_baseline": 0.01, "cnn_clean_seed1": 0.2}))
    assert run.freeze(bundles=bundles)[0] == 0
    assert run.score("development")[0] == 0

    code, out = run.score("evaluation")

    assert (code, out["reason"]) == (1, "wiring_check_failed"), out
    assert out["wiring_check"]["lr_baseline"]["within_tolerance"] is True
    assert out["wiring_check"]["cnn_clean_seed1"]["within_tolerance"] is False
    assert "cnn_clean_seed1" in out["detail"] and "lr_baseline" not in out["detail"]
