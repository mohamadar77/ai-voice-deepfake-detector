"""The checks before the one-way evaluation steps, run through the real commands.

A synthetic combined manifest: the reserved training and development rows, and an
evaluation partition made of three small datasets with clip tags. Scorers, the audio
decoder and the codec are stand-ins, so no torch, librosa or soundfile is needed.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
import test_eval_cli as helpers
import yaml
from conftest import manifest_row
from test_eval_cli import artifacts_root, clean_code  # noqa: F401 - fixtures

from voice_detector import manifest as mm
from voice_detector.cli import main
from voice_detector.eval_scoring import describe_bundle
from voice_detector.evaluation import (
    CandidateDeclaration,
    hash_directory,
    load_freeze_record,
    save_freeze_record,
)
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
    }


@pytest.fixture
def run(tmp_path: Path, artifacts_root: Path, capsys):  # noqa: F811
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

    return SimpleNamespace(
        build=build, freeze=freeze, call=call, files=files, common=common, record=record,
        tmp=tmp_path, catalog=catalog, settings=settings, root=artifacts_root,
        lr_bundle=lr_bundle,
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
    run.build()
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
