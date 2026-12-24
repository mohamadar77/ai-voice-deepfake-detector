"""Tests for eval_report (issue #35)."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
from test_bootstrap import _reference_eer_ci

from voice_detector.bootstrap import grouped_eer_bootstrap
from voice_detector.eval_report import (
    compute_report_hash,
    compute_slice_metrics,
    generate_report,
)
from voice_detector.evaluation import (
    EVALUATION_SCHEMA_VERSION,
    TAG_SLICE_SCHEMA_VERSION,
    BootstrapSpec,
    CandidateDeclaration,
    FreezeRecord,
    FreezeState,
    SliceDefinition,
)
from voice_detector.metrics import METRICS_VERSION
from voice_detector.prediction_store import PredictionRow
from voice_detector.scoring import DECISION_RULE, SCORE_DIRECTION
from voice_detector.tags import ClipTags, clip_tags_sha256


def _pred(
    clip_id: str,
    label: str,
    score: float,
    *,
    candidate_id: str = "lr_C1.0",
    condition: str = "clean",
    speaker_id: str = "SPK1",
    attack_id: str | None = None,
    official_split: str = "evaluation",
    duration_seconds: float = 3.0,
) -> PredictionRow:
    return PredictionRow(
        clip_id=clip_id,
        candidate_id=candidate_id,
        condition=condition,
        clip_score=score,
        label=label,
        speaker_id=speaker_id,
        attack_id=attack_id,
        official_split=official_split,
        duration_seconds=duration_seconds,
        n_windows=2,
        threshold=0.5,
        decision=score >= 0.5,
    )


def _freeze() -> FreezeRecord:
    return FreezeRecord(
        schema_version=EVALUATION_SCHEMA_VERSION,
        state=FreezeState.FROZEN.value,
        created_utc="2026-10-15T00:00:00+00:00",
        frozen_utc="2026-10-15T00:01:00+00:00",
        scored_utc=None,
        reported_utc=None,
        candidates=[CandidateDeclaration(
            candidate_id="lr_C1.0",
            model_family="logistic_regression",
            bundle_hash="abc",
            threshold=0.5,
            seed=20261004,
            run_label="C1.0",
            aggregation_rule="mean_window_decision_function",
        )],
        slices=[
            SliceDefinition(
                slice_id="attack_A07",
                description="A07 unseen",
                clip_filter={"attack_id": "A07"},
                bonafide_pool="evaluation_all",
                partition="evaluation",
            ),
            SliceDefinition(
                slice_id="duration_lt_1s",
                description="Duration <1s",
                clip_filter={
                    "duration_lower": 0,
                    "duration_upper": 1,
                    "duration_upper_inclusive": False,
                },
                bonafide_pool="same_partition",
                partition="all",
            ),
        ],
        conditions=["clean"],
        manifest_hash="deadbeef",
        config_hashes={},
        bootstrap=BootstrapSpec(
            confidence_level=0.95,
            n_resamples=100,
            seed=42,
            resampling_unit="speaker_id",
            method="percentile",
        ),
        metrics_version=METRICS_VERSION,
        score_direction=SCORE_DIRECTION,
        decision_rule=DECISION_RULE,
        git_commit="abc",
        package_version="0.1.0",
    )


class TestSliceMetrics:
    def test_with_both_classes(self):
        preds = [
            _pred("c1", "bonafide", 0.1),
            _pred("c2", "bonafide", 0.2),
            _pred("c3", "spoof", 0.8, attack_id="A07"),
            _pred("c4", "spoof", 0.9, attack_id="A07"),
        ]
        result = compute_slice_metrics(
            preds, preds,
            "overall", {}, "same_partition", "evaluation",
            threshold=0.5,
            score_direction=SCORE_DIRECTION,
        )
        assert result["n_clips"] == 4
        metrics = result["metrics"]
        assert metrics is not None
        assert metrics["eer"] is not None
        assert metrics["roc_auc"] is not None

    def test_attack_slice_with_bonafide_pool(self):
        preds = [
            _pred("c1", "bonafide", 0.1),
            _pred("c2", "bonafide", 0.2),
            _pred("c3", "spoof", 0.8, attack_id="A07"),
            _pred("c4", "spoof", 0.9, attack_id="A08"),
        ]
        result = compute_slice_metrics(
            preds, preds,
            "attack_A07",
            {"attack_id": "A07"},
            "evaluation_all",
            "evaluation",
            threshold=0.5,
            score_direction=SCORE_DIRECTION,
        )
        assert result["n_clips"] == 3
        assert result["metrics"]["eer"] is not None

    def test_duration_bin_assignment(self):
        preds = [
            _pred("c1", "bonafide", 0.1, duration_seconds=0.5),
            _pred("c2", "spoof", 0.9, duration_seconds=0.8, attack_id="A07"),
            _pred("c3", "bonafide", 0.2, duration_seconds=2.0),
            _pred("c4", "spoof", 0.7, duration_seconds=5.0, attack_id="A07"),
        ]
        result_lt1 = compute_slice_metrics(
            preds, preds,
            "duration_lt_1s",
            {"duration_lower": 0, "duration_upper": 1, "duration_upper_inclusive": False},
            "same_partition", "all",
            threshold=0.5,
            score_direction=SCORE_DIRECTION,
        )
        assert result_lt1["n_clips"] == 2

        result_2_4 = compute_slice_metrics(
            preds, preds,
            "duration_2s_to_4s",
            {"duration_lower": 2, "duration_upper": 4, "duration_upper_inclusive": False},
            "same_partition", "all",
            threshold=0.5,
            score_direction=SCORE_DIRECTION,
        )
        assert result_2_4["n_clips"] == 1

    def test_empty_slice(self):
        preds = [_pred("c1", "bonafide", 0.1, duration_seconds=5.0)]
        result = compute_slice_metrics(
            preds, preds,
            "duration_lt_1s",
            {"duration_lower": 0, "duration_upper": 1, "duration_upper_inclusive": False},
            "same_partition", "all",
            threshold=0.5,
            score_direction=SCORE_DIRECTION,
        )
        assert result["n_clips"] == 0
        assert result["metrics"] is None


class TestGenerateReport:
    def test_produces_json(self, tmp_path: Path):
        frozen = _freeze()
        preds = [
            _pred("c1", "bonafide", 0.1),
            _pred("c2", "spoof", 0.9, attack_id="A07"),
        ]
        report = generate_report(frozen, preds, output_dir=tmp_path)

        assert report["report_version"] == "report-v1"
        assert len(report["results"]) == 1
        assert report["results"][0]["candidate_id"] == "lr_C1.0"
        assert (tmp_path / "evaluation_report.json").exists()

    def test_report_hash_is_deterministic(self, tmp_path: Path):
        frozen = _freeze()
        preds = [
            _pred("c1", "bonafide", 0.1),
            _pred("c2", "spoof", 0.9, attack_id="A07"),
        ]
        dir1 = tmp_path / "r1"
        dir2 = tmp_path / "r2"
        generate_report(frozen, preds, output_dir=dir1)
        generate_report(frozen, preds, output_dir=dir2)

        h1 = compute_report_hash(dir1 / "evaluation_report.json")
        h2 = compute_report_hash(dir2 / "evaluation_report.json")
        assert h1 == h2


def _multi_pair_setup() -> tuple[FreezeRecord, list[PredictionRow]]:
    """Two candidates x two conditions with enough speakers for the bootstrap."""

    base = _freeze()
    candidates = [
        dataclasses.replace(base.candidates[0], candidate_id="cand_a"),
        dataclasses.replace(base.candidates[0], candidate_id="cand_b", threshold=0.4),
    ]
    record = dataclasses.replace(base, candidates=candidates, conditions=["clean", "noise_10db"])
    rng = np.random.default_rng(7)
    preds: list[PredictionRow] = []
    for cand in ("cand_a", "cand_b"):
        for condition in ("clean", "noise_10db"):
            for i in range(24):
                spoof = i % 2 == 1
                preds.append(
                    _pred(
                        f"clip{i:02d}",
                        "spoof" if spoof else "bonafide",
                        float(np.clip(rng.normal(0.7 if spoof else 0.3, 0.25), 0, 1)),
                        candidate_id=cand,
                        condition=condition,
                        speaker_id=f"SPK{i % 6}",
                        attack_id="A07" if spoof else None,
                        duration_seconds=0.5 + i * 0.4,
                    )
                )
    return record, preds


class TestParallelReport:
    def test_workers_give_a_byte_identical_report(self, tmp_path: Path):
        record, preds = _multi_pair_setup()
        spec = record.bootstrap
        serial = generate_report(record, preds, output_dir=tmp_path / "s", bootstrap_spec=spec)
        parallel = generate_report(
            record, preds, output_dir=tmp_path / "p", bootstrap_spec=spec, workers=2
        )
        assert [r["candidate_id"] for r in parallel["results"]] == [
            "cand_a", "cand_a", "cand_b", "cand_b",
        ]
        assert any(
            s["bootstrap_ci"] for r in serial["results"] for s in r["slices"]
        ), "the fixture must exercise the bootstrap"
        strip = lambda rep: {k: v for k, v in rep.items() if k != "generated_utc"}  # noqa: E731
        assert json.dumps(strip(parallel), sort_keys=True) == json.dumps(
            strip(serial), sort_keys=True
        )
        assert compute_report_hash(tmp_path / "p" / "evaluation_report.json") == (
            compute_report_hash(tmp_path / "s" / "evaluation_report.json")
        )

    def test_missing_pair_is_refused_before_any_worker_starts(self, tmp_path: Path):
        record, preds = _multi_pair_setup()
        partial = [p for p in preds if not (p.candidate_id == "cand_b" and p.condition == "clean")]
        with pytest.raises(ValueError, match="cand_b"):
            generate_report(record, partial, output_dir=tmp_path, workers=2)

    def test_progress_reports_each_pair(self, tmp_path: Path):
        record, preds = _multi_pair_setup()
        lines: list[str] = []
        generate_report(record, preds, output_dir=tmp_path, workers=2, progress=lines.append)
        assert len(lines) == 4
        assert lines[-1].endswith("4/4 pairs done")


def test_slice_interval_resamples_the_speakers_of_that_slice():
    """The report's interval, value for value, against repeating each speaker's clips.

    Speakers hold both classes, so the interval is finite. SPK7 and SPK8 have only
    clips of another attack, so they must not be drawn for this slice.
    """

    rng = np.random.default_rng(3)
    preds = []
    for i in range(140):
        attack = (None, "A07", None, "A08")[i % 4]
        speaker = f"SPK{7 + i % 8 // 4}" if attack == "A08" else f"SPK{i // 2 % 7}"
        score = float(rng.normal(0.8 if attack else 0.2, 0.5))
        preds.append(
            _pred(
                f"c{i:03d}",
                "spoof" if attack else "bonafide",
                score,
                speaker_id=speaker,
                attack_id=attack,
            )
        )
    spec = _freeze().bootstrap

    got = compute_slice_metrics(
        preds,
        preds,
        "attack_A07",
        {"attack_id": "A07"},
        "evaluation_all",
        "evaluation",
        threshold=0.5,
        score_direction=SCORE_DIRECTION,
        bootstrap_spec=spec,
    )["bootstrap_ci"]

    rows = [p for p in preds if p.attack_id != "A08"]
    expected = _reference_eer_ci(
        [p.label for p in rows],
        [p.clip_score for p in rows],
        [p.speaker_id for p in rows],
        spec,
    )
    assert 0 < got["ci_lower"] < got["ci_upper"]
    assert got == expected.as_dict()


def _tagged_predictions() -> tuple[list[PredictionRow], dict[str, ClipTags]]:
    """VCC clips that link to a recording, and 2019 clips whose spoof does not.

    Speakers and recordings are different groupings, so the two intervals differ.
    There are two attacks, and development rows that have no tags.
    """

    rng = np.random.default_rng(11)
    preds, tags = [], {}
    for i in range(240):
        vcc = i % 2 == 0
        spoof = i % 4 >= 2
        clip_id = f"DF_{i:03d}"
        speaker = f"SPK{i // 2 % 6}"
        recording = f"rec_{i // 4 % 9}" if vcc or not spoof else None
        attack = ("A07" if i % 16 < 8 else "A16") if spoof else None
        preds.append(_pred(
            clip_id,
            "spoof" if spoof else "bonafide",
            float(rng.normal(0.8 if spoof else 0.2, 0.5) + (0.3 if i // 4 % 9 < 3 else 0.0)),
            speaker_id=speaker,
            attack_id=attack,
        ))
        tags[clip_id] = ClipTags(
            speaker, attack, "vcc2018" if vcc else "asvspoof",
            "mp3" if i % 3 else "nocodec", "neural" if spoof and i % 5 else None, recording,
        )
    for i in range(8):
        preds.append(_pred(
            f"DEV_{i}", "spoof" if i % 2 else "bonafide", 0.5, speaker_id="DEV",
            attack_id="A01" if i % 2 else None, official_split="development",
        ))
    return preds, tags


def _tag_record(filters: dict[str, dict], tags: dict[str, ClipTags]) -> FreezeRecord:
    return dataclasses.replace(
        _freeze(),
        schema_version=TAG_SLICE_SCHEMA_VERSION,
        clip_tags_sha256=clip_tags_sha256(tags),
        primary_slice=next(iter(filters)),
        slices=[
            SliceDefinition(name, name, clip_filter, "same_partition", "evaluation")
            for name, clip_filter in filters.items()
        ],
    )


class TestTagSlices:
    def test_where_restricts_both_classes_and_spoof_where_only_spoof(self):
        preds, tags = _tagged_predictions()

        def clips(clip_filter):
            got = compute_slice_metrics(
                preds, preds, "s", clip_filter, "same_partition", "evaluation",
                threshold=0.5, score_direction=SCORE_DIRECTION, tags=tags,
            )["metrics"]
            return got["n_bonafide"], got["n_spoof"]

        def count(keep):
            chosen = [p for p in preds if p.clip_id in tags and keep(p, tags[p.clip_id])]
            spoof = sum(p.label == "spoof" for p in chosen)
            return len(chosen) - spoof, spoof

        assert clips({"where": {"source": ["vcc2018"]}}) == count(
            lambda p, t: t.source == "vcc2018"
        )
        assert clips({"spoof_where": {"vocoder": ["neural"]}}) == count(
            lambda p, t: p.label == "bonafide" or t.vocoder == "neural"
        )
        assert clips(
            {"where": {"source": ["vcc2018"], "codec": ["mp3"]}, "attack_ids": ["A07"]}
        ) == count(
            lambda p, t: t.source == "vcc2018"
            and t.codec == "mp3"
            and (p.label == "bonafide" or p.attack_id == "A07")
        )

    def test_an_unknown_filter_key_or_a_missing_tag_is_refused(self):
        preds, tags = _tagged_predictions()
        del tags["DF_000"]
        kwargs = {"threshold": 0.5, "score_direction": SCORE_DIRECTION}
        for clip_filter, given, message in [
            ({"codec": "mp3"}, tags, "unknown slice filter"),
            ({"where": {"codec": ["mp3"]}}, None, "none were given"),
            ({"where": {"codec": ["mp3"]}}, tags, "DF_000"),
            ({}, tags, "DF_000"),
        ]:
            with pytest.raises(ValueError, match=message):
                compute_slice_metrics(
                    preds, preds, "s", clip_filter, "same_partition", "evaluation",
                    tags=given, **kwargs,
                )

    def test_report_gives_speaker_and_source_recording_intervals(self, tmp_path: Path):
        preds, tags = _tagged_predictions()
        record = _tag_record({
            "vcc": {"where": {"source": ["vcc2018"]}},
            "pooled": {},
            "none": {"where": {"codec": ["absent"]}},
        }, tags)

        report = generate_report(
            record, preds, output_dir=tmp_path, bootstrap_spec=record.bootstrap,
            primary_partition="evaluation", tags=tags,
        )
        vcc, pooled, empty = report["results"][0]["slices"]

        rows = [p for p in preds if p.clip_id in tags and tags[p.clip_id].source == "vcc2018"]
        for key, groups in (
            ("bootstrap_ci", [p.speaker_id for p in rows]),
            ("bootstrap_ci_source_recording", [tags[p.clip_id].source_recording for p in rows]),
        ):
            # test_bootstrap checks this function against the slow way.
            expected = grouped_eer_bootstrap(
                [p.label for p in rows], [p.clip_score for p in rows], groups,
                spec=record.bootstrap, finite_draws=True,
            ).as_dict()
            assert vcc[key] == expected, key
            assert 0 < vcc[key]["ci_lower"] < vcc[key]["ci_upper"], key
        # Each VCC speaker here holds one class, so some speaker draws are blank.
        assert vcc["bootstrap_ci"]["n_valid_resamples"] < 100
        assert vcc["bootstrap_ci_source_recording"]["n_valid_resamples"] == 100
        # 2019 spoof clips link to no recording, so the pooled slice has no such interval.
        assert pooled["bootstrap_ci"] is not None
        assert pooled["bootstrap_ci_source_recording"] is None
        assert vcc["n_clips_without_source_recording"] == 0
        assert pooled["n_clips_without_source_recording"] == 60
        assert empty["n_clips"] == 0 and empty["bootstrap_ci_source_recording"] is None
        assert report["schema_version"] == "evaluation-v2"
        assert report["clip_tags_sha256"] == clip_tags_sha256(tags)
        assert report["primary_slice"] == "vcc"

    def test_tags_go_with_v2_records_only(self, tmp_path: Path):
        preds, tags = _tagged_predictions()
        out = tmp_path / "out"
        with pytest.raises(ValueError, match="needs the clip tags"):
            generate_report(_tag_record({"pooled": {}}, tags), preds, output_dir=out)
        with pytest.raises(ValueError, match="only used with"):
            generate_report(_freeze(), preds, output_dir=out, tags=tags)
        assert not out.exists()

    def test_wrong_tags_are_refused_before_anything_is_written(self, tmp_path: Path):
        preds, tags = _tagged_predictions()
        first = tags["DF_002"]
        out = tmp_path / "out"

        def refused(given, message, frozen=None):
            record = _tag_record({"pooled": {}}, given if frozen is None else frozen)
            with pytest.raises(ValueError, match=message):
                generate_report(record, preds, output_dir=out, tags=given)

        other = {**tags, "DF_002": dataclasses.replace(first, codec="ogg")}
        refused(other, "not the ones the record was frozen with", frozen=tags)
        for field, value in (("speaker_id", "other"), ("attack_id", "A19")):
            changed = {**tags, "DF_002": dataclasses.replace(first, **{field: value})}
            refused(changed, "disagree with its prediction")
        refused({k: v for k, v in tags.items() if k != "DF_002"}, "no clip tags for 'DF_002'")
        assert not out.exists()

    def test_worker_processes_give_the_same_report(self, tmp_path: Path):
        preds, tags = _tagged_predictions()
        record = dataclasses.replace(
            _tag_record({"vcc": {"where": {"source": ["vcc2018"]}}}, tags),
            conditions=["clean", "silence_trim"],
        )
        preds += [dataclasses.replace(p, condition="silence_trim") for p in preds]

        hashes = []
        for workers in (1, 2):
            out = tmp_path / str(workers)
            generate_report(
                record, preds, output_dir=out, bootstrap_spec=record.bootstrap,
                primary_partition="evaluation", tags=tags, workers=workers,
            )
            hashes.append(compute_report_hash(out / "evaluation_report.json"))
        assert hashes[0] == hashes[1]
