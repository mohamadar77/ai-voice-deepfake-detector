"""Evaluation report generation for locked evaluation (issue #35).

Computes per-slice metrics from the prediction store, optionally with
speaker-grouped bootstrap confidence intervals. Produces a JSON report
covering every candidate x condition x slice combination.

The actual scoring of clips (loading bundles, applying conditions, extracting
features) is wired in the CLI or rehearsal command. This module consumes
PredictionRows and produces structured metrics.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import multiprocessing
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from voice_detector.bootstrap import BootstrapSpec, grouped_eer_bootstrap
from voice_detector.eval_scoring import pinned_thread_env
from voice_detector.evaluation import (
    TAG_SLICE_SCHEMA_VERSION,
    FreezeRecord,
    SliceDefinition,
)
from voice_detector.manifest import git_commit, package_version
from voice_detector.metrics import (
    METRICS_VERSION,
    evaluate_clip_scores,
)
from voice_detector.prediction_store import PredictionRow
from voice_detector.scoring import SCORE_DIRECTION
from voice_detector.tags import ClipTags, clip_tags_sha256

REPORT_VERSION = "report-v1"

# Every key a slice filter may hold. An unknown one is refused: skipping it would
# report the pooled numbers under the slice's name. ``partition`` is informational;
# the slice definition carries the partition that is applied.
_FILTER_KEYS = frozenset({
    "partition",
    "attack_id",
    "attack_ids",
    "duration_lower",
    "duration_upper",
    "duration_upper_inclusive",
    "where",
    "spoof_where",
})


def _tags_of(tags: Mapping[str, ClipTags], clip_id: str) -> ClipTags:
    try:
        return tags[clip_id]
    except KeyError:
        raise ValueError(f"no clip tags for {clip_id!r}") from None


def _matches(tag: ClipTags, wanted: Mapping[str, Sequence[str]]) -> bool:
    return all(getattr(tag, field) in values for field, values in wanted.items())


def _check_tags(
    freeze_record: FreezeRecord,
    predictions: Sequence[PredictionRow],
    tags: Mapping[str, ClipTags],
) -> None:
    """Refuse tags other than the frozen ones, or that contradict the predictions.

    Tag slices read the evaluation partition, so only its rows need tags. The
    manifest hash does not cover speaker or attack; the tags hash does.
    """

    if clip_tags_sha256(tags) != freeze_record.clip_tags_sha256:
        raise ValueError("the clip tags are not the ones the record was frozen with")
    for p in predictions:
        if p.official_split != "evaluation":
            continue
        tag = _tags_of(tags, p.clip_id)
        if (tag.speaker_id, tag.attack_id) != (p.speaker_id, p.attack_id):
            raise ValueError(
                f"clip tags of {p.clip_id!r} disagree with its prediction on speaker or attack"
            )


def _filter_by_slice(
    predictions: Sequence[PredictionRow],
    clip_filter: dict[str, Any],
    partition: str,
    tags: Mapping[str, ClipTags] | None = None,
) -> list[PredictionRow]:
    unknown = sorted(set(clip_filter) - _FILTER_KEYS)
    if unknown:
        raise ValueError(f"unknown slice filter key(s): {unknown}")
    where = clip_filter.get("where")
    spoof_where = clip_filter.get("spoof_where")
    if (where or spoof_where) and tags is None:
        raise ValueError("this slice selects on clip tags and none were given")

    result: list[PredictionRow] = []
    for p in predictions:
        if partition != "all" and p.official_split != partition:
            continue

        if where and not _matches(_tags_of(tags, p.clip_id), where):
            continue
        if (
            spoof_where
            and p.label == "spoof"
            and not _matches(_tags_of(tags, p.clip_id), spoof_where)
        ):
            continue

        if (
            "attack_id" in clip_filter
            and p.attack_id != clip_filter["attack_id"]
            and p.label != "bonafide"
        ):
            continue

        if (
            "attack_ids" in clip_filter
            and p.label == "spoof"
            and p.attack_id not in clip_filter["attack_ids"]
        ):
            continue

        if "duration_lower" in clip_filter:
            lower = clip_filter["duration_lower"]
            upper = clip_filter.get("duration_upper")
            upper_inclusive = clip_filter.get("duration_upper_inclusive", False)
            if p.duration_seconds < lower:
                continue
            if upper is not None:
                if upper_inclusive and p.duration_seconds > upper:
                    continue
                if not upper_inclusive and p.duration_seconds >= upper:
                    continue

        result.append(p)
    return result


def _add_bonafide_pool(
    spoof_predictions: list[PredictionRow],
    all_predictions: Sequence[PredictionRow],
    bonafide_pool: str,
    partition: str,
) -> list[PredictionRow]:
    if bonafide_pool == "same_partition":
        pool_partition = partition
    elif bonafide_pool == "development_all":
        pool_partition = "development"
    elif bonafide_pool == "evaluation_all":
        pool_partition = "evaluation"
    else:
        return spoof_predictions

    existing_ids = {p.clip_id for p in spoof_predictions}
    combined = list(spoof_predictions)
    for p in all_predictions:
        if (
            p.label == "bonafide"
            and p.official_split == pool_partition
            and p.clip_id not in existing_ids
        ):
            combined.append(p)
            existing_ids.add(p.clip_id)
    return combined


def compute_slice_metrics(
    predictions: Sequence[PredictionRow],
    all_predictions: Sequence[PredictionRow],
    slice_id: str,
    clip_filter: dict[str, Any],
    bonafide_pool: str,
    partition: str,
    *,
    threshold: float,
    score_direction: str,
    bootstrap_spec: BootstrapSpec | None = None,
    tags: Mapping[str, ClipTags] | None = None,
) -> dict[str, Any]:
    """Metrics and EER intervals for one slice.

    With ``tags`` (an ``evaluation-v2`` record) the intervals are taken over the
    finite draws, and a second one resamples source recordings when every clip of
    the slice links to one.
    """

    filtered = _filter_by_slice(predictions, clip_filter, partition, tags)
    if bonafide_pool != "same_partition":
        filtered = _add_bonafide_pool(filtered, all_predictions, bonafide_pool, partition)

    if not filtered:
        empty = {
            "slice_id": slice_id,
            "n_clips": 0,
            "metrics": None,
            "bootstrap_ci": None,
        }
        if tags is not None:
            empty["bootstrap_ci_source_recording"] = None
            empty["n_clips_without_source_recording"] = 0
        return empty

    clip_ids = [p.clip_id for p in filtered]
    labels = [p.label for p in filtered]
    scores = np.array([p.clip_score for p in filtered], dtype=np.float64)

    metrics = evaluate_clip_scores(
        clip_ids, labels, scores,
        threshold=threshold,
        score_direction=score_direction,
    )

    def interval(groups: list[str]) -> dict[str, Any] | None:
        if bootstrap_spec is None or metrics.eer is None or len(set(groups)) < 2:
            return None
        try:
            return grouped_eer_bootstrap(
                labels, scores, groups, spec=bootstrap_spec, finite_draws=tags is not None
            ).as_dict()
        except ValueError:
            return None

    result = {
        "slice_id": slice_id,
        "n_clips": len(filtered),
        "metrics": metrics.as_dict(),
        "bootstrap_ci": interval([p.speaker_id for p in filtered]),
    }
    if tags is not None:
        recordings = [_tags_of(tags, p.clip_id).source_recording for p in filtered]
        unlinked = recordings.count(None)
        result["n_clips_without_source_recording"] = unlinked
        result["bootstrap_ci_source_recording"] = None if unlinked else interval(recordings)
    return result


def _report_pair(
    task: tuple[
        float,
        list[SliceDefinition],
        list[PredictionRow],
        BootstrapSpec | None,
        str | None,
        Mapping[str, ClipTags] | None,
    ],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Metrics for one candidate x condition: overall and every slice.

    A pure function of its arguments (the bootstrap draws from a generator seeded by
    the spec), so it returns the same result in any process and in any order.
    """

    threshold, slices, cond_preds, bootstrap_spec, primary_partition, tags = task
    primary_preds = [
        p for p in cond_preds
        if primary_partition is None or p.official_split == primary_partition
    ]
    overall_metrics = evaluate_clip_scores(
        [p.clip_id for p in primary_preds],
        [p.label for p in primary_preds],
        np.array([p.clip_score for p in primary_preds], dtype=np.float64),
        threshold=threshold,
        score_direction=SCORE_DIRECTION,
    )
    slice_results = [
        compute_slice_metrics(
            cond_preds, cond_preds,
            slice_def.slice_id,
            slice_def.clip_filter,
            slice_def.bonafide_pool,
            slice_def.partition,
            threshold=threshold,
            score_direction=SCORE_DIRECTION,
            bootstrap_spec=bootstrap_spec,
            tags=tags,
        )
        for slice_def in slices
    ]
    return overall_metrics.as_dict(), slice_results


def generate_report(
    freeze_record: FreezeRecord,
    predictions: Sequence[PredictionRow],
    *,
    output_dir: Path,
    bootstrap_spec: BootstrapSpec | None = None,
    primary_partition: str | None = None,
    provenance: dict[str, Any] | None = None,
    workers: int = 1,
    progress: Callable[[str], None] | None = None,
    tags: Mapping[str, ClipTags] | None = None,
) -> dict[str, Any]:
    """Build the evaluation report.

    ``primary_partition`` selects the partition whose clips form each result's
    ``overall_metrics`` (the locked report uses ``evaluation``). Slices select
    their own partition, so a development store passed alongside the evaluation
    store supplies the development slices. ``provenance`` is copied into the report.
    With ``workers`` > 1 the candidate x condition pairs are computed in worker
    processes; the report is identical to the serial one, byte for byte.
    An ``evaluation-v2`` record needs ``tags``, the ones it was frozen with, with
    one for every evaluation clip.
    """

    tag_record = freeze_record.schema_version == TAG_SLICE_SCHEMA_VERSION
    if tag_record and tags is None:
        raise ValueError(f"a {TAG_SLICE_SCHEMA_VERSION} record needs the clip tags")
    if not tag_record and tags is not None:
        raise ValueError(f"clip tags are only used with a {TAG_SLICE_SCHEMA_VERSION} record")
    if tags is not None:
        _check_tags(freeze_record, predictions, tags)

    output_dir.mkdir(parents=True, exist_ok=True)

    by_pair: dict[tuple[str, str], list[PredictionRow]] = {}
    for p in predictions:
        by_pair.setdefault((p.candidate_id, p.condition), []).append(p)

    keys: list[tuple[str, str]] = []
    tasks = []
    for candidate in freeze_record.candidates:
        for condition in freeze_record.conditions:
            cond_preds = by_pair.get((candidate.candidate_id, condition), [])
            if not any(
                primary_partition is None or p.official_split == primary_partition
                for p in cond_preds
            ):
                raise ValueError(
                    f"no predictions for candidate {candidate.candidate_id!r} "
                    f"under condition {condition!r}; refusing to report a partial matrix"
                )
            keys.append((candidate.candidate_id, condition))
            tasks.append(
                (
                    candidate.threshold,
                    list(freeze_record.slices),
                    cond_preds,
                    bootstrap_spec,
                    primary_partition,
                    tags,
                )
            )

    outputs: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []

    def done(index: int) -> None:
        if progress is not None:
            progress(f"{keys[index][0]}/{keys[index][1]}: {index + 1}/{len(tasks)} pairs done")

    if workers > 1 and len(tasks) > 1:
        with contextlib.ExitStack() as stack:
            stack.enter_context(pinned_thread_env())
            pool = ProcessPoolExecutor(
                max_workers=min(workers, len(tasks)),
                mp_context=multiprocessing.get_context("spawn"),
            )
            stack.callback(pool.shutdown, wait=True, cancel_futures=True)
            for index, output in enumerate(pool.map(_report_pair, tasks)):
                outputs.append(output)
                done(index)
    else:
        for index, task in enumerate(tasks):
            outputs.append(_report_pair(task))
            done(index)

    results: list[dict[str, Any]] = []
    for (candidate_id, condition), (overall, slice_results) in zip(keys, outputs, strict=True):
        results.append({
            "candidate_id": candidate_id,
            "condition": condition,
            "overall_metrics": overall,
            "slices": slice_results,
        })

    report = {
        "report_version": REPORT_VERSION,
        "schema_version": freeze_record.schema_version,
        "metrics_version": METRICS_VERSION,
        "score_direction": SCORE_DIRECTION,
        "generated_utc": datetime.now(UTC).isoformat(),
        "git_commit": git_commit(),
        "package_version": package_version(),
        "freeze_record_state": freeze_record.state,
        "n_candidates": len(freeze_record.candidates),
        "n_conditions": len(freeze_record.conditions),
        "n_slices": len(freeze_record.slices),
        "primary_partition": primary_partition,
        "provenance": provenance or {},
        "results": results,
    }
    if tag_record:
        report["clip_tags_sha256"] = freeze_record.clip_tags_sha256
        report["primary_slice"] = freeze_record.primary_slice

    report_path = output_dir / "evaluation_report.json"
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    report_path.write_text(text, encoding="utf-8")

    return report


def compute_report_hash(report_path: Path) -> str:
    with open(report_path) as fh:
        data = json.load(fh)
    data.pop("generated_utc", None)
    canonical = json.dumps(data, indent=2, sort_keys=True) + "\n"
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
