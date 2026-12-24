"""Grouped bootstrap for locked evaluation (issue #35).

The resampling unit is ``speaker_id`` for ASVspoof 2019 LA (67 evaluation
speakers, no source recording mapping available). A test set that links clips to
source recordings is also resampled by recording. Each resample draws groups with
replacement; all clips of each drawn group are included.

Paired differences use the same speaker resamples so confidence intervals on
differences between candidates or conditions are valid paired comparisons.

The EER interval sorts the scores once and weights each clip by how often its
speaker was drawn, which gives the same values as repeating the clips.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from voice_detector.manifest import VALID_LABELS
from voice_detector.metrics import compute_eer

BOOTSTRAP_VERSION = "bootstrap-v1"


@dataclass(frozen=True)
class BootstrapSpec:
    confidence_level: float
    n_resamples: int
    seed: int
    resampling_unit: str
    method: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BootstrapCI:
    metric: str
    point_estimate: float
    ci_lower: float
    ci_upper: float
    confidence_level: float
    n_resamples: int
    # Draws the percentiles were taken over, when degenerate ones were left out.
    n_valid_resamples: int | None = None

    def as_dict(self) -> dict[str, Any]:
        values = asdict(self)
        if self.n_valid_resamples is None:
            del values["n_valid_resamples"]
        return values


@dataclass(frozen=True)
class PairedDifference:
    metric: str
    candidate_a: str
    candidate_b: str
    point_difference: float
    ci_lower: float
    ci_upper: float
    confidence_level: float
    n_resamples: int

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _group_by_speaker(
    speaker_ids: Sequence[str],
) -> tuple[list[str], dict[str, list[int]]]:
    groups: dict[str, list[int]] = defaultdict(list)
    for idx, spk in enumerate(speaker_ids):
        groups[spk].append(idx)
    unique_speakers = sorted(groups.keys())
    return unique_speakers, groups


def _resample_indices(
    speakers: list[str],
    groups: dict[str, list[int]],
    rng: np.random.Generator,
) -> np.ndarray:
    chosen = rng.choice(len(speakers), size=len(speakers), replace=True)
    indices: list[int] = []
    for i in chosen:
        indices.extend(groups[speakers[i]])
    return np.array(indices, dtype=np.intp)


def _percentile_ci(
    distribution: np.ndarray,
    confidence_level: float,
) -> tuple[float, float]:
    alpha = 1.0 - confidence_level
    lower = float(np.percentile(distribution, 100 * alpha / 2))
    upper = float(np.percentile(distribution, 100 * (1 - alpha / 2)))
    return lower, upper


def speaker_grouped_bootstrap(
    clip_ids: Sequence[str],
    labels: Sequence[str],
    scores: ArrayLike,
    speaker_ids: Sequence[str],
    *,
    metric_fn: Callable[..., float],
    metric_name: str,
    spec: BootstrapSpec,
    score_direction: str,
    threshold: float | None = None,
) -> BootstrapCI:
    scores_arr = np.asarray(scores, dtype=np.float64)
    labels_arr = np.array(labels)
    clip_ids_arr = np.array(clip_ids)
    speaker_ids_list = list(speaker_ids)
    n = len(clip_ids)

    if n == 0:
        raise ValueError("cannot bootstrap with zero clips")

    unique_speakers, groups = _group_by_speaker(speaker_ids_list)
    if len(unique_speakers) < 2:
        raise ValueError(
            f"bootstrap needs at least 2 speakers, got {len(unique_speakers)}"
        )

    kwargs: dict[str, Any] = {"score_direction": score_direction}
    if threshold is not None:
        kwargs["threshold"] = threshold

    point_estimate = float(metric_fn(
        list(clip_ids_arr), list(labels_arr), scores_arr, **kwargs,
    ))

    rng = np.random.default_rng(spec.seed)
    boot_values = np.empty(spec.n_resamples, dtype=np.float64)

    for b in range(spec.n_resamples):
        idx = _resample_indices(unique_speakers, groups, rng)
        boot_values[b] = metric_fn(
            list(clip_ids_arr[idx]),
            list(labels_arr[idx]),
            scores_arr[idx],
            **kwargs,
        )

    ci_lower, ci_upper = _percentile_ci(boot_values, spec.confidence_level)

    return BootstrapCI(
        metric=metric_name,
        point_estimate=point_estimate,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        confidence_level=spec.confidence_level,
        n_resamples=spec.n_resamples,
    )


def paired_bootstrap(
    clip_ids: Sequence[str],
    labels: Sequence[str],
    scores_a: ArrayLike,
    scores_b: ArrayLike,
    speaker_ids: Sequence[str],
    *,
    metric_fn: Callable[..., float],
    metric_name: str,
    candidate_a: str,
    candidate_b: str,
    spec: BootstrapSpec,
    score_direction: str,
    threshold_a: float | None = None,
    threshold_b: float | None = None,
) -> PairedDifference:
    scores_a_arr = np.asarray(scores_a, dtype=np.float64)
    scores_b_arr = np.asarray(scores_b, dtype=np.float64)
    labels_arr = np.array(labels)
    clip_ids_arr = np.array(clip_ids)
    speaker_ids_list = list(speaker_ids)
    n = len(clip_ids)

    if n == 0:
        raise ValueError("cannot bootstrap with zero clips")

    unique_speakers, groups = _group_by_speaker(speaker_ids_list)
    if len(unique_speakers) < 2:
        raise ValueError(
            f"paired bootstrap needs at least 2 speakers, got {len(unique_speakers)}"
        )

    kwargs_a: dict[str, Any] = {"score_direction": score_direction}
    kwargs_b: dict[str, Any] = {"score_direction": score_direction}
    if threshold_a is not None:
        kwargs_a["threshold"] = threshold_a
    if threshold_b is not None:
        kwargs_b["threshold"] = threshold_b

    point_a = float(metric_fn(
        list(clip_ids_arr), list(labels_arr), scores_a_arr, **kwargs_a,
    ))
    point_b = float(metric_fn(
        list(clip_ids_arr), list(labels_arr), scores_b_arr, **kwargs_b,
    ))
    point_diff = point_a - point_b

    rng = np.random.default_rng(spec.seed)
    diffs = np.empty(spec.n_resamples, dtype=np.float64)

    for b in range(spec.n_resamples):
        idx = _resample_indices(unique_speakers, groups, rng)
        val_a = metric_fn(
            list(clip_ids_arr[idx]), list(labels_arr[idx]),
            scores_a_arr[idx], **kwargs_a,
        )
        val_b = metric_fn(
            list(clip_ids_arr[idx]), list(labels_arr[idx]),
            scores_b_arr[idx], **kwargs_b,
        )
        diffs[b] = val_a - val_b

    ci_lower, ci_upper = _percentile_ci(diffs, spec.confidence_level)

    return PairedDifference(
        metric=metric_name,
        candidate_a=candidate_a,
        candidate_b=candidate_b,
        point_difference=point_diff,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        confidence_level=spec.confidence_level,
        n_resamples=spec.n_resamples,
    )


@dataclass(frozen=True)
class EerPlan:
    """Score ordering reused across resamples (it does not depend on the weights)."""

    group_end: np.ndarray
    is_spoof: np.ndarray
    speaker: np.ndarray


def eer_plan(scores: np.ndarray, is_spoof: np.ndarray, speaker_idx: np.ndarray) -> EerPlan:
    """Sort the clips by score once, keeping each clip's class and speaker."""

    order = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[order]
    group_end = np.append(np.flatnonzero(np.diff(sorted_scores)), scores.size - 1)
    return EerPlan(
        group_end=group_end,
        is_spoof=is_spoof[order].astype(np.int64),
        speaker=speaker_idx[order],
    )


def weighted_eer(plan: EerPlan, speaker_weights: np.ndarray) -> float:
    """EER of the clips weighted by their speaker's draw count.

    The same construction as ``metrics.compute_eer`` on integer counts, so for
    integer weights it equals ``compute_eer`` on the clips repeated by weight.
    Returns NaN when either class has zero weight.
    """

    weight = speaker_weights[plan.speaker]
    spoof_cum = np.cumsum(weight * plan.is_spoof)[plan.group_end]
    all_cum = np.cumsum(weight)[plan.group_end]
    tp = np.concatenate(([0], spoof_cum))
    fp = np.concatenate(([0], all_cum - spoof_cum))
    n_spoof = int(tp[-1])
    n_bonafide = int(fp[-1])
    if n_spoof == 0 or n_bonafide == 0:
        return float("nan")

    gap = (n_spoof - tp) * n_bonafide - fp * n_spoof
    k = int(np.argmax(gap <= 0))
    fpr = fp / n_bonafide
    if gap[k] == 0:
        return float(fpr[k])
    fnr = (n_spoof - tp) / n_spoof
    before, after = fnr[k - 1] - fpr[k - 1], fnr[k] - fpr[k]
    weight_k = before / (before - after)
    return float(fpr[k - 1] + weight_k * (fpr[k] - fpr[k - 1]))


def grouped_eer_bootstrap(
    labels: Sequence[str],
    scores: ArrayLike,
    speaker_ids: Sequence[str],
    *,
    spec: BootstrapSpec,
    finite_draws: bool = False,
) -> BootstrapCI:
    """Speaker-grouped percentile interval for EER.

    Gives the same result as ``speaker_grouped_bootstrap`` with an EER metric
    function: the same speaker draws from the same seed, and the same value for
    each draw. It sorts the scores once instead of once per resample. Scores must
    follow ``scoring.SCORE_DIRECTION``.

    A draw that holds only one class has no EER. By default it makes both bounds
    NaN. With ``finite_draws`` the percentiles are taken over the other draws and
    their number is returned in ``n_valid_resamples``. ``speaker_ids`` may hold
    any group to resample, such as source recordings.
    """

    scores_arr = np.asarray(scores, dtype=np.float64)
    if not len(labels) == len(scores_arr) == len(speaker_ids):
        raise ValueError(
            f"labels, scores and speaker_ids must have equal length, got "
            f"{len(labels)}, {len(scores_arr)} and {len(speaker_ids)}"
        )
    if len(labels) == 0:
        raise ValueError("cannot bootstrap with zero clips")
    unknown = sorted(set(labels) - set(VALID_LABELS))
    if unknown:
        raise ValueError(f"labels must be one of {sorted(VALID_LABELS)}, got {unknown}")
    speakers = sorted(set(speaker_ids))
    if len(speakers) < 2:
        raise ValueError(f"bootstrap needs at least 2 speakers, got {len(speakers)}")

    speaker_index = {speaker: i for i, speaker in enumerate(speakers)}
    speaker_idx = np.array([speaker_index[s] for s in speaker_ids], dtype=np.intp)
    is_spoof = np.array([label == "spoof" for label in labels], dtype=bool)

    if is_spoof.all() or not is_spoof.any():
        point_estimate = float("nan")
    else:
        point_estimate = compute_eer(scores_arr[~is_spoof], scores_arr[is_spoof]).eer

    plan = eer_plan(scores_arr, is_spoof, speaker_idx)
    rng = np.random.default_rng(spec.seed)
    boot_values = np.empty(spec.n_resamples, dtype=np.float64)
    for b in range(spec.n_resamples):
        chosen = rng.choice(len(speakers), size=len(speakers), replace=True)
        boot_values[b] = weighted_eer(plan, np.bincount(chosen, minlength=len(speakers)))

    n_valid: int | None = None
    if finite_draws:
        boot_values = boot_values[np.isfinite(boot_values)]
        n_valid = int(boot_values.size)
    if boot_values.size:
        ci_lower, ci_upper = _percentile_ci(boot_values, spec.confidence_level)
    else:
        ci_lower = ci_upper = float("nan")
    return BootstrapCI(
        metric="eer",
        point_estimate=point_estimate,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        confidence_level=spec.confidence_level,
        n_resamples=spec.n_resamples,
        n_valid_resamples=n_valid,
    )
