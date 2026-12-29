"""Statistics for the silence probes (#84): no audio, no torch.

Per-group metrics, each model's own false-alarm point (chosen once, on the
natural clips), paired speaker-grouped bootstrap intervals and design 5.1's
readings. WP3c reuses these for the E1 against E2 comparison.

Every value is a fraction (0.03 is 3 EER points). *Paired* means both
conditions are scored on the same clips and every resample draws the same
speakers for both, so a difference between two conditions is resampled as a
difference, not as two independent numbers.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from voice_detector.bootstrap import eer_plan, weighted_eer
from voice_detector.eval_supplementary import resample_weights, resampled_metrics
from voice_detector.metrics import threshold_at_target_fpr
from voice_detector.scoring import SCORE_DIRECTION, decide_spoof

POOLED = "pooled"
BONAFIDE = "bonafide"


@dataclass(frozen=True)
class Clips:
    """The clips one statistic reads, in a fixed order, with their speakers."""

    ids: tuple[str, ...]
    groups: tuple[str, ...]
    speakers: tuple[str, ...]

    @property
    def is_spoof(self) -> np.ndarray:
        return np.array([g != BONAFIDE for g in self.groups], dtype=bool)

    def attacks(self) -> list[str]:
        return sorted({g for g in self.groups if g != BONAFIDE})

    def where(self, keep: np.ndarray) -> Clips:
        return Clips(
            tuple(c for c, k in zip(self.ids, keep, strict=True) if k),
            tuple(g for g, k in zip(self.groups, keep, strict=True) if k),
            tuple(s for s, k in zip(self.speakers, keep, strict=True) if k),
        )

    def group(self, name: str) -> Clips:
        """Pooled: every clip. An attack: bona fide clips plus that attack's."""

        if name == POOLED:
            return self
        return self.where(np.array([g in (BONAFIDE, name) for g in self.groups]))


def scores_of(clips: Clips, values: Mapping[str, float | None]) -> np.ndarray:
    return np.array(
        [np.nan if values[c] is None else values[c] for c in clips.ids], dtype=np.float64
    )


def eer(scores: np.ndarray, is_spoof: np.ndarray) -> float:
    """Clip-level EER (``metrics.compute_eer``'s construction); NaN without both classes."""

    plan = eer_plan(scores, is_spoof, np.zeros(scores.size, dtype=np.int64))
    return weighted_eer(plan, np.ones(1, dtype=np.int64))


def own_threshold(clips: Clips, natural: Mapping[str, float], target_fpr: float) -> float:
    """A model's own point: at most ``target_fpr`` of natural bona fide clips flagged.

    Computed once, on the natural clips, and then held fixed in every condition.
    """

    return threshold_at_target_fpr(
        list(clips.ids),
        ["bonafide" if g == BONAFIDE else "spoof" for g in clips.groups],
        scores_of(clips, natural),
        target_fpr=target_fpr,
        score_direction=SCORE_DIRECTION,
    ).threshold


def rates(scores: np.ndarray, is_spoof: np.ndarray, threshold: float) -> dict[str, Any]:
    flagged = np.asarray(decide_spoof(scores, threshold), dtype=bool)
    n_b, n_s = int((~is_spoof).sum()), int(is_spoof.sum())
    return {
        "false_alarm_rate": float(flagged[~is_spoof].mean()) if n_b else None,
        "detection_rate": float(flagged[is_spoof].mean()) if n_s else None,
    }


def finite(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


def group_metrics(
    clips: Clips,
    scores: Mapping[str, float],
    natural: Mapping[str, float],
    *,
    own: float,
    frozen: float,
) -> dict[str, Any]:
    """EER, rates at both thresholds and the median shift from natural, for one group."""

    values = scores_of(clips, scores)
    spoof = clips.is_spoof
    shift = values - scores_of(clips, natural)
    return {
        "n_clips": len(clips.ids),
        "n_bonafide": int((~spoof).sum()),
        "n_spoof": int(spoof.sum()),
        "n_speakers": len(set(clips.speakers)),
        "eer": finite(eer(values, spoof)),
        "at_own_5pct_point": rates(values, spoof, own),
        "at_frozen_threshold": rates(values, spoof, frozen),
        "median_score_shift": {
            "bonafide": finite(float(np.median(shift[~spoof]))) if (~spoof).any() else None,
            "spoof": finite(float(np.median(shift[spoof]))) if spoof.any() else None,
        },
    }


@dataclass(frozen=True)
class Bootstrap:
    n_resamples: int
    seed: int
    confidence_level: float


def paired_difference(
    clips: Clips,
    minuend: Mapping[str, float | None],
    subtrahend: Mapping[str, float | None],
    boot: Bootstrap,
) -> dict[str, Any]:
    """EER(minuend) − EER(subtrahend) with a paired speaker-grouped percentile interval.

    A clip whose score is None on either side (an edges-left-out score with no
    window left) is left out of both sides, so the two EERs are over the same
    clips; ``n_excluded`` counts the missing scores of each side.

    Resamples draw only speakers with at least one paired clip, and
    ``n_speakers`` counts those (``group_metrics`` counts every speaker of the
    group). With fewer than two there is no interval. A paired speaker may hold
    one class only, so this is not a count of speakers with spoof clips.
    """

    both = [scores_of(clips, values) for values in (minuend, subtrahend)]
    keep = np.isfinite(both[0]) & np.isfinite(both[1])
    paired = clips.where(keep)
    speakers = sorted(set(paired.speakers))
    index = {s: i for i, s in enumerate(speakers)}
    speaker_idx = np.array([index[s] for s in paired.speakers], dtype=np.int64)
    weights = (
        resample_weights(len(speakers), boot.n_resamples, boot.seed) if len(speakers) > 1 else None
    )
    sides = []
    for scores in (values[keep] for values in both):
        point = eer(scores, paired.is_spoof) if keep.any() else float("nan")
        resampled = np.array([])
        if weights is not None:
            resampled = resampled_metrics(
                scores, paired.is_spoof, speaker_idx, 0.0, weights, ("eer",)
            )["eer"]
        sides.append((point, resampled))
    point = sides[0][0] - sides[1][0]
    diffs = sides[0][1] - sides[1][1]
    valid = diffs[np.isfinite(diffs)]
    alpha = 1.0 - boot.confidence_level
    return {
        "difference": finite(point),
        "ci_lower": float(np.percentile(valid, 100 * alpha / 2)) if valid.size else None,
        "ci_upper": float(np.percentile(valid, 100 * (1 - alpha / 2))) if valid.size else None,
        "n_valid_resamples": int(valid.size),
        "n_speakers": len(speakers),
        "n_clips": len(clips.ids),
        "n_paired": int(keep.sum()),
        "n_excluded": {
            "minuend": int((~np.isfinite(both[0])).sum()),
            "subtrahend": int((~np.isfinite(both[1])).sum()),
        },
    }


def reading(reliance: Mapping[str, Mapping[str, Any]], limits: Any) -> dict[str, Any]:
    """Design 5.1: large, small or inconclusive, from pooled and per-attack reliance.

    Large: pooled ``>= large_pooled`` with lower bound ``> large_pooled_lower``, or
    one attack ``>= large_attack`` with lower bound ``> large_attack_lower``.
    Small: pooled upper bound ``<= small_pooled_upper`` and every attack
    ``<= small_attack``. A missing value cannot satisfy either.
    """

    def ok(value: Any) -> bool:
        return value is not None and np.isfinite(value)

    pooled = reliance[POOLED]
    attacks = {k: v for k, v in reliance.items() if k != POOLED}
    large_pooled = (
        ok(pooled["difference"])
        and ok(pooled["ci_lower"])
        and pooled["difference"] >= limits.large_pooled
        and pooled["ci_lower"] > limits.large_pooled_lower
    )
    large_attacks = sorted(
        name
        for name, r in attacks.items()
        if ok(r["difference"])
        and ok(r["ci_lower"])
        and r["difference"] >= limits.large_attack
        and r["ci_lower"] > limits.large_attack_lower
    )
    small = (
        ok(pooled["ci_upper"])
        and pooled["ci_upper"] <= limits.small_pooled_upper
        and bool(attacks)
        and all(
            ok(r["difference"]) and r["difference"] <= limits.small_attack for r in attacks.values()
        )
    )
    if large_pooled or large_attacks:
        verdict = "large"
    elif small:
        verdict = "small"
    else:
        verdict = "inconclusive"
    return {"reading": verdict, "large_pooled": large_pooled, "large_attacks": large_attacks}


def column_means(
    clips: Clips, means: Mapping[str, tuple[float | None, float | None]]
) -> dict[str, Any]:
    """Mean edge-column and speech-column score per group of clips (natural)."""

    out: dict[str, Any] = {}
    for name in (BONAFIDE, *clips.attacks()):
        members = [c for c, g in zip(clips.ids, clips.groups, strict=True) if g == name]
        edge = [means[c][0] for c in members if means[c][0] is not None]
        speech = [means[c][1] for c in members if means[c][1] is not None]
        out[name] = {
            "edge_column_mean": float(np.mean(edge)) if edge else None,
            "speech_column_mean": float(np.mean(speech)) if speech else None,
            "n_clips_with_edges": len(edge),
            "n_clips": len(members),
        }
    return out


def groups_of(clips: Clips) -> list[str]:
    return [POOLED, *clips.attacks()]


def every_group(clips: Clips, fn: Any, *args: Any, **kwargs: Any) -> dict[str, Any]:
    return {name: fn(clips.group(name), *args, **kwargs) for name in groups_of(clips)}


def by_group_metrics(
    clips: Clips,
    scores: Mapping[str, float],
    natural: Mapping[str, float],
    *,
    own: float,
    frozen: float,
) -> dict[str, Any]:
    out = every_group(clips, group_metrics, scores, natural, own=own, frozen=frozen)
    # The bona fide group alone, for its false-alarm rates and shift.
    bona = clips.where(~clips.is_spoof)
    out[BONAFIDE] = group_metrics(bona, scores, natural, own=own, frozen=frozen)
    return out
