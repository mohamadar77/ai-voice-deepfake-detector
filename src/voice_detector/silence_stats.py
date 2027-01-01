"""Statistics for the silence probes (#84): no audio, no torch.

Per-group metrics with speaker-grouped bootstrap intervals, each model's own
false-alarm point (chosen once, on the natural clips), paired differences and
design 5.1's readings. WP3c reuses these for the E1 against E2 comparison.

Every value is a fraction (0.03 is 3 EER points). *Paired* means both
conditions are scored on the same clips and every resample draws the same
speakers for both, so a difference between two conditions is resampled as a
difference, not as two independent numbers.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from voice_detector.bootstrap import eer_plan, weighted_eer
from voice_detector.eval_supplementary import resample_weights, resampled_metrics
from voice_detector.metrics import evaluate_clip_scores, threshold_at_target_fpr
from voice_detector.scoring import SCORE_DIRECTION, decide_spoof

POOLED = "pooled"
BONAFIDE = "bonafide"
# A report name and the name ``resampled_metrics`` gives the same metric.
RESAMPLED = {
    "eer": "eer",
    "false_alarm_rate": "human_false_positive_rate",
    "detection_rate": "synthetic_detection_rate",
}
RATES = ("false_alarm_rate", "detection_rate")
_CHUNK = 500  # resamples of a median held in memory at once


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


@dataclass(frozen=True)
class Bootstrap:
    n_resamples: int
    seed: int
    confidence_level: float


def _speaker_index(clips: Clips) -> tuple[np.ndarray, int]:
    speakers = sorted(set(clips.speakers))
    index = {s: i for i, s in enumerate(speakers)}
    return np.array([index[s] for s in clips.speakers], dtype=np.int64), len(speakers)


class Resampler:
    """The resamples of one :class:`Bootstrap`, computed once per distinct input.

    Every interval and every paired difference of the same scores reads the same
    array, so they cannot disagree. Each resample draws the clips' speakers with
    replacement; with fewer than two speakers there is none.
    """

    def __init__(self, boot: Bootstrap) -> None:
        self.boot = boot
        self._weights: dict[int, np.ndarray] = {}
        self._cache: dict[tuple, Any] = {}

    def _draws(self, n_speakers: int) -> np.ndarray:
        if n_speakers not in self._weights:
            self._weights[n_speakers] = resample_weights(
                n_speakers, self.boot.n_resamples, self.boot.seed
            )
        return self._weights[n_speakers]

    def metric(
        self, clips: Clips, scores: np.ndarray, name: str, threshold: float = 0.0
    ) -> tuple[float, np.ndarray]:
        """``(point, value on every resample)`` of ``eer`` or a rate at ``threshold``.

        ``scores`` are finite and aligned with ``clips``. NaN marks a value that
        a missing class leaves undefined.
        """

        if not clips.ids:
            return float("nan"), np.array([])
        spoof = clips.is_spoof
        speaker_idx, n_speakers = _speaker_index(clips)
        threshold = 0.0 if name == "eer" else float(threshold)
        key = (name, threshold, n_speakers, speaker_idx.tobytes(), spoof.tobytes())
        key += (scores.tobytes(),)
        if key not in self._cache:
            if name == "eer":
                point = eer(scores, spoof)
            else:
                value = rates(scores, spoof, threshold)[name]
                point = float("nan") if value is None else value
            draws = np.array([])
            if n_speakers > 1:
                column = RESAMPLED[name]
                draws = resampled_metrics(
                    scores, spoof, speaker_idx, threshold, self._draws(n_speakers), (column,)
                )[column]
            self._cache[key] = (point, draws)
        return self._cache[key]

    def median(self, clips: Clips, values: np.ndarray, member: np.ndarray) -> np.ndarray:
        """The median of the ``member`` clips' values on every resample of ``clips``.

        A resample's median is ``np.median`` of the clips repeated by their
        speaker's draw count; NaN if it draws no member.
        """

        speaker_idx, n_speakers = _speaker_index(clips)
        if n_speakers < 2 or not member.any():
            return np.array([])
        order = np.argsort(values[member], kind="mergesort")
        ordered, speaker = values[member][order], speaker_idx[member][order]
        key = ("median", n_speakers, speaker.tobytes(), ordered.tobytes())
        if key not in self._cache:
            weights = self._draws(n_speakers)
            out = np.full(len(weights), np.nan)
            for start in range(0, len(weights), _CHUNK):
                below = np.cumsum(weights[start : start + _CHUNK][:, speaker], axis=1)
                total = below[:, -1]
                drawn = total > 0
                low = (below <= ((total - 1) // 2)[:, None]).sum(axis=1)
                high = (below <= (total // 2)[:, None]).sum(axis=1)
                chunk = out[start : start + _CHUNK]
                chunk[drawn] = (ordered[low[drawn]] + ordered[high[drawn]]) / 2.0
            self._cache[key] = out
        return self._cache[key]

    def interval(self, draws: np.ndarray) -> dict[str, Any]:
        """The percentile interval over the resamples that have a value."""

        valid = draws[np.isfinite(draws)]
        alpha = 1.0 - self.boot.confidence_level
        return {
            "ci_lower": float(np.percentile(valid, 100 * alpha / 2)) if valid.size else None,
            "ci_upper": float(np.percentile(valid, 100 * (1 - alpha / 2))) if valid.size else None,
            "n_valid_resamples": int(valid.size),
        }


def paired_difference(
    clips: Clips,
    minuend: Mapping[str, float | None],
    subtrahend: Mapping[str, float | None],
    boot: Bootstrap | Resampler,
    *,
    metric: str = "eer",
    threshold: float = 0.0,
) -> dict[str, Any]:
    """``metric``(minuend) − ``metric``(subtrahend) with a paired speaker-grouped interval.

    ``metric`` is ``eer``, or a rate at ``threshold``. A clip whose score is None
    on either side (an edges-left-out score with no window left) is left out of
    both sides, so the two values are over the same clips; ``n_excluded`` counts
    the missing scores of each side.

    Resamples draw only speakers with at least one paired clip, and
    ``n_speakers`` counts those (``group_metrics`` counts every speaker of the
    group). With fewer than two there is no interval. A paired speaker may hold
    one class only, so this is not a count of speakers with spoof clips.
    """

    resampler = boot if isinstance(boot, Resampler) else Resampler(boot)
    both = [scores_of(clips, values) for values in (minuend, subtrahend)]
    keep = np.isfinite(both[0]) & np.isfinite(both[1])
    paired = clips.where(keep)
    sides = [resampler.metric(paired, values[keep], metric, threshold) for values in both]
    interval = resampler.interval(sides[0][1] - sides[1][1])
    return {
        "difference": finite(sides[0][0] - sides[1][0]),
        **interval,
        "n_speakers": len(set(paired.speakers)),
        "n_clips": len(clips.ids),
        "n_paired": int(keep.sum()),
        "n_excluded": {
            "minuend": int((~np.isfinite(both[0])).sum()),
            "subtrahend": int((~np.isfinite(both[1])).sum()),
        },
    }


def combined_difference(
    clips: Clips,
    terms: Sequence[tuple[float, Mapping[str, float | None], str, float]],
    boot: Bootstrap | Resampler,
) -> dict[str, Any]:
    """Σ weight × metric(scores), with a paired speaker-grouped interval (WP3c).

    ``terms`` are ``(weight, scores, metric, threshold)``; ``metric`` is ``eer``
    or a rate at ``threshold`` (each model keeps its own). Every term is computed
    on the same clips, those with a finite score in every term, so every term
    has the same speakers and reads the same resample rows: the combination is
    resampled as one value. With two terms of weights +1 and −1 this is
    :func:`paired_difference`. ``n_excluded`` counts each term's missing scores.
    """

    resampler = boot if isinstance(boot, Resampler) else Resampler(boot)
    values = [scores_of(clips, scores) for _, scores, _, _ in terms]
    keep = np.ones(len(clips.ids), dtype=bool)
    for value in values:
        keep &= np.isfinite(value)
    paired = clips.where(keep)
    point, draws = 0.0, None
    for (weight, _, metric, threshold), value in zip(terms, values, strict=True):
        p, d = resampler.metric(paired, value[keep], metric, threshold)
        point += weight * p
        draws = weight * d if draws is None else draws + weight * d
    interval = resampler.interval(np.array([]) if draws is None else draws)
    return {
        "difference": finite(point),
        **interval,
        "n_speakers": len(set(paired.speakers)),
        "n_clips": len(clips.ids),
        "n_paired": int(keep.sum()),
        "n_excluded": [int((~np.isfinite(value)).sum()) for value in values],
    }


def tone_contrast(
    clips: Clips,
    fake: Mapping[str, float],
    real: Mapping[str, float],
    *,
    threshold: float,
    boot: Bootstrap | Resampler,
) -> dict[str, Any]:
    """Fake room tone minus real room tone on EER, false alarms and detection (H7)."""

    return {
        metric: paired_difference(clips, fake, real, boot, metric=metric, threshold=threshold)
        for metric in ("eer", *RATES)
    }


def group_metrics(
    clips: Clips,
    scores: Mapping[str, float],
    natural: Mapping[str, float],
    *,
    own: float,
    frozen: float,
    boot: Bootstrap | Resampler,
) -> dict[str, Any]:
    """One condition on one group: values, intervals and differences from natural.

    A group with no clip, or with one class only, reports None for what it
    cannot give.
    """

    resampler = boot if isinstance(boot, Resampler) else Resampler(boot)
    values = scores_of(clips, scores)
    spoof = clips.is_spoof
    shift = values - scores_of(clips, natural)
    labels = ["spoof" if s else "bonafide" for s in spoof]

    def speakers_of(member: np.ndarray) -> int:
        return len(set(clips.where(member).speakers))

    def measured(threshold: float) -> Any:
        if not clips.ids:
            return None
        return evaluate_clip_scores(
            list(clips.ids), labels, values, threshold=threshold, score_direction=SCORE_DIRECTION
        )

    def at(threshold: float, got: Any) -> dict[str, Any]:
        cells = ("tn", "fp", "fn", "tp")
        out: dict[str, Any] = {
            "confusion": {c: 0 if got is None else getattr(got.confusion, c) for c in cells},
            "false_alarm_rate": None if got is None else got.human_false_positive_rate,
            "detection_rate": None if got is None else got.synthetic_detection_rate,
            "balanced_accuracy": None if got is None else got.balanced_accuracy,
            "macro_f1": None if got is None else got.macro_f1,
        }
        for name in RATES:
            draws = resampler.metric(clips, values, name, threshold)[1]
            out[f"{name}_interval"] = resampler.interval(draws)
        return out

    def from_natural(metric: str, threshold: float = 0.0) -> dict[str, Any]:
        return paired_difference(
            clips, scores, natural, resampler, metric=metric, threshold=threshold
        )

    point, draws = resampler.metric(clips, values, "eer")
    at_own, at_frozen = measured(own), measured(frozen)
    classes = {"bonafide": ~spoof, "spoof": spoof}
    return {
        "n_clips": len(clips.ids),
        "n_bonafide": int((~spoof).sum()),
        "n_spoof": int(spoof.sum()),
        "n_speakers": len(set(clips.speakers)),
        "n_speakers_bonafide": speakers_of(~spoof),
        "n_speakers_spoof": speakers_of(spoof),
        "eer": finite(point),
        "eer_interval": resampler.interval(draws),
        "roc_auc": None if at_own is None else at_own.roc_auc,
        "at_own_5pct_point": at(own, at_own),
        "at_frozen_threshold": at(frozen, at_frozen),
        "median_score_shift": {
            label: finite(float(np.median(shift[member]))) if member.any() else None
            for label, member in classes.items()
        },
        "median_score_shift_interval": {
            label: resampler.interval(resampler.median(clips, shift, member))
            for label, member in classes.items()
        },
        "minus_natural": {
            "eer": from_natural("eer"),
            "at_own_5pct_point": {name: from_natural(name, own) for name in RATES},
            "at_frozen_threshold": {name: from_natural(name, frozen) for name in RATES},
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
    boot: Bootstrap | Resampler,
) -> dict[str, Any]:
    """Every group of :func:`group_metrics`, and the bona fide clips alone."""

    kwargs = {"own": own, "frozen": frozen, "boot": boot}
    out = every_group(clips, group_metrics, scores, natural, **kwargs)
    bona = clips.where(~clips.is_spoof)
    out[BONAFIDE] = group_metrics(bona, scores, natural, **kwargs)
    return out
