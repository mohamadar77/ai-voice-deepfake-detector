"""``check-treatment``: what the treated training windows carry (design 6.1, #84).

It decodes development ``select`` and train audio, makes the windows training
would make, and measures five values on each: the leading, trailing and total
non-speech share, the tiles per window and whether speech is cut at the window's
edge. It trains and scores no CNN.

One run counts (revision 2 section 3.1). The run counts from the single write
that puts its result into its attempt record; before that nothing is written or
shown. The records live in the user's state folder, not in an output folder, so
that a new folder does not start again. Nothing here imports torch.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import platform
import re
import socket
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from voice_detector import edge_policy as ep
from voice_detector import silence_probes as sp
from voice_detector.crop_policy import crop_rng
from voice_detector.silence_store import ProbeRefused, atomic_write, canonical_json

SETTINGS_VERSION = "check-treatment-v1"
REPORT_VERSION = "check-treatment-report-v1"
ATTEMPT_VERSION = "check-treatment-attempt-v1"
SPLITS = ("train", "select")
VALUES = ("lead_share", "trail_share", "total_share", "tiles", "cut_at_edge")
SHARES = VALUES[:3]
BONAFIDE = "bonafide"
MIN_SMOKE_CLIPS = 2
_ATTEMPT_FILE = re.compile(r"[0-9a-f]{32}\.json")
# One folder holds every attempt of the 6.1 check, whatever the manifest: a new
# manifest is a changed input, not a fresh count. Earlier code kept one folder per
# manifest hash; such a folder is refused, never merged.
RECORDS_FOLDER = "design-6.1"
_OLD_FOLDER = re.compile(r"[0-9a-f]{64}")
# The recorded input hashes a restart or rerun must match ("the same settings",
# revision 2 section 3.1). The catalog file's own hash is recorded but not
# compared: rebuilding an identical manifest changes its bytes (build time,
# commit, local paths). ``catalog_rows`` stands in for it: the rows that are read.
COMPARED_INPUTS = (
    "check_treatment",
    "edge_policy",
    "robustness_spec",
    "cnn_study",
    "reservation",
    "catalog_rows",
    "manifest",
)
_SETTINGS_KEYS = (
    "version",
    "declared_on",
    "run_seeds",
    "epochs",
    "trim_top_db",
    "baseline",
    "limits",
    "diagnostics",
)
# Every fixed word of a report, so that preflight can refuse a host of that name
# before the run. A test builds a report and fails if a word is missing.
REPORT_WORDS = """
    attempts attack_filler_level_auc background_percentile band_edges_hz baseline bonafide
    class_weight balanced lbfgs clips counted crossfade_seconds cut_at_edge cut_rate declared_on
    detected_minus_recorded_share diagnostics epochs failed filler_detected
    filler_level_minus_core_background_db filler_level_minus_unit_peak_db
    code_state_after_scoring clean commit floor_dbfs frame_length
    git_commit hardware hop_length kept_whole
    lead_share level_dbfs limits loop_rate max_iter mean n_excluded n_iter converged natural
    other_versions passed peak_dbfs per_epoch pool pooled provenance reason record_based reported
    results run_id run_seeds schema_version seconds select settings_sha256 sha256 short_core
    solver started_at state status tiles total_share trail_share train treated treatment_version
    trim_top_db versions complete check-treatment-report-v1 edge-policy-v1 cpu_count cpu_model
    system machine python numpy librosa scikit-learn band_db n_segments n_windows started share_auc
    length_auc eer_pooled eer_attack n_bonafide n_spoof C groups true false null unknown
    check_treatment edge_policy robustness_spec cnn_study reservation catalog catalog_rows
    manifest
    tiles_mean segments_per_group_and_side segment_seconds_quantiles label total_seconds
    q00 q10 q25 q50 q75 q90 q100 lead trail
"""


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CheckSettings:
    run_seeds: tuple[int, ...]
    epochs: tuple[int, ...]
    trim_top_db: tuple[float, ...]
    lr_c: float
    lr_solver: str
    lr_max_iter: int
    lr_class_weight: str
    share_auc: tuple[float, float]
    length_auc: tuple[float, float]
    eer_pooled: float
    eer_attack: float
    frame_length: int
    hop_length: int
    background_percentile: float
    band_edges_hz: tuple[float, ...]
    floor_dbfs: float
    raw: Mapping[str, Any] = field(compare=False, default_factory=dict)


def load_check_settings(path: Path) -> CheckSettings:
    """Read ``check_treatment.yaml``; refuse anything missing or undeclared."""

    from voice_detector.evaluation import load_evaluation_spec

    def section(value: Any, name: str, keys: Sequence[str]) -> Mapping[str, Any]:
        if not isinstance(value, dict) or set(value) != set(keys):
            raise ValueError(f"{name} needs exactly these keys: {', '.join(keys)}")
        return value

    try:
        raw = load_evaluation_spec(Path(path))
        if not isinstance(raw, dict) or raw.get("version") != SETTINGS_VERSION:
            raise ValueError(f"version must be {SETTINGS_VERSION}")
        section(raw, "check_treatment", _SETTINGS_KEYS)
        lr = section(raw["baseline"], "baseline", ("C", "solver", "max_iter", "class_weight"))
        limits = section(
            raw["limits"], "limits", ("share_auc", "length_auc", "eer_pooled", "eer_attack")
        )
        diag = section(
            raw["diagnostics"],
            "diagnostics",
            (
                "frame_length",
                "hop_length",
                "background_percentile",
                "band_edges_hz",
                "floor_dbfs",
            ),
        )

        def number(value: Any, name: str, *, whole: bool = False) -> Any:
            kinds = (int,) if whole else (int, float)
            if isinstance(value, bool) or not isinstance(value, kinds) or not np.isfinite(value):
                raise ValueError(f"{name} must be {'an integer' if whole else 'a number'}")
            return value

        def numbers(value: Any, name: str, *, whole: bool = False) -> list[Any]:
            if not isinstance(value, list) or not value:
                raise ValueError(f"{name} must be a list")
            values = [number(v, name, whole=whole) for v in value]
            if len(set(values)) != len(values):
                raise ValueError(f"{name} must hold different values")
            return values

        numbers(raw["run_seeds"], "run_seeds", whole=True)
        numbers(raw["epochs"], "epochs", whole=True)
        numbers(raw["trim_top_db"], "trim_top_db")
        numbers(diag["band_edges_hz"], "band_edges_hz")
        number(lr["C"], "C")
        number(lr["max_iter"], "max_iter", whole=True)
        number(limits["eer_pooled"], "eer_pooled")
        number(limits["eer_attack"], "eer_attack")
        for key in ("frame_length", "hop_length"):
            number(diag[key], key, whole=True)
        for key in ("background_percentile", "floor_dbfs"):
            number(diag[key], key)
        for key in ("share_auc", "length_auc"):
            low, high = numbers(limits[key], f"limits.{key}")
            if not 0 <= low < high <= 1:
                raise ValueError(f"limits.{key} must be two fractions, low then high")
        return CheckSettings(
            run_seeds=tuple(int(s) for s in raw["run_seeds"]),
            epochs=tuple(int(e) for e in raw["epochs"]),
            trim_top_db=tuple(float(v) for v in raw["trim_top_db"]),
            lr_c=float(lr["C"]),
            lr_solver=str(lr["solver"]),
            lr_max_iter=int(lr["max_iter"]),
            lr_class_weight=str(lr["class_weight"]),
            share_auc=tuple(float(v) for v in limits["share_auc"]),
            length_auc=tuple(float(v) for v in limits["length_auc"]),
            eer_pooled=float(limits["eer_pooled"]),
            eer_attack=float(limits["eer_attack"]),
            frame_length=int(diag["frame_length"]),
            hop_length=int(diag["hop_length"]),
            background_percentile=float(diag["background_percentile"]),
            band_edges_hz=tuple(float(v) for v in diag["band_edges_hz"]),
            floor_dbfs=float(diag["floor_dbfs"]),
            raw=raw,
        )
    except (ValueError, TypeError, OSError) as exc:
        raise ProbeRefused("check_settings_invalid", detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# One window
# ---------------------------------------------------------------------------


def trim_edges(unit: np.ndarray, trim: Any, sample_rate_hz: int) -> tuple[int, int, bool]:
    """``(leading, trailing, kept whole)`` samples the frozen trim rule would remove."""

    from voice_detector.exploration import _frozen_trim_edges

    start, stop, kept = _frozen_trim_edges(unit, sample_rate_hz=sample_rate_hz, trim=trim)
    return (0, 0, True) if kept else (start, unit.size - stop, False)


def tiled_edges(lead: int, trail: int, unit: int, length: int) -> tuple[int, int]:
    """Edge samples in ``length`` samples of the unit repeated, a partial copy included."""

    full, rest = divmod(length, unit)
    return (
        full * lead + min(lead, rest),
        full * trail + max(0, rest - (unit - trail)),
    )


def share_values(
    lead: int, trail: int, unit: int, length: int, cut: bool
) -> tuple[float, float, float, float, float]:
    """The five values of one window, from the unit's edges before tiling."""

    leading, trailing = tiled_edges(lead, trail, unit, length)
    return (
        leading / length,
        trailing / length,
        (leading + trailing) / length,
        length / unit,
        float(cut),
    )


@dataclass(frozen=True)
class Window:
    """One training window of a clip, treated or, for a short core, as ``crop-v2`` cuts it."""

    unit: np.ndarray
    core_start: int
    core_stop: int
    cut_at_edge: bool
    segment_loops: tuple[int, ...]


def training_window(
    waveform: np.ndarray,
    clip_id: str,
    seed: int,
    epoch: int,
    pool: ep.RoomTonePool,
    treatment: ep.TreatmentSettings,
) -> tuple[Window, bool]:
    """``(window, short core)`` for one clip, seed and epoch."""

    treated = ep.treat_window(waveform, ep.training_rng(seed, clip_id, epoch), pool, treatment)
    if treated.record is not None:
        record = treated.record
        return Window(
            treated.unit,
            record.core_start,
            record.core_stop,
            record.cut_at_edge,
            record.segment_loops,
        ), False
    length = treatment.window_samples
    unit, offset = ep.natural_unit(waveform, crop_rng(seed, clip_id, epoch), length)
    cut = ep.cut_edges(waveform, treatment)
    first, last = cut.lead.size, cut.lead.size + cut.core.size
    crossed = waveform.size > length and (first < offset < last or first < offset + length < last)
    start = min(max(first - offset, 0), unit.size)
    stop = min(max(last - offset, start), unit.size)
    return Window(unit, start, stop, crossed, ()), True


def frame_levels(samples: np.ndarray, settings: CheckSettings) -> np.ndarray:
    """RMS of each frame in dBFS, never below the floor; a short stretch is one frame."""

    floor = 10 ** (settings.floor_dbfs / 20)
    if samples.size < settings.frame_length:
        frames = samples[None, :]
    else:
        view = np.lib.stride_tricks.sliding_window_view(samples, settings.frame_length)
        frames = view[:: settings.hop_length]
    rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1))
    return 20 * np.log10(np.maximum(rms, floor))


def sound(samples: np.ndarray, settings: CheckSettings, sample_rate_hz: int) -> np.ndarray:
    """Level and mean power per band, in dB, of a stretch of non-speech."""

    floor = 10 ** (settings.floor_dbfs / 10)
    size = settings.frame_length
    padded = samples if samples.size >= size else np.pad(samples, (0, size - samples.size))
    frames = np.lib.stride_tricks.sliding_window_view(padded, size)[:: settings.hop_length]
    spectrum = np.abs(np.fft.rfft(frames * np.hanning(size), axis=1)) ** 2 / size
    power = spectrum.mean(axis=0)
    hz = np.fft.rfftfreq(size, 1 / sample_rate_hz)
    edges = settings.band_edges_hz
    bands = [
        10 * np.log10(max(float(power[(hz >= lo) & (hz <= hi)].mean()), floor))
        for lo, hi in zip(edges[:-1], edges[1:], strict=True)
    ]
    level = 10 * np.log10(max(float(np.mean(np.square(samples, dtype=np.float64))), floor))
    return np.array([level, *bands])


def _edges_of(samples: np.ndarray, lead: int, trail: int) -> np.ndarray:
    return np.concatenate([samples[:lead], samples[samples.size - trail :]])


# ---------------------------------------------------------------------------
# All clips
# ---------------------------------------------------------------------------


@dataclass
class Measured:
    """Per-window values of one split, in memory only. Axes: clip, seed, epoch, ..."""

    groups: np.ndarray
    values: np.ndarray  # cut, value
    recorded: np.ndarray  # value
    detected: np.ndarray  # cut; NaN without filler
    kept_whole: np.ndarray  # cut
    treated_sound: np.ndarray  # cut, level and bands; NaN without non-speech
    natural_sound: np.ndarray  # clip, cut, level and bands
    level_gap: np.ndarray  # filler level minus the core's background; NaN without filler
    level_peak: np.ndarray  # filler level minus the unit's peak; NaN without filler
    peak: np.ndarray
    segments: np.ndarray
    looped: np.ndarray
    short_core: np.ndarray  # clip


def measure(
    rows: Sequence[Mapping[str, Any]],
    decode: Callable[[Mapping[str, Any]], np.ndarray],
    pool: ep.RoomTonePool,
    treatment: ep.TreatmentSettings,
    settings: CheckSettings,
    min_duration_seconds: float,
    say: Callable[[str], None],
    name: str,
) -> Measured:
    """Every window of every clip of one split. Progress carries counts only."""

    from voice_detector.exploration import TrimSettings

    rate = treatment.sample_rate_hz
    length = treatment.window_samples
    trims = [TrimSettings(db, min_duration_seconds) for db in settings.trim_top_db]
    shape = (len(rows), len(settings.run_seeds), len(settings.epochs))
    cuts, parts = len(trims), len(settings.band_edges_hz)
    out = Measured(
        groups=np.array([sp.clip_group(row) for row in rows]),
        values=np.zeros((*shape, cuts, len(VALUES))),
        recorded=np.zeros((*shape, len(VALUES))),
        detected=np.full((*shape, cuts), np.nan),
        kept_whole=np.zeros((*shape, cuts), dtype=bool),
        treated_sound=np.full((*shape, cuts, parts), np.nan),
        natural_sound=np.full((len(rows), cuts, parts), np.nan),
        level_gap=np.full(shape, np.nan),
        level_peak=np.full(shape, np.nan),
        peak=np.zeros(shape),
        segments=np.zeros(shape),
        looped=np.zeros(shape),
        short_core=np.zeros(len(rows), dtype=bool),
    )
    for i, row in enumerate(rows):
        clip_id = str(row["clip_id"])
        waveform = decode(row)
        for c, trim in enumerate(trims):
            lead, trail, _ = trim_edges(waveform, trim, rate)
            if lead or trail:
                out.natural_sound[i, c] = sound(_edges_of(waveform, lead, trail), settings, rate)
        for s, seed in enumerate(settings.run_seeds):
            for e, epoch in enumerate(settings.epochs):
                window, short = training_window(waveform, clip_id, seed, epoch, pool, treatment)
                out.short_core[i] = short
                unit, size = window.unit, window.unit.size
                out.recorded[i, s, e] = share_values(
                    window.core_start,
                    size - window.core_stop,
                    size,
                    length,
                    window.cut_at_edge,
                )
                filler_lead = 0 if short else window.core_start
                filler_trail = 0 if short else size - window.core_stop
                filler = _edges_of(unit, filler_lead, filler_trail)
                if filler.size:
                    core = unit[window.core_start : window.core_stop]
                    level = np.median(frame_levels(filler, settings))
                    out.level_gap[i, s, e] = level - np.percentile(
                        frame_levels(core, settings), settings.background_percentile
                    )
                    top = max(float(np.max(np.abs(unit))), 10 ** (settings.floor_dbfs / 20))
                    out.level_peak[i, s, e] = level - 20 * np.log10(top)
                for c, trim in enumerate(trims):
                    lead, trail, kept = trim_edges(unit, trim, rate)
                    out.values[i, s, e, c] = share_values(
                        lead, trail, size, length, window.cut_at_edge
                    )
                    out.kept_whole[i, s, e, c] = kept
                    if filler.size:
                        out.detected[i, s, e, c] = (
                            min(lead, filler_lead) + min(trail, filler_trail)
                        ) / filler.size
                    if lead or trail:
                        out.treated_sound[i, s, e, c] = sound(
                            _edges_of(unit, lead, trail), settings, rate
                        )
                peak = float(np.max(np.abs(ep.tile_to(unit, length))))
                out.peak[i, s, e] = 20 * np.log10(max(peak, 10 ** (settings.floor_dbfs / 20)))
                out.segments[i, s, e] = len(window.segment_loops)
                out.looped[i, s, e] = sum(1 for n in window.segment_loops if n)
        if (i + 1) % 1000 == 0:
            say(f"{name}: {i + 1}/{len(rows)} clips")
    say(f"{name}: {len(rows)} clips done")
    return out


# ---------------------------------------------------------------------------
# The 6.1 values
# ---------------------------------------------------------------------------


def _attacks(measured: Mapping[str, Measured]) -> list[str]:
    found = {str(g) for split in measured.values() for g in split.groups}
    return sorted(found - {BONAFIDE})


def _auc(bonafide: np.ndarray, spoof: np.ndarray) -> float:
    """AUC of a value for telling an attack from bona fide; 0.5 carries nothing."""

    from sklearn.metrics import roc_auc_score

    labels = np.concatenate([np.zeros(bonafide.size), np.ones(spoof.size)])
    return float(roc_auc_score(labels, np.concatenate([bonafide, spoof])))


def value_aucs(split: Measured, table: np.ndarray, attack: str) -> dict[str, Any]:
    """Per value: the mean over epochs of the attack's AUC, per seed. ``table`` is 4-D."""

    bona, spoof = split.groups == BONAFIDE, split.groups == attack
    out: dict[str, Any] = {}
    for v, name in enumerate(VALUES):
        out[name] = []
        for s in range(table.shape[1]):
            per_epoch = [
                _auc(table[bona, s, e, v], table[spoof, s, e, v]) for e in range(table.shape[2])
            ]
            out[name].append({"mean": float(np.mean(per_epoch)), "per_epoch": per_epoch})
    return out


def baseline(
    train: Measured,
    select: Measured,
    train_table: np.ndarray,
    select_table: np.ndarray,
    seed_index: int,
    settings: CheckSettings,
) -> dict[str, Any]:
    """LR on the five values: fitted on all train epochs, EER per epoch on select, averaged."""

    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    from voice_detector.metrics import compute_eer

    fit = train_table[:, seed_index]  # clip, epoch, value
    features = fit.reshape(-1, fit.shape[-1])
    target = np.repeat(train.groups != BONAFIDE, fit.shape[1])
    scaler = StandardScaler().fit(features)
    model = LogisticRegression(
        C=settings.lr_c,
        solver=settings.lr_solver,
        max_iter=settings.lr_max_iter,
        class_weight=settings.lr_class_weight,
    ).fit(scaler.transform(features), target)
    bona = select.groups == BONAFIDE
    chosen = {"pooled": ~bona, **{a: select.groups == a for a in _attacks({"s": select})}}
    per_epoch: dict[str, list[float]] = {name: [] for name in chosen}
    for e in range(select_table.shape[2]):
        scores = model.decision_function(scaler.transform(select_table[:, seed_index, e]))
        for name, members in chosen.items():
            per_epoch[name].append(float(compute_eer(scores[bona], scores[members]).eer))
    n_iter = int(np.max(model.n_iter_))
    return {
        "n_iter": n_iter,
        "converged": n_iter < settings.lr_max_iter,
        **{
            name: {"mean": float(np.mean(values)), "per_epoch": values}
            for name, values in per_epoch.items()
        },
    }


def gated_results(
    measured: Mapping[str, Measured],
    tables: Mapping[str, np.ndarray],
    settings: CheckSettings,
) -> dict[str, Any]:
    """AUCs per split and attack, and the baseline per seed, for one set of tables."""

    attacks = _attacks(measured)
    return {
        "results": {
            split: {a: value_aucs(measured[split], tables[split], a) for a in attacks}
            for split in SPLITS
        },
        "baseline": [
            baseline(
                measured["train"],
                measured["select"],
                tables["train"],
                tables["select"],
                s,
                settings,
            )
            for s in range(len(settings.run_seeds))
        ],
    }


def failures(by_cut: Mapping[str, Mapping[str, Any]], settings: CheckSettings) -> list[str]:
    """Every mean outside its limit; an empty list is a pass. No rounding."""

    failed = []
    for cut, part in by_cut.items():
        for split, attacks in part["results"].items():
            for attack, values in attacks.items():
                for name, seeds in values.items():
                    low, high = settings.share_auc if name in SHARES else settings.length_auc
                    for s, entry in enumerate(seeds):
                        if not low <= entry["mean"] <= high:
                            seed = settings.run_seeds[s]
                            failed.append(f"{cut}/{split}/{seed}/{attack}/{name}")
        for s, entry in enumerate(part["baseline"]):
            for name, value in entry.items():
                if name in ("n_iter", "converged"):
                    continue
                limit = settings.eer_pooled if name == "pooled" else settings.eer_attack
                if not value["mean"] >= limit:
                    failed.append(f"{cut}/baseline/{settings.run_seeds[s]}/{name}")
    return failed


def _mean(values: np.ndarray) -> Any:
    """The mean of the finite entries (per column), None where there is none."""

    finite = np.isfinite(values)
    count = finite.sum(axis=0)
    total = np.where(finite, values, 0.0).sum(axis=0)
    mean = np.divide(total, count, out=np.full(np.shape(total), np.nan), where=count > 0)
    if np.ndim(mean) == 0:
        return float(mean) if np.isfinite(mean) else None
    return [float(v) if np.isfinite(v) else None for v in mean]


def reported(measured: Mapping[str, Measured], settings: CheckSettings) -> dict[str, Any]:
    """Revision 2 sections 3.1 and 4: by split and group, never gated."""

    cuts = [f"{db:g}dB" for db in settings.trim_top_db]
    total = VALUES.index("total_share")
    tiles, cut_flag = VALUES.index("tiles"), VALUES.index("cut_at_edge")
    out: dict[str, Any] = {}
    for name, split in measured.items():
        groups: dict[str, Any] = {}
        for group in sorted({str(g) for g in split.groups}):
            members = split.groups == group
            recorded = split.recorded[members].reshape(-1, len(VALUES))
            bins = np.minimum(recorded[:, tiles].astype(int), 10)
            segments = float(split.segments[members].sum())
            entry: dict[str, Any] = {
                "tiles_mean": float(recorded[:, tiles].mean()),
                "cut_rate": float(recorded[:, cut_flag].mean()),
                "peak_dbfs": float(split.peak[members].mean()),
                "filler_level_minus_core_background_db": _mean(split.level_gap[members].ravel()),
                "filler_level_minus_unit_peak_db": _mean(split.level_peak[members].ravel()),
                "n_excluded": int((~np.isfinite(split.level_gap[members])).sum()),
                "n_segments": int(segments),
                "loop_rate": float(split.looped[members].sum()) / segments if segments else None,
            }
            for c, label in enumerate(cuts):
                detected = split.detected[members, :, :, c].ravel()
                measured_total = split.values[members, :, :, c, total].ravel()
                gap = measured_total - recorded[:, total]
                entry[label] = {
                    "filler_detected": _mean(detected),
                    "detected_minus_recorded_share": {
                        str(n): float(gap[bins == n].mean()) for n in sorted(set(bins.tolist()))
                    },
                    "kept_whole": int(split.kept_whole[members, :, :, c].sum()),
                    "natural": _sound_entry(split.natural_sound[members, c]),
                    "treated": _sound_entry(
                        split.treated_sound[members, :, :, c].reshape(
                            -1, split.treated_sound.shape[-1]
                        )
                    ),
                }
            groups[group] = entry
        out[name] = groups
    out["attack_filler_level_auc"] = {
        name: {a: _level_auc(split, a) for a in _attacks(measured)}
        for name, split in measured.items()
    }
    return out


def _sound_entry(rows: np.ndarray) -> dict[str, Any]:
    finite = np.isfinite(rows[:, 0])
    values = _mean(rows)
    return {
        "level_dbfs": values[0],
        "band_db": values[1:],
        "n_excluded": int((~finite).sum()),
    }


def _level_auc(split: Measured, attack: str) -> list[float | None]:
    """Per seed: AUC of the filler's level over the core's background, mean over epochs."""

    out: list[float | None] = []
    for s in range(split.level_gap.shape[1]):
        per_epoch = []
        for e in range(split.level_gap.shape[2]):
            gap = split.level_gap[:, s, e]
            bona = gap[(split.groups == BONAFIDE) & np.isfinite(gap)]
            spoof = gap[(split.groups == attack) & np.isfinite(gap)]
            if bona.size and spoof.size:
                per_epoch.append(_auc(bona, spoof))
        out.append(float(np.mean(per_epoch)) if per_epoch else None)
    return out


def results_of(measured: Mapping[str, Measured], settings: CheckSettings) -> dict[str, Any]:
    """Gated values, the pass rule and the reported diagnostics, from the windows."""

    gated = {
        f"{db:g}dB": gated_results(
            measured, {n: m.values[:, :, :, c] for n, m in measured.items()}, settings
        )
        for c, db in enumerate(settings.trim_top_db)
    }
    failed = failures(gated, settings)
    clips = {
        name: {
            "clips": {str(g): int((m.groups == g).sum()) for g in sorted(set(m.groups.tolist()))},
            "short_core": {
                str(g): int(m.short_core[m.groups == g].sum())
                for g in sorted(set(m.groups.tolist()))
            },
        }
        for name, m in measured.items()
    }
    record_based = gated_results(measured, {n: m.recorded for n, m in measured.items()}, settings)
    return {
        "passed": not failed,
        "failed": failed,
        "clips": clips,
        "results": gated,
        "reported": {"record_based": record_based, **reported(measured, settings)},
    }


# ---------------------------------------------------------------------------
# One run counts
# ---------------------------------------------------------------------------


def state_base() -> Path:
    """Where the records of every manifest live. A relative ``XDG_STATE_HOME`` is
    ignored, as its specification says: it would move with the current folder."""

    base = os.environ.get("XDG_STATE_HOME") or ""
    if not os.path.isabs(base):
        base = str(Path.home() / ".local" / "state")
    return Path(base) / "voice-detector" / "check-treatment"


def state_dir() -> Path:
    """The one folder of every 6.1 attempt."""

    return state_base() / RECORDS_FOLDER


def _refuse_old_folders(base: Path) -> None:
    """Attempts kept per manifest by earlier code cannot be matched: stop."""

    if not base.is_dir():
        return
    for path in sorted(base.iterdir()):
        if path.is_dir() and _OLD_FOLDER.fullmatch(path.name) and any(path.iterdir()):
            raise ProbeRefused(
                "check_record_old_folder",
                folder=path.name,
                hint="earlier code kept attempts per manifest; they may hold a counted run: "
                "keep the folder and ask the owner",
            )


def write_record(path: Path, record: Mapping[str, Any]) -> None:
    """Replace an attempt record in one step that survives a power loss."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f"{path.name}.tmp")
    with open(temp, "w", encoding="utf-8") as handle:
        handle.write(canonical_json(record))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)
    folder = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(folder)
    finally:
        os.close(folder)


def _check_leftover(path: Path) -> None:
    """A half-finished record write. One that may hold values stops everything."""

    try:
        started = json.loads(path.read_text(encoding="utf-8"))["state"] == "started"
    except (OSError, ValueError, KeyError, TypeError):
        started = False
    if not started:
        raise ProbeRefused(
            "check_record_unreadable",
            record=str(path),
            hint="a write that stopped here may hold the result of a counted run: inspect "
            "it; if it holds a result, rename it to drop .tmp",
        )


def read_records(folder: Path) -> list[dict[str, Any]]:
    """Every attempt, oldest first. A record that cannot be read stops everything."""

    records = []
    _refuse_old_folders(folder.parent)
    if not folder.is_dir():
        return records
    for path in sorted(folder.iterdir()):
        if path.suffix == ".tmp" and _ATTEMPT_FILE.fullmatch(path.stem):
            _check_leftover(path)
            continue
        if not _ATTEMPT_FILE.fullmatch(path.name):
            continue
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            if record["version"] != ATTEMPT_VERSION or record["state"] not in (
                "started",
                "counted",
            ):
                raise ValueError("unknown record")
            record["started_at"], record["treatment_version"]
            hashes = record["settings_sha256"]
            if not isinstance(hashes, dict) or not all(
                isinstance(k, str) and isinstance(v, str) for k, v in hashes.items()
            ):
                raise ValueError("settings_sha256 is not a table of hashes")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise ProbeRefused(
                "check_record_unreadable",
                record=str(path),
                hint="an unreadable record may hold a counted run: repair it, do not delete it",
            ) from exc
        records.append(record)
    return sorted(records, key=lambda r: (r["started_at"], r["run_id"]))


@contextlib.contextmanager
def locked(folder: Path) -> Iterator[None]:
    """Held for the whole run: two runs at once could both count."""

    import fcntl

    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "lock", "a", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ProbeRefused("check_already_running") from exc
        yield


def decide(
    records: Sequence[Mapping[str, Any]],
    reason: str | None,
    commit: str,
    hashes: Mapping[str, str],
) -> Mapping[str, Any] | None:
    """The counted record to show again, or None for "score"; refuses everything else.

    ``records`` are those of this treatment version. ``hashes`` are the settings'.
    """

    reason = (reason or "").strip() or None
    if any(set(r["settings_sha256"]) != set(hashes) for r in records):
        raise ProbeRefused(
            "check_record_old_settings",
            hint="an attempt record holds other input hashes than this code compares, so "
            "whether its settings were the same cannot be told: keep the file and ask the "
            "owner; a rerun after it is decided and posted on #84",
        )
    counted = [r for r in records if r["state"] == "counted"]
    if counted:
        if reason is None:
            return counted[-1]
        if counted[-1]["settings_sha256"] != dict(hashes):
            raise ProbeRefused(
                "check_settings_changed",
                hint="after a counted run only the code may change: the settings, limits "
                "and rows stay as the counted run recorded them",
            )
        if any(r["git_commit"] == commit for r in counted):
            raise ProbeRefused(
                "check_already_counted",
                hint="a rerun is allowed only if the code did not follow revision 2: it "
                "needs a commit that fixes the code, and both results are posted on #84",
            )
        later = records[list(records).index(counted[-1]) + 1 :]
        if any(r["settings_sha256"] != dict(hashes) for r in later):
            raise ProbeRefused(
                "check_settings_changed",
                hint="a rerun that stopped early may start again with the same settings only",
            )
        return None
    if records:
        if any(r["settings_sha256"] != dict(hashes) for r in records):
            raise ProbeRefused(
                "check_settings_changed",
                hint="a run that stopped early may start again with the same settings only",
            )
        if reason is None:
            raise ProbeRefused(
                "check_reason_required",
                hint="an earlier attempt stopped early: say why with --rerun-reason",
            )
    return None


def _attempt_summary(record: Mapping[str, Any]) -> dict[str, Any]:
    result = record.get("result")
    return {
        "run_id": record["run_id"],
        "started_at": record["started_at"],
        "state": record["state"],
        "reason": record.get("reason"),
        "git_commit": record.get("git_commit"),
        "treatment_version": record["treatment_version"],
        "settings_sha256": record["settings_sha256"],
        "passed": None if result is None else result["passed"],
        "failed": None if result is None else result["failed"],
    }


# ---------------------------------------------------------------------------
# Preflight and the command
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CheckInputs:
    settings_path: Path
    edge_policy_path: Path
    manifest_dir: Path
    reservation_path: Path
    report_path: Path
    rerun_reason: str | None = None
    max_clips: int | None = None
    robustness_spec_path: Path = Path("configs/robustness_spec.yaml")
    study_config_path: Path = Path("configs/cnn_study.yaml")


@dataclass
class Ready:
    """What every check before decoding established."""

    inputs: CheckInputs
    settings: CheckSettings
    treatment: ep.TreatmentSettings
    min_duration_seconds: float
    rows: dict[str, list[Mapping[str, Any]]]
    hashes: dict[str, str]
    manifest_hash: str
    commit: str
    records: list[dict[str, Any]]
    code_state: Callable[[], Any] | None = None

    @property
    def settings_hashes(self) -> dict[str, str]:
        """Every recorded input that a restart or rerun must match."""

        return {k: self.hashes[k] for k in COMPARED_INPUTS}


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows_sha256(rows: Mapping[str, Sequence[Mapping[str, Any]]]) -> str:
    """The rows a run reads, by their manifest columns: no local path, no build time."""

    from voice_detector.manifest import MANIFEST_COLUMNS

    chosen = {
        name: [
            {c: row.get(c) for c in MANIFEST_COLUMNS}
            for row in sorted(split, key=lambda r: str(r["clip_id"]))
        ]
        for name, split in sorted(rows.items())
    }
    return hashlib.sha256(canonical_json(chosen).encode()).hexdigest()


def _check_host_and_words(reason: str | None) -> None:
    from voice_detector.exploration import find_private_content

    host = socket.gethostname()
    if any(name.isdigit() for name in (host, host.split(".")[0])):
        raise ProbeRefused(
            "private_content_in_report",
            kinds=["hostname"],
            hint="a host name of digits only matches the report's numbers; run elsewhere",
        )
    text = canonical_json({"words": REPORT_WORDS.split(), "hardware": _hardware()})
    if found := find_private_content(text):
        raise ProbeRefused(
            "private_content_in_report", kinds=found, hint="nothing was read; see the host name"
        )
    if reason and (found := find_private_content(reason)):
        raise ProbeRefused(
            "private_content_in_report",
            kinds=found,
            hint="--rerun-reason must hold no path, clip ID, speaker ID or host name",
        )


def _hardware() -> dict[str, Any]:
    return {
        "system": platform.system(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
    }


def _check_report_target(inputs: CheckInputs) -> None:
    """The report replaces nothing but an earlier report of this command."""

    report = Path(inputs.report_path).resolve()
    folders = (Path(inputs.manifest_dir), state_base())
    files = (
        inputs.settings_path,
        inputs.edge_policy_path,
        inputs.reservation_path,
    )
    if any(report.is_relative_to(f.resolve()) for f in folders) or any(
        report == Path(f).resolve() for f in files
    ):
        raise ProbeRefused("output_overlaps_input", file=report.name)
    if not report.exists():
        return
    try:
        ours = json.loads(report.read_text(encoding="utf-8"))["schema_version"] == REPORT_VERSION
    except (OSError, ValueError, KeyError, TypeError):
        ours = False
    if not ours:
        raise ProbeRefused(
            "report_exists",
            file=report.name,
            hint="the file there is not a check-treatment report; pass another --report",
        )


def preflight(
    inputs: CheckInputs,
    *,
    code_state: Callable[[], Any] | None = None,
    path_exists: Callable[[str], bool] | None = None,
    is_tracked: Callable[[Path, Path | None], bool] | None = None,
) -> Ready:
    """Every check that needs no audio."""

    import yaml

    from voice_detector.eval_scoring import ScoringPreflightError, validate_scoring_rows

    if inputs.max_clips is not None and inputs.max_clips < MIN_SMOKE_CLIPS:
        raise ProbeRefused("invalid_max_clips", max_clips=inputs.max_clips, minimum=MIN_SMOKE_CLIPS)
    report = Path(inputs.report_path)
    if sp.writes_into_repository(report, directory=False):
        raise ProbeRefused("output_not_ignored", file=report.name)
    blocked = report.is_dir() or any(p.exists() and not p.is_dir() for p in report.parents)
    if blocked:
        raise ProbeRefused("output_not_writable", folder=str(report.parent))
    _check_report_target(inputs)
    _check_host_and_words(inputs.rerun_reason)

    if code_state is None:
        from voice_detector.manifest import code_state as code_state_fn

        code_state = code_state_fn
    state = code_state()
    sp.require_clean_tree(state)
    root = None if state.root is None else Path(state.root)
    tracked = is_tracked or sp._is_tracked
    for path in (inputs.settings_path, inputs.edge_policy_path):
        if not tracked(Path(path), root):
            raise ProbeRefused(
                "settings_not_tracked",
                file=Path(path).name,
                hint="pass the committed files under configs/silence/",
            )
    if root is not None:
        inputs = replace(
            inputs,
            robustness_spec_path=root / inputs.robustness_spec_path,
            study_config_path=root / inputs.study_config_path,
        )

    settings = load_check_settings(inputs.settings_path)
    study = yaml.safe_load(Path(inputs.study_config_path).read_text(encoding="utf-8")) or {}
    mel = study.get("mel", {})
    try:
        treatment = ep.load_treatment_settings(
            inputs.edge_policy_path, sample_rate_hz=int(mel.get("sample_rate_hz", 0))
        )
    except (ValueError, OSError) as exc:
        raise ProbeRefused("check_settings_invalid", detail=f"edge_policy: {exc}") from exc
    if treatment.window_seconds != mel.get("window_seconds"):
        raise ProbeRefused(
            "check_settings_invalid", detail="edge_policy window_seconds is not the CNN's window"
        )
    robustness = yaml.safe_load(Path(inputs.robustness_spec_path).read_text(encoding="utf-8"))
    min_duration = float(robustness["silence_trim"]["min_duration_seconds"])

    reservation, reservation_sha256 = sp.load_reservation(inputs.reservation_path)
    rows, catalog = sp.load_catalog(inputs.manifest_dir, reservation)
    if path_exists is None:
        from voice_detector.manifest import resolve_local_path

        def path_exists(local_path: str) -> bool:
            return resolve_local_path(local_path).is_file()

    select = sp.select_rows(rows)
    sp.require_select_rows(select)
    try:
        select = validate_scoring_rows(select, "development", path_exists=path_exists)
    except ScoringPreflightError as exc:
        raise ProbeRefused("rows_invalid", detail=str(exc)) from exc
    train: list[Mapping[str, Any]] = []
    for label in ep.LABELS:
        chosen = sp.pool_rows(rows, label)
        sp.require_pool_rows(chosen, label)
        train += sp._checked_audio_rows(chosen, label, path_exists)
    train.sort(key=lambda row: str(row["clip_id"]))
    select = sorted(select, key=lambda row: str(row["clip_id"]))
    for split, chosen in (("train", train), ("select", select)):
        if any(r["label"] == "spoof" and not r.get("attack_id") for r in chosen):
            raise ProbeRefused("rows_invalid", detail=f"a {split} spoof row has no attack")
        if {r["label"] for r in chosen} != set(ep.LABELS):
            raise ProbeRefused("rows_invalid", detail=f"{split} needs both classes")

    attacks = [
        {str(r["attack_id"]) for r in chosen if r["label"] == "spoof"} for chosen in (train, select)
    ]
    if attacks[0] != attacks[1]:
        raise ProbeRefused(
            "rows_invalid", detail="train and select must hold the same attacks (6.1 is per attack)"
        )

    manifest_hash = str(reservation["manifest_hash_after"])
    hashes = {
        "check_treatment": _sha256(inputs.settings_path),
        "edge_policy": _sha256(inputs.edge_policy_path),
        "robustness_spec": _sha256(inputs.robustness_spec_path),
        "cnn_study": _sha256(inputs.study_config_path),
        "reservation": reservation_sha256,
        "catalog": _sha256(catalog),
        "catalog_rows": rows_sha256({"train": train, "select": select}),
        "manifest": manifest_hash,
    }
    return Ready(
        inputs=inputs,
        settings=settings,
        treatment=treatment,
        min_duration_seconds=min_duration,
        rows={"train": train, "select": select},
        hashes=hashes,
        manifest_hash=manifest_hash,
        commit=str(state.commit),
        records=read_records(state_dir()),
        code_state=code_state,
    )


def _limit(rows: Sequence[Mapping[str, Any]], per_group: int) -> list[Mapping[str, Any]]:
    seen: dict[str, int] = {}
    out = []
    for row in rows:
        group = sp.clip_group(row)
        seen[group] = seen.get(group, 0) + 1
        if seen[group] <= per_group:
            out.append(row)
    return out


def _render(result: Mapping[str, Any], report_path: Path) -> dict[str, Any]:
    text = canonical_json(result)
    atomic_write(report_path, text)
    return {
        "status": "counted",
        "passed": result["passed"],
        "report": str(report_path),
        "report_sha256": hashlib.sha256(text.encode()).hexdigest(),
    }


def check_only(
    inputs: CheckInputs,
    *,
    preflight_fn: Callable[[CheckInputs], Ready] = preflight,
    verify: Callable[[Mapping[str, Any]], None] = sp.verify_checksum,
) -> dict[str, Any]:
    """Settings, rows and every audio checksum. Reads no audio samples, writes nothing."""

    ready = preflight_fn(inputs)
    for chosen in ready.rows.values():
        for row in chosen:
            verify(row)
    return {
        "status": "checked",
        "clips": {name: len(chosen) for name, chosen in ready.rows.items()},
        "records_folder": str(state_dir()),
        "attempts": [
            {k: r[k] for k in ("run_id", "started_at", "state", "treatment_version")}
            for r in ready.records
        ],
    }


def run_check(
    inputs: CheckInputs,
    *,
    preflight_fn: Callable[[CheckInputs], Ready] = preflight,
    decode: Callable[[Mapping[str, Any]], Any] | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """The whole command: refuse, show a counted result again, smoke, or run and count."""

    say = progress or (lambda message: None)
    ready = preflight_fn(inputs)
    smoke = inputs.max_clips is not None
    folder = state_dir()
    report_path = Path(ready.inputs.report_path)
    with contextlib.nullcontext() if smoke else locked(folder):
        records = [] if smoke else read_records(folder)
        current = [r for r in records if r["treatment_version"] == ep.EDGE_POLICY_VERSION]
        # Old reasons reach the report too: refuse them before any audio is read.
        from voice_detector.exploration import find_private_content

        if found := find_private_content(canonical_json([_attempt_summary(r) for r in records])):
            raise ProbeRefused(
                "private_content_in_report",
                kinds=found,
                hint="an earlier attempt record holds it: edit that text, and keep the file",
            )
        if not smoke:
            # A new treatment version is a rerun of 6.1 while it has no count of its own.
            counted = {r["treatment_version"] for r in records if r["state"] == "counted"}
            older = counted - {ep.EDGE_POLICY_VERSION}
            if (
                older
                and not counted & {ep.EDGE_POLICY_VERSION}
                and not ((inputs.rerun_reason or "").strip())
            ):
                raise ProbeRefused(
                    "check_reason_required",
                    hint="a run of an earlier treatment version counted: say why this "
                    "version runs again with --rerun-reason; both results are posted on #84",
                )
            shown = decide(current, inputs.rerun_reason, ready.commit, ready.settings_hashes)
            if shown is not None:
                return _render(shown["result"], report_path)
        record = {
            "version": ATTEMPT_VERSION,
            "run_id": uuid.uuid4().hex,
            "treatment_version": ep.EDGE_POLICY_VERSION,
            "started_at": datetime.now(UTC).isoformat(),
            "reason": (inputs.rerun_reason or "").strip() or None,
            "git_commit": ready.commit,
            "settings_sha256": ready.settings_hashes,
            "state": "started",
            "result": None,
        }
        record_path = folder / f"{record['run_id']}.json"
        if not smoke:
            write_record(record_path, record)

        rows = ready.rows
        if smoke:
            rows = {name: _limit(chosen, inputs.max_clips) for name, chosen in rows.items()}
        decode = decode or sp.verified_decoder(ready.treatment.sample_rate_hz)
        result = _compute(ready, rows, decode, say)
        if smoke:
            return {
                "status": "smoke",
                "clips": {name: len(chosen) for name, chosen in rows.items()},
            }
        after = None
        if ready.code_state is not None:
            state = ready.code_state()
            clean = state.changed is not None and not state.changed
            after = {"commit": str(state.commit), "clean": clean}
        result["provenance"]["code_state_after_scoring"] = after
        result["attempts"] = [
            *(_attempt_summary(r) for r in current),
            _attempt_summary({**record, "state": "counted", "result": result}),
        ]
        result["other_versions"] = [
            _attempt_summary(r) for r in records if r["treatment_version"] != ep.EDGE_POLICY_VERSION
        ]
        if found := find_private_content(canonical_json(result)):
            raise ProbeRefused(
                "private_content_in_report", kinds=found, hint="the run did not count"
            )
        # The one write that makes the run count: the result is in the record.
        write_record(record_path, {**record, "state": "counted", "result": result})
        return _render(result, report_path)


def _compute(
    ready: Ready,
    rows: Mapping[str, Sequence[Mapping[str, Any]]],
    decode: Callable[[Mapping[str, Any]], Any],
    say: Callable[[str], None],
) -> dict[str, Any]:
    import time

    import librosa
    import sklearn

    started = time.perf_counter()
    bonafide = [r for r in ready.rows["train"] if r["label"] == BONAFIDE]
    try:
        pool = ep.build_room_tone_pool(bonafide, decode, label=BONAFIDE, settings=ready.treatment)
    except ValueError as exc:
        if isinstance(exc.__cause__, ProbeRefused):
            raise exc.__cause__ from exc
        raise ProbeRefused("pool_rows_invalid", label=BONAFIDE, detail=str(exc)) from exc
    say("room-tone pool built")
    measured = {
        name: measure(
            rows[name],
            decode,
            pool,
            ready.treatment,
            ready.settings,
            ready.min_duration_seconds,
            say,
            name,
        )
        for name in SPLITS
    }
    return {
        "schema_version": REPORT_VERSION,
        "status": "complete",
        **results_of(measured, ready.settings),
        "provenance": {
            "git_commit": ready.commit,
            "treatment_version": ep.EDGE_POLICY_VERSION,
            "settings_sha256": dict(sorted(ready.hashes.items())),
            "limits": dict(ready.settings.raw.get("limits", {})),
            "versions": {
                "numpy": np.__version__,
                "librosa": librosa.__version__,
                "scikit-learn": sklearn.__version__,
            },
            "hardware": _hardware(),
            "seconds": round(time.perf_counter() - started, 1),
            "pool": {
                "sha256": pool.sha256,
                "crossfade_seconds": ready.treatment.crossfade_seconds,
                **pool.provenance,
            },
        },
    }
