"""Data exploration and shortcut audit of the ASVspoof 2019 LA manifest (#6).

Descriptive work done after the v0.1.0 release. Nothing here selects a model, a
threshold or a feature, and nothing here may change the locked evaluation.

It runs in two stages so that the measurements can be checked before the
shortcut baseline scores the ``select`` role:

* ``run_measure_stage`` decodes the train and development clips and writes one
  row per clip to an ignored directory. It reports integrity checks only.
* ``run_report_stage`` verifies that table, compares the classes, fits the
  baseline once and writes the small committed reports.

Partition rules, enforced here rather than left to the caller:

* Evaluation audio is never decoded. The partition gets counts only, and its
  durations are counted without separating the classes.
* The baseline is fitted on train and scored on development. Its inputs are
  limited to ``ALLOWED_FEATURES``; speaker, source and attack IDs are used only
  to group and slice results.

Leading and trailing silence follow the frozen ``silence_trim`` diagnostic. That
rule is relative to the loudest frame of the clip and works in 32 ms steps, so
it is an energy rule, not a speech detector.
"""

from __future__ import annotations

import contextlib
import csv
import hashlib
import importlib.metadata
import json
import math
import multiprocessing
import os
import platform
import re
import socket
import sqlite3
import subprocess
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, fields
from datetime import UTC, datetime
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from voice_detector.bootstrap import BootstrapSpec
from voice_detector.eval_scoring import default_decode, load_robustness_spec, pinned_thread_env
from voice_detector.manifest import (
    ALL_SPLITS,
    CM_PROTOCOL_FILES,
    CM_PROTOCOL_SUBDIR,
    EXPECTED_SAMPLE_RATE_HZ,
    LA_ROOT_ENV_VAR,
    MAX_DURATION_SECONDS,
    MIN_DURATION_SECONDS,
    SPLIT_AUDIO_SUBDIR,
    file_checksum,
    git_commit,
    package_version,
    read_manifest_sqlite,
)
from voice_detector.metrics import evaluate_clip_scores
from voice_detector.protocol import parse_protocol_file
from voice_detector.reservation import ROLE_SELECT, verify_frozen_reservation
from voice_detector.runtime import runtime_versions
from voice_detector.scoring import SCORE_DIRECTION

EXPLORATION_VERSION = "data-exploration-v1"
MEASURED_SPLITS = ("train", "development")

# The only columns the shortcut baseline may see.
ALLOWED_FEATURES = ("duration_seconds", "leading_silence_seconds", "trailing_silence_seconds")

# 16-bit full scale after decoding to float32. The positive rail is one step
# below 1.0, so ``abs(x) >= 1.0`` would miss positive clipping.
_FULL_SCALE_POSITIVE = 32767 / 32768
_FULL_SCALE_NEGATIVE = -1.0

TABLE_NAME = "clip_measurements.csv"
MEASURE_RECORD_NAME = "measure_record.json"
FLAGGED_NAME = "flagged_clips.json"
SCORES_NAME = "shortcut_scores.csv"
UNFINISHED_NAME = "unfinished_run.json"
REPORT_JSON_NAME = "data_exploration.json"
REPORT_MARKDOWN_NAME = "data_exploration.md"
EXCLUSIONS_NAME = "data_exclusions.md"

_CHUNK_SIZE = 200


class ExplorationRefused(ValueError):
    """A guard stopped the run. ``reason`` and ``details`` explain it as data."""

    def __init__(self, reason: str, **details: Any) -> None:
        super().__init__(f"{reason}: {details}")
        self.reason = reason
        self.details = details


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TrimSettings:
    """The frozen silence-trim parameters, read from ``robustness_spec.yaml``."""

    top_db: float
    min_duration_seconds: float


@dataclass(frozen=True)
class DurationBin:
    """One frozen duration bin, read from ``evaluation_protocol.yaml``."""

    bin_id: str
    upper: float | None
    upper_inclusive: bool


@dataclass(frozen=True)
class ExplorationSpec:
    """The declared settings plus the frozen values they refer to."""

    near_silence_peak_dbfs: float
    clipping_min_run_samples: int
    padding_min_seconds: float
    features: tuple[str, ...]
    C: float
    class_weight: str
    seed: int
    bootstrap: BootstrapSpec
    shortcut_if_ci_upper_below: float
    trim: TrimSettings
    duration_bins: tuple[DurationBin, ...]
    frozen_reservation: Path
    declared: dict[str, Any]
    source_sha256: dict[str, str]


_SPEC_KEYS: dict[str, frozenset[str]] = {
    "sources": frozenset({"robustness_spec", "evaluation_protocol", "frozen_reservation"}),
    "measurement": frozenset(
        {"near_silence_peak_dbfs", "clipping_min_run_samples", "padding_min_seconds"}
    ),
    "shortcut_baseline": frozenset({"features", "C", "class_weight", "seed"}),
    "bootstrap": frozenset(field.name for field in fields(BootstrapSpec)),
    "reading_rule": frozenset({"shortcut_if_ci_upper_below"}),
}


def _check_keys(name: str, value: Any, expected: frozenset[str]) -> None:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a mapping")
    if set(value) != expected:
        raise ValueError(
            f"{name} must have exactly the keys {sorted(expected)}, got {sorted(value)}"
        )


_NUMERIC_SETTINGS: dict[str, tuple[str, ...]] = {
    "measurement": (
        "near_silence_peak_dbfs",
        "clipping_min_run_samples",
        "padding_min_seconds",
    ),
    "shortcut_baseline": ("C", "seed"),
    "bootstrap": ("confidence_level", "n_resamples", "seed"),
    "reading_rule": ("shortcut_if_ci_upper_below",),
}


def _check_numbers(raw: Mapping[str, Any]) -> None:
    """The report formats these as written, after scoring, so text is refused here."""

    for section, keys in _NUMERIC_SETTINGS.items():
        for key in keys:
            value = raw[section][key]
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise ValueError(f"{section}.{key} must be a number, got {value!r}")


def _check_features(features: Sequence[str]) -> tuple[str, ...]:
    unknown = sorted(set(features) - set(ALLOWED_FEATURES))
    if not features or unknown or len(set(features)) != len(features):
        raise ValueError(
            f"features must be a non-empty subset of {ALLOWED_FEATURES}, got {list(features)}"
        )
    return tuple(features)


def _load_duration_bins(path: Path) -> tuple[DurationBin, ...]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))["duration_bins"]
    bins = tuple(
        DurationBin(
            bin_id=str(entry["bin_id"]),
            upper=None if entry["upper"] is None else float(entry["upper"]),
            upper_inclusive=bool(entry["upper_inclusive"]),
        )
        for entry in raw
    )
    uppers = [b.upper for b in bins[:-1]]
    if bins[-1].upper is not None or None in uppers or uppers != sorted(uppers):
        raise ValueError(f"{path.name}: duration bins must rise and end with an open bin")
    return bins


def load_exploration_spec(path: Path | str) -> ExplorationSpec:
    """Load the declared settings and refuse unknown keys or unsupported values.

    Source paths in the file are relative to the project root, like every other
    ``configs/`` path in the command line.
    """

    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    _check_keys(path.name, raw, frozenset({"version", "declared_on", *_SPEC_KEYS}))
    for section, keys in _SPEC_KEYS.items():
        _check_keys(section, raw[section], keys)
    _check_numbers(raw)
    if raw["version"] != EXPLORATION_VERSION:
        raise ValueError(f"version must be {EXPLORATION_VERSION!r}, got {raw['version']!r}")

    measurement, baseline = raw["measurement"], raw["shortcut_baseline"]
    if int(measurement["clipping_min_run_samples"]) < 1:
        raise ValueError("clipping_min_run_samples must be at least 1")
    if float(measurement["padding_min_seconds"]) <= 0:
        raise ValueError("padding_min_seconds must be positive")
    if baseline["class_weight"] != "balanced":
        raise ValueError("class_weight must be 'balanced', the implemented policy")
    bootstrap = BootstrapSpec(**raw["bootstrap"])
    if bootstrap.resampling_unit != "speaker_id" or bootstrap.method != "percentile":
        raise ValueError("bootstrap must resample speaker_id with percentile intervals")
    reading_threshold = float(raw["reading_rule"]["shortcut_if_ci_upper_below"])
    if not 0.0 < reading_threshold <= 0.5:
        raise ValueError("reading_rule.shortcut_if_ci_upper_below must be in (0, 0.5]")

    sources = {name: Path(value) for name, value in raw["sources"].items()}
    trim = load_robustness_spec(sources["robustness_spec"], required=("silence_trim",))
    silence_trim = trim.conditions["silence_trim"]
    return ExplorationSpec(
        near_silence_peak_dbfs=float(measurement["near_silence_peak_dbfs"]),
        clipping_min_run_samples=int(measurement["clipping_min_run_samples"]),
        padding_min_seconds=float(measurement["padding_min_seconds"]),
        features=_check_features(baseline["features"]),
        C=float(baseline["C"]),
        class_weight=str(baseline["class_weight"]),
        seed=int(baseline["seed"]),
        bootstrap=bootstrap,
        shortcut_if_ci_upper_below=float(raw["reading_rule"]["shortcut_if_ci_upper_below"]),
        trim=TrimSettings(
            top_db=silence_trim["top_db"],
            min_duration_seconds=silence_trim["min_duration_seconds"],
        ),
        duration_bins=_load_duration_bins(sources["evaluation_protocol"]),
        frozen_reservation=sources["frozen_reservation"],
        declared=raw,
        source_sha256={
            "data_exploration": file_checksum(path),
            **{name: file_checksum(source) for name, source in sources.items()},
        },
    )


# ---------------------------------------------------------------------------
# Per-clip measurement (train and development only)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ClipMeasurement:
    """What one decoded clip contributes. Durations are in seconds."""

    leading_silence_seconds: float
    trailing_silence_seconds: float
    # (leading + trailing) / duration. Pauses inside the speech are not counted.
    edge_silence_ratio: float
    # Runs of exact digital zeros at each end; both cover the whole clip when
    # every sample is zero. The trim rule cannot tell zeros from quiet noise.
    leading_zero_seconds: float
    trailing_zero_seconds: float
    # The frozen condition returned the clip untrimmed because too little was left.
    trim_kept_original: bool
    # The clip was already shorter than the trim minimum before any cut.
    shorter_than_trim_minimum: bool
    peak_dbfs: float
    near_silent: bool
    clipped: bool
    # The zero run is long enough to be padding rather than a chance zero sample.
    padded_start: bool
    padded_end: bool


COMPARED_MEASUREMENTS = (
    "duration_seconds",
    "leading_silence_seconds",
    "trailing_silence_seconds",
    "edge_silence_ratio",
    "leading_zero_seconds",
    "trailing_zero_seconds",
)
FLAG_LABELS = {
    "near_silent": "Near-silent",
    "clipped": "Clipped",
    "padded_start": "Zero padding at the start",
    "padded_end": "Zero padding at the end",
    "trim_kept_original": "Trim kept the original",
    "shorter_than_trim_minimum": "Shorter than the trim minimum",
}
FLAGS = tuple(FLAG_LABELS)
_IDENTITY_COLUMNS = (
    "clip_id",
    "speaker_id",
    "attack_id",
    "label",
    "official_split",
    "development_role",
    "duration_seconds",
)
TABLE_COLUMNS = _IDENTITY_COLUMNS + tuple(field.name for field in fields(ClipMeasurement))


def _longest_run(mask: np.ndarray) -> int:
    """Length of the longest run of ``True`` values."""

    if not mask.any():
        return 0
    edges = np.flatnonzero(np.diff(np.concatenate(([False], mask, [False])).astype(np.int8)))
    return int(np.max(edges[1::2] - edges[::2]))


def _frozen_trim_edges(
    waveform: np.ndarray, *, sample_rate_hz: int, trim: TrimSettings
) -> tuple[int, int, bool]:
    """Where the frozen trim rule cuts, and whether it kept the original clip.

    ``silence_trim`` returns the trimmed audio but not the cut positions, so the
    positions come from the same librosa call and are checked against the frozen
    function on every clip. A disagreement means the rule changed.
    """

    import librosa

    from voice_detector.augmentation import silence_trim

    _, (start, stop) = librosa.effects.trim(waveform, top_db=trim.top_db)
    start, stop = int(start), int(stop)
    frozen = silence_trim(
        waveform,
        sample_rate=sample_rate_hz,
        top_db=trim.top_db,
        min_duration_seconds=trim.min_duration_seconds,
    )
    if frozen.kept_original:
        min_samples = int(round(sample_rate_hz * trim.min_duration_seconds))
        same = stop - start < min_samples and np.array_equal(frozen.waveform, waveform)
    else:
        same = np.array_equal(frozen.waveform, waveform[start:stop])
    if not same:
        raise RuntimeError("the measured silence disagrees with the frozen silence_trim rule")
    return start, stop, bool(frozen.kept_original)


def measure_waveform(
    waveform: np.ndarray, *, sample_rate_hz: int, spec: ExplorationSpec
) -> ClipMeasurement:
    """Measure edge silence, zero padding, level and clipping of one mono clip."""

    if waveform.ndim != 1 or waveform.size == 0:
        raise ValueError(f"expected a non-empty mono waveform, got shape {waveform.shape}")
    if not np.all(np.isfinite(waveform)):
        raise ValueError("the waveform contains non-finite samples")

    n = waveform.size
    start, stop, kept_original = _frozen_trim_edges(
        waveform, sample_rate_hz=sample_rate_hz, trim=spec.trim
    )
    nonzero = np.flatnonzero(waveform)
    leading_zeros = int(nonzero[0]) if nonzero.size else n
    trailing_zeros = int(n - 1 - nonzero[-1]) if nonzero.size else n
    peak = float(np.max(np.abs(waveform)))
    peak_dbfs = 20.0 * math.log10(max(peak, 1e-10))
    longest_clipped = max(
        _longest_run(waveform >= _FULL_SCALE_POSITIVE),
        _longest_run(waveform <= _FULL_SCALE_NEGATIVE),
    )
    return ClipMeasurement(
        leading_silence_seconds=start / sample_rate_hz,
        trailing_silence_seconds=(n - stop) / sample_rate_hz,
        edge_silence_ratio=(start + n - stop) / n,
        leading_zero_seconds=leading_zeros / sample_rate_hz,
        trailing_zero_seconds=trailing_zeros / sample_rate_hz,
        trim_kept_original=kept_original,
        shorter_than_trim_minimum=n < round(sample_rate_hz * spec.trim.min_duration_seconds),
        peak_dbfs=peak_dbfs,
        near_silent=peak_dbfs < spec.near_silence_peak_dbfs,
        clipped=longest_clipped >= spec.clipping_min_run_samples,
        padded_start=leading_zeros >= spec.padding_min_seconds * sample_rate_hz,
        padded_end=trailing_zeros >= spec.padding_min_seconds * sample_rate_hz,
    )


def _measure_row(
    row: Mapping[str, Any], spec: ExplorationSpec, decode: Callable[[str, int], np.ndarray]
) -> dict[str, Any]:
    clip_id = str(row["clip_id"])
    try:
        waveform = decode(str(row["local_path"]), EXPECTED_SAMPLE_RATE_HZ)
        expected = round(float(row["duration_seconds"]) * EXPECTED_SAMPLE_RATE_HZ)
        if waveform.size != expected:
            raise ValueError(f"decoded {waveform.size} samples, the manifest says {expected}")
        measured = measure_waveform(waveform, sample_rate_hz=EXPECTED_SAMPLE_RATE_HZ, spec=spec)
    except Exception as exc:  # noqa: BLE001 - add clip context, then re-raise
        raise RuntimeError(f"measuring clip {clip_id!r} failed: {exc}") from exc
    return {**{name: row[name] for name in _IDENTITY_COLUMNS}, **asdict(measured)}


def _measure_chunk(
    task: tuple[
        list[Mapping[str, Any]], ExplorationSpec, Callable[[str, int], np.ndarray]
    ],
) -> list[dict[str, Any]]:
    rows, spec, decode = task
    return [_measure_row(row, spec, decode) for row in rows]


def measure_clips(
    rows: Sequence[Mapping[str, Any]],
    *,
    spec: ExplorationSpec,
    workers: int = 1,
    decode: Callable[[str, int], np.ndarray] = default_decode,
    progress: Callable[[str], None] | None = None,
) -> list[dict[str, Any]]:
    """Measure train and development clips; one record per clip, sorted by clip ID.

    Refuses any other partition before decoding anything. The result does not
    depend on ``workers``. With more than one worker ``decode`` must be picklable.
    """

    if workers < 1:
        raise ValueError("workers must be at least 1")
    refused = sorted({str(row["official_split"]) for row in rows} - set(MEASURED_SPLITS))
    if refused:
        raise ExplorationRefused(
            "partition_not_measurable",
            partitions=refused,
            hint="only train and development audio may be decoded for the exploration",
        )
    ordered = sorted(rows, key=lambda row: str(row["clip_id"]))
    tasks = [
        (ordered[i : i + _CHUNK_SIZE], spec, decode)
        for i in range(0, len(ordered), _CHUNK_SIZE)
    ]
    records: list[dict[str, Any]] = []

    def collect(chunks: Iterable[list[dict[str, Any]]]) -> None:
        for chunk in chunks:
            records.extend(chunk)
            if progress is not None:
                progress(f"measured {len(records)}/{len(ordered)} clips")

    if workers == 1 or len(tasks) < 2:
        collect(map(_measure_chunk, tasks))
        return records
    with contextlib.ExitStack() as stack:
        stack.enter_context(pinned_thread_env())
        pool = ProcessPoolExecutor(
            max_workers=min(workers, len(tasks)),
            mp_context=multiprocessing.get_context("spawn"),
        )
        stack.callback(pool.shutdown, wait=True, cancel_futures=True)
        collect(pool.map(_measure_chunk, tasks))
    return records


def write_table(records: Sequence[Mapping[str, Any]], path: Path) -> str:
    """Write the per-clip table and return its SHA-256."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f"{path.name}.tmp")
    with temp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=TABLE_COLUMNS)
        writer.writeheader()
        for record in records:
            writer.writerow({k: "" if record[k] is None else record[k] for k in TABLE_COLUMNS})
    os.replace(temp, path)
    return file_checksum(path)


def read_table(path: Path) -> list[dict[str, Any]]:
    """Read a table written by :func:`write_table` back to the same records."""

    text = {"clip_id", "speaker_id", "attack_id", "label", "official_split", "development_role"}
    flags = set(FLAGS)
    records: list[dict[str, Any]] = []
    with Path(path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != TABLE_COLUMNS:
            raise ValueError(f"{Path(path).name} does not have the expected columns")
        for row in reader:
            records.append(
                {
                    name: (value or None)
                    if name in text
                    else value == "True"
                    if name in flags
                    else float(value)
                    for name, value in row.items()
                }
            )
    return records


# ---------------------------------------------------------------------------
# Catalog counts
# ---------------------------------------------------------------------------


def catalog_queries() -> dict[str, str]:
    """The packaged SQL queries by name."""

    text = (resources.files("voice_detector") / "sql" / "catalog_counts.sql").read_text(
        encoding="utf-8"
    )
    parts = re.split(r"^-- name: (\w+)$", text, flags=re.MULTILINE)
    return dict(zip(parts[1::2], (part.strip() for part in parts[2::2]), strict=True))


def run_catalog_queries(catalog: Path | str) -> dict[str, list[dict[str, Any]]]:
    """Run every packaged query on a manifest catalog, opened read-only."""

    conn = sqlite3.connect(f"{Path(catalog).resolve().as_uri()}?mode=ro", uri=True)
    try:
        conn.row_factory = sqlite3.Row
        return {
            name: [dict(row) for row in conn.execute(query)]
            for name, query in catalog_queries().items()
        }
    finally:
        conn.close()


def _bin_of(duration: float, bins: Sequence[DurationBin]) -> str:
    for candidate in bins:
        if (
            candidate.upper is None
            or duration < candidate.upper
            or (candidate.upper_inclusive and duration == candidate.upper)
        ):
            return candidate.bin_id
    raise ValueError("the last duration bin must be open")


def duration_counts(
    rows: Iterable[Mapping[str, Any]], bins: Sequence[DurationBin]
) -> dict[str, dict[str, Any]]:
    """Clips per frozen duration bin and outside the serving limits, per partition.

    Train and development are split by class. Every other partition is counted
    as a whole, because the evaluation classes must not be compared.
    """

    grouped: dict[str, dict[str, list[float]]] = {}
    for row in rows:
        split = str(row["official_split"])
        group = str(row["label"]) if split in MEASURED_SPLITS else "all_clips"
        grouped.setdefault(split, {}).setdefault(group, []).append(float(row["duration_seconds"]))
    result: dict[str, dict[str, Any]] = {}
    for split in (name for name in ALL_SPLITS if name in grouped):
        result[split] = {}
        for group, durations in sorted(grouped[split].items()):
            counts = Counter(_bin_of(value, bins) for value in durations)
            result[split][group] = {
                "clips": len(durations),
                "bins": {b.bin_id: counts.get(b.bin_id, 0) for b in bins},
                "below_serving_minimum": sum(v < MIN_DURATION_SECONDS for v in durations),
                "above_serving_maximum": sum(v > MAX_DURATION_SECONDS for v in durations),
            }
    return result


# ---------------------------------------------------------------------------
# Class comparison
# ---------------------------------------------------------------------------


def _column(records: Sequence[Mapping[str, Any]], name: str) -> np.ndarray:
    return np.array([record[name] for record in records], dtype=np.float64)


def _spoof_mask(records: Sequence[Mapping[str, Any]]) -> np.ndarray:
    return np.array([record["label"] == "spoof" for record in records], dtype=bool)


def _describe(values: np.ndarray) -> dict[str, float]:
    q25, median, q75 = np.percentile(values, [25, 50, 75])
    return {
        "mean": float(values.mean()),
        "q25": float(q25),
        "median": float(median),
        "q75": float(q75),
        "max": float(values.max()),
    }


def _groups(records: Sequence[Mapping[str, Any]]) -> dict[str, list[Mapping[str, Any]]]:
    """Bona fide, all spoof, then each attack."""

    groups = {
        "bonafide": [r for r in records if r["label"] == "bonafide"],
        "spoof": [r for r in records if r["label"] == "spoof"],
    }
    for attack in sorted({str(r["attack_id"]) for r in groups["spoof"]}):
        groups[attack] = [r for r in groups["spoof"] if r["attack_id"] == attack]
    return groups


def compare_classes(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compare the measurements by class and by attack within one partition.

    ``auc_vs_bonafide`` is the ROC AUC of one measurement alone with spoof as the
    positive class: 0.5 means no difference, above 0.5 larger values for spoof,
    below 0.5 smaller ones. It is never folded, so opposite attacks stay visible.
    """

    from sklearn.metrics import roc_auc_score

    splits = {str(record["official_split"]) for record in records}
    if len(splits) != 1 or not splits <= set(MEASURED_SPLITS):
        raise ValueError(f"class comparison needs one of {MEASURED_SPLITS}, got {sorted(splits)}")
    groups = _groups(records)
    bonafide = groups["bonafide"]
    if not bonafide or not groups["spoof"]:
        raise ValueError("class comparison needs both classes")

    result: dict[str, Any] = {}
    for name, members in groups.items():
        entry: dict[str, Any] = {
            "clips": len(members),
            "speakers": len({record["speaker_id"] for record in members}),
            "measurements": {m: _describe(_column(members, m)) for m in COMPARED_MEASUREMENTS},
            "flags": {flag: sum(bool(record[flag]) for record in members) for flag in FLAGS},
        }
        if name != "bonafide":
            truth = np.concatenate([np.zeros(len(bonafide)), np.ones(len(members))])
            entry["auc_vs_bonafide"] = {
                m: float(
                    roc_auc_score(
                        truth, np.concatenate([_column(bonafide, m), _column(members, m)])
                    )
                )
                for m in COMPARED_MEASUREMENTS
            }
        result[name] = entry
    return result


# ---------------------------------------------------------------------------
# Shortcut-only baseline
# ---------------------------------------------------------------------------


def feature_matrix(
    records: Sequence[Mapping[str, Any]], features: Sequence[str]
) -> np.ndarray:
    """Model inputs, limited to ``ALLOWED_FEATURES``."""

    return np.column_stack([_column(records, name) for name in _check_features(features)])


def speaker_interval(
    scores: np.ndarray,
    is_spoof: np.ndarray,
    speaker_ids: Sequence[str],
    spec: BootstrapSpec,
) -> dict[str, Any]:
    """Speaker-grouped percentile interval for the EER.

    A resample that draws no speaker of one class has no EER. Those are left out
    and ``n_valid_resamples`` records how many remain.
    """

    from voice_detector.eval_supplementary import resample_weights, resampled_metrics

    speakers, index = np.unique(np.asarray(speaker_ids), return_inverse=True)
    if speakers.size < 2:
        raise ExplorationRefused(
            "too_few_speakers_for_bootstrap",
            speakers=int(speakers.size),
            hint="the speaker-grouped bootstrap needs at least 2 speakers in every scored subset",
        )
    weights = resample_weights(len(speakers), spec.n_resamples, spec.seed)
    # The threshold only feeds metrics that are not requested here.
    values = resampled_metrics(scores, is_spoof, index, 0.0, weights, ("eer",))["eer"]
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        raise ExplorationRefused(
            "no_resample_with_both_classes", n_resamples=spec.n_resamples
        )
    alpha = 1.0 - spec.confidence_level
    return {
        "ci_lower": float(np.percentile(finite, 100 * alpha / 2)),
        "ci_upper": float(np.percentile(finite, 100 * (1 - alpha / 2))),
        "confidence_level": spec.confidence_level,
        "n_resamples": spec.n_resamples,
        "n_valid_resamples": int(finite.size),
    }


def _evaluate_subset(
    records: Sequence[Mapping[str, Any]], scores: np.ndarray, spec: ExplorationSpec
) -> dict[str, Any]:
    metrics = evaluate_clip_scores(
        [str(r["clip_id"]) for r in records],
        [str(r["label"]) for r in records],
        scores,
        threshold=None,
        score_direction=SCORE_DIRECTION,
    )
    if metrics.eer is None:
        raise ValueError("the baseline needs both classes in every scored subset")
    spoof_speakers = {r["speaker_id"] for r in records if r["label"] == "spoof"}
    return {
        "eer": metrics.eer,
        "eer_interval": speaker_interval(
            scores, _spoof_mask(records), [str(r["speaker_id"]) for r in records], spec.bootstrap
        ),
        "roc_auc": metrics.roc_auc,
        "bonafide": metrics.n_bonafide,
        "spoof": metrics.n_spoof,
        "speakers": len({r["speaker_id"] for r in records}),
        "speakers_with_spoof": len(spoof_speakers),
    }


def read_pooled_interval(
    interval: Mapping[str, float], shortcut_if_ci_upper_below: float
) -> str:
    """Three-way reading of the pooled EER interval, declared before the run.

    ``shortcut_if_ci_upper_below`` is the chance line for the "found" side; the
    reversed side uses its mirror ``1 - shortcut_if_ci_upper_below`` so one
    declared knob fixes both and the two verdicts cannot overlap (the loader
    requires the value to be in ``(0, 0.5]``). Strict inequalities send an
    interval that merely touches the chance line to "no cue".
    """

    if interval["ci_upper"] < shortcut_if_ci_upper_below:
        return "pooled_linear_shortcut_found"
    if interval["ci_lower"] > 1.0 - shortcut_if_ci_upper_below:
        return "pooled_linear_cue_reversed"
    return "no_pooled_linear_cue_found"


def run_shortcut_baseline(
    records: Sequence[Mapping[str, Any]], spec: ExplorationSpec
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Fit the baseline on train and score development once.

    Returns the result and one score per development clip. No threshold is
    chosen and nothing is tuned. ``select`` is the primary result; the whole
    development partition is reported only because the published development
    EERs of the real models use it.
    """

    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    train = [r for r in records if r["official_split"] == "train"]
    development = [r for r in records if r["official_split"] == "development"]
    if len(train) + len(development) != len(records):
        raise ValueError("the baseline accepts train and development records only")

    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "lr",
                LogisticRegression(
                    C=spec.C,
                    class_weight=spec.class_weight,
                    solver="lbfgs",
                    max_iter=1000,
                    random_state=spec.seed,
                ),
            ),
        ]
    )
    pipeline.fit(feature_matrix(train, spec.features), _spoof_mask(train).astype(np.int32))
    scores = pipeline.decision_function(feature_matrix(development, spec.features)).astype(
        np.float64
    )

    select = np.array([r["development_role"] == ROLE_SELECT for r in development], dtype=bool)
    spoof_speakers = {
        r["speaker_id"]
        for r in development
        if r["label"] == "spoof" and r["development_role"] == ROLE_SELECT
    }
    both = select & np.array([r["speaker_id"] in spoof_speakers for r in development], dtype=bool)

    def subset(mask: np.ndarray) -> dict[str, Any]:
        chosen = [r for r, keep in zip(development, mask, strict=True) if keep]
        return _evaluate_subset(chosen, scores[mask], spec)

    spoof = _spoof_mask(development)
    attacks = np.array([str(r["attack_id"]) for r in development])
    primary = subset(select)
    reading = read_pooled_interval(primary["eer_interval"], spec.shortcut_if_ci_upper_below)
    scaler, model = pipeline.named_steps["scaler"], pipeline.named_steps["lr"]
    result = {
        "features": list(spec.features),
        "train_clips": len(train),
        "select": primary,
        "select_per_attack": {
            str(attack): subset(select & (~spoof | (attacks == attack)))
            for attack in np.unique(attacks[select & spoof])
        },
        "select_speakers_with_both_classes": subset(both),
        "development_all": subset(np.ones(len(development), dtype=bool)),
        "reading": reading,
        "model": {
            "scaler_mean": dict(zip(spec.features, scaler.mean_.tolist(), strict=True)),
            "scaler_scale": dict(zip(spec.features, scaler.scale_.tolist(), strict=True)),
            "coefficients": dict(zip(spec.features, model.coef_[0].tolist(), strict=True)),
            "intercept": float(model.intercept_[0]),
        },
        "score_direction": SCORE_DIRECTION,
    }
    clip_scores = [
        {
            "clip_id": r["clip_id"],
            "development_role": r["development_role"],
            "label": r["label"],
            "score": float(score),
        }
        for r, score in zip(development, scores, strict=True)
    ]
    return result, clip_scores


# ---------------------------------------------------------------------------
# Files outside the manifest
# ---------------------------------------------------------------------------

_ENROLLMENT_ID = re.compile(r"LA_[TDE]_A\d+")


def audit_dataset_files(la_root: Path, rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Compare protocol entries, manifest rows and FLAC file names per partition.

    Reads protocol text and directory listings only, never audio. Files that are
    not in the manifest are checked against the enrollment lists of the
    speaker-verification task, which is where the known extra files come from.
    """

    in_manifest: dict[str, set[str]] = {split: set() for split in SPLIT_AUDIO_SUBDIR}
    for row in rows:
        in_manifest[str(row["official_split"])].add(str(row["clip_id"]))
    enrollment: set[str] = set()
    for path in sorted((la_root / "ASVspoof2019_LA_asv_protocols").glob("*.trn.txt")):
        enrollment.update(_ENROLLMENT_ID.findall(path.read_text(encoding="utf-8")))

    result: dict[str, Any] = {}
    for split, subdir in SPLIT_AUDIO_SUBDIR.items():
        protocol = la_root / CM_PROTOCOL_SUBDIR / CM_PROTOCOL_FILES[split]
        listed = {entry.clip_id for entry in parse_protocol_file(protocol, split)}
        on_disk = {path.stem for path in (la_root / subdir / "flac").glob("*.flac")}
        extra = on_disk - in_manifest[split]
        result[split] = {
            "protocol_clips": len(listed),
            "manifest_clips": len(in_manifest[split]),
            "protocol_clips_excluded": len(listed - in_manifest[split]),
            "files_outside_manifest": len(extra),
            "of_which_asv_enrollment": len(extra & enrollment),
        }
    return result


# ---------------------------------------------------------------------------
# Privacy check on the committed reports
# ---------------------------------------------------------------------------


def find_private_content(text: str, *, hostname: str | None = None) -> list[str]:
    """Names of the kinds of content that must not reach a committed report."""

    patterns = {
        "clip_id": r"LA_[TDE]_A?\d+",
        "speaker_id": r"\bLA_\d{4}\b",
        "absolute_path": r"(?<![\w/.-])(?:~|/[\w.-]+)/[\w.-]+",
    }
    found = [name for name, pattern in patterns.items() if re.search(pattern, text, re.MULTILINE)]
    full_name = (socket.gethostname() if hostname is None else hostname).lower()
    names = {full_name, full_name.split(".")[0]} - {"", "localhost"}
    if any(re.search(rf"(?<![\w-]){re.escape(name)}(?![\w-])", text.lower()) for name in names):
        found.append("hostname")
    return found


# ---------------------------------------------------------------------------
# Report text
# ---------------------------------------------------------------------------


def _table(header: Sequence[str], rows: Iterable[Sequence[Any]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return [*lines, ""]


def _percent(value: float) -> str:
    return f"{100 * value:.2f}%"


def _eer_cell(result: Mapping[str, Any]) -> str:
    interval = result["eer_interval"]
    return (
        f"{_percent(result['eer'])} "
        f"[{_percent(interval['ci_lower'])}, {_percent(interval['ci_upper'])}]"
    )


_MEASUREMENT_LABELS = {
    "duration_seconds": "Duration (s)",
    "leading_silence_seconds": "Leading silence (s)",
    "trailing_silence_seconds": "Trailing silence (s)",
    "edge_silence_ratio": "Edge silence ratio",
    "leading_zero_seconds": "Leading zeros (s)",
    "trailing_zero_seconds": "Trailing zeros (s)",
}
_READINGS = {
    "pooled_linear_shortcut_found": (
        "**Pooled linear shortcut found.** The whole interval is below {found}, so duration and "
        "edge silence alone separate the classes to some degree."
    ),
    "pooled_linear_cue_reversed": (
        "**Pooled linear cue reversed.** The whole interval is above {reversed}, so the linear "
        "combination of duration and edge silence learned on train separates the development "
        "classes in the *opposite* direction \u2014 a real but inverted cue, not the absence of "
        "one. See the single measurements per attack above."
    ),
    "no_pooled_linear_cue_found": (
        "**No pooled linear cue found.** The interval {span}, so duration and edge silence "
        "alone do not separate the classes in a consistent direction. This does not mean that "
        "there is no shortcut: attacks that differ from human speech in opposite directions can "
        "cancel in a pooled EER \u2014 see the single measurements per attack above."
    ),
}


def reading_text(reading: str, shortcut_if_ci_upper_below: float) -> str:
    """The sentence for a reading, with the bounds ``read_pooled_interval`` applied."""

    found = f"{100 * shortcut_if_ci_upper_below:g}%"
    reversed_above = f"{100 * (1.0 - shortcut_if_ci_upper_below):g}%"
    span = (
        f"spans {found}"
        if found == reversed_above
        else f"is neither wholly below {found} nor wholly above {reversed_above}"
    )
    return _READINGS[reading].format(found=found, reversed=reversed_above, span=span)


def _earlier_run_line(entry: Mapping[str, Any]) -> str:
    if entry["previous_run_id"]:
        return f"- run `{entry['previous_run_id']}`: {entry['reason']}"
    if entry["previous_scores_sha256"]:
        return f"- an earlier unfinished run: {entry['reason']}"
    return f"- an earlier run that stopped before its scores were recorded: {entry['reason']}"


def render_summary(report: Mapping[str, Any]) -> str:
    """The committed Markdown summary."""

    catalog, comparison = report["catalog"], report["class_comparison"]
    baseline, provenance = report["shortcut_baseline"], report["provenance"]
    lines = [
        "# Data exploration of ASVspoof 2019 LA",
        "",
        "Generated by `voice-detector explore-data` for issue #6, after the `v0.1.0` release. "
        "The numbers are descriptive. They change no model, threshold or locked result.",
        "",
        f"Run `{provenance['run_id']}`, commit `{provenance['git_commit'][:12]}`, "
        f"manifest `{provenance['manifest_hash'][:12]}`. "
        f"All values: `{REPORT_JSON_NAME}`. Exclusions: `{EXCLUSIONS_NAME}`.",
        "",
        "## Clips per partition",
        "",
        *_table(
            ("Partition", "Clips", "Speakers", "Bona fide", "Spoof", "Spoof per bona fide"),
            (
                (
                    r["official_split"],
                    f"{r['clips']:,}",
                    r["speakers"],
                    f"{r['bonafide']:,}",
                    f"{r['spoof']:,}",
                    r["spoof_per_bonafide"],
                )
                for r in catalog["partition_counts"]
            ),
        ),
        *_table(
            ("Development role", "Clips", "Speakers", "With spoof clips", "Bona fide", "Spoof"),
            (
                (
                    r["development_role"],
                    f"{r['clips']:,}",
                    r["speakers"],
                    r["speakers_with_spoof"],
                    f"{r['bonafide']:,}",
                    f"{r['spoof']:,}",
                )
                for r in catalog["development_role_counts"]
            ),
        ),
        "Spoof clips per attack:",
        "",
        *_table(
            ("Partition", "Attack", "Clips"),
            (
                (r["official_split"], r["attack_id"], f"{r['clips']:,}")
                for r in catalog["attack_counts"]
            ),
        ),
        "Audio format:",
        "",
        *_table(
            ("Partition", "Sample rate (Hz)", "Channels", "Clips"),
            (
                (r["official_split"], r["sample_rate_hz"], r["channels"], f"{r['clips']:,}")
                for r in catalog["audio_format_counts"]
            ),
        ),
        "## Clip durations",
        "",
        "Clips per frozen duration bin. The evaluation classes are not separated, by design.",
        "",
    ]
    bin_ids = [entry["bin_id"] for entry in report["duration_bins"]]
    lines += _table(
        ("Partition", "Class", *bin_ids, "Outside the serving limits"),
        (
            (
                split,
                group.replace("_", " "),
                *(f"{entry['bins'][b]:,}" for b in bin_ids),
                f"{entry['below_serving_minimum'] + entry['above_serving_maximum']:,}",
            )
            for split, groups in report["durations"].items()
            for group, entry in groups.items()
        ),
    )
    lines += [
        "## Silence, padding and clipping by class",
        "",
        "Train and development only. Evaluation audio was not decoded for this analysis, so it "
        "has no silence or clipping check. That is a scope decision, not a finding.",
        "",
        "Leading and trailing silence is what the frozen silence-trim diagnostic would cut: "
        f"audio more than {report['trim']['top_db']:g} dB below the loudest frame, in 32 ms steps. "
        "On synthetic audio it reads short by 32-63 ms at the start and 63-96 ms at the end. "
        "It measures energy, not speech, and cannot tell digital zeros from quiet noise, so "
        "runs of exact zeros are measured separately and count as padding from "
        f"{1000 * report['spec']['measurement']['padding_min_seconds']:g} ms. The ratio counts "
        "the two ends only, not pauses inside the speech. For a clip the rule would keep whole, "
        "nothing is cut; it appears in the \"Trim kept the original\" row below.",
        "",
    ]
    for split, groups in comparison.items():
        lines += [
            f"### {split.capitalize()}",
            "",
            "Median [25th, 75th percentile]:",
            "",
            *_table(
                ("Measurement", *groups),
                (
                    (
                        label,
                        *(
                            f"{s['median']:.2f} [{s['q25']:.2f}, {s['q75']:.2f}]"
                            for s in (g["measurements"][name] for g in groups.values())
                        ),
                    )
                    for name, label in _MEASUREMENT_LABELS.items()
                ),
            ),
            "Clips flagged:",
            "",
            *_table(
                ("Check", *groups),
                [
                    ("Clips", *(f"{g['clips']:,}" for g in groups.values())),
                    ("Speakers", *(g["speakers"] for g in groups.values())),
                    *(
                        (label, *(f"{g['flags'][flag]:,}" for g in groups.values()))
                        for flag, label in FLAG_LABELS.items()
                    ),
                ],
            ),
            "ROC AUC of each measurement alone against bona fide (0.5: no difference; above: "
            "larger for spoof; below: smaller for spoof):",
            "",
            *_table(
                ("Measurement", *(name for name in groups if name != "bonafide")),
                (
                    (
                        label,
                        *(
                            f"{g['auc_vs_bonafide'][name]:.3f}"
                            for key, g in groups.items()
                            if key != "bonafide"
                        ),
                    )
                    for name, label in _MEASUREMENT_LABELS.items()
                ),
            ),
        ]
    select, both = baseline["select"], baseline["select_speakers_with_both_classes"]
    level = f"{100 * select['eer_interval']['confidence_level']:g}%"
    lines += [
        "## Shortcut-only baseline",
        "",
        "Logistic Regression on duration, leading silence and trailing silence only, with one "
        "fixed setting, fitted on train. No threshold was chosen, so only threshold-free scores "
        "are shown \u2014 EER and ROC AUC \u2014 not macro F1 or balanced accuracy, which need an "
        "operating point.",
        "",
        *_table(
            ("Clips", f"EER [{level} interval]", "ROC AUC", "Bona fide", "Spoof", "Speakers"),
            (
                (
                    label,
                    _eer_cell(r),
                    f"{r['roc_auc']:.3f}",
                    f"{r['bonafide']:,}",
                    f"{r['spoof']:,}",
                    f"{r['speakers']} ({r['speakers_with_spoof']} with spoof)",
                )
                for label, r in (
                    ("`select` role (primary)", select),
                    ("`select`, speakers with both classes", both),
                    ("All development (secondary)", baseline["development_all"]),
                )
            ),
        ),
        f"On the `select` role, each attack scored against the same {select['bonafide']:,} bona "
        "fide clips:",
        "",
        *_table(
            ("Attack", "Spoof clips", f"EER [{level} interval]", "ROC AUC"),
            (
                (attack, f"{r['spoof']:,}", _eer_cell(r), f"{r['roc_auc']:.3f}")
                for attack, r in baseline["select_per_attack"].items()
            ),
        ),
        "Reading, by the rule declared before the run: "
        + reading_text(
            baseline["reading"], report["spec"]["reading_rule"]["shortcut_if_ci_upper_below"]
        ),
        "",
        "Limits:",
        "",
        f"- {select['speakers'] - select['speakers_with_spoof']} of the {select['speakers']} "
        "`select` speakers have no spoof clips, so a class difference can partly be a speaker "
        "difference. The second row leaves those speakers out.",
        "- It covers the development attacks only. The unseen evaluation attacks may differ.",
        "- It shows what the dataset allows, not how much the CNN relies on silence.",
        "- The model is linear, so it can miss a non-linear cue.",
        "- Compare the all-development EER, not the `select` one, with the published development "
        "EERs of the real models, which use the same clips. Do not compare either with the "
        "locked evaluation.",
        "",
    ]
    if report["rerun_history"]:
        lines += [
            "## Earlier runs",
            "",
            "This is not the first run that scored, or started to score, the `select` role:",
            "",
            *(_earlier_run_line(entry) for entry in report["rerun_history"]),
            "",
        ]
    return "\n".join(lines)


def render_exclusions(report: Mapping[str, Any]) -> str:
    """The committed Markdown exclusion report."""

    files, comparison = report["dataset_files"], report["class_comparison"]
    durations = [entry for groups in report["durations"].values() for entry in groups.values()]
    protocol = sum(entry["protocol_clips"] for entry in files.values())
    excluded = sum(entry["protocol_clips_excluded"] for entry in files.values())
    extra = sum(entry["files_outside_manifest"] for entry in files.values())
    enrollment = sum(entry["of_which_asv_enrollment"] for entry in files.values())
    short = sum(entry["below_serving_minimum"] for entry in durations)
    long = sum(entry["above_serving_maximum"] for entry in durations)
    repeated = report["catalog"]["repeated_checksums"][0]
    provenance = report["provenance"]
    lines = [
        "# Exclusion report for ASVspoof 2019 LA",
        "",
        f"Generated by `voice-detector explore-data` for issue #6 (run `{provenance['run_id']}`, "
        f"manifest `{provenance['manifest_hash'][:12]}`). Provenance and licence: `docs/data.md`.",
        "",
        f"**{excluded:,} of {protocol:,} protocol clips are excluded.** Nothing was removed "
        "because of what this exploration found, and nothing may be: the locked evaluation is "
        "final.",
        "",
        "## Not used",
        "",
        *_table(
            ("What", "Count", "Reason", "Recorded"),
            (
                (
                    "Physical Access (PA) partition",
                    "whole archive",
                    "Out of scope; the archive was deleted and never extracted",
                    "2026-10-11, `docs/data.md`",
                ),
                (
                    "Speaker-verification (ASV) protocols and scores",
                    "2 folders",
                    "They belong to a different task",
                    "2026-10-11, `docs/data.md`",
                ),
                (
                    "Audio files that are not in the manifest",
                    f"{extra:,}",
                    f"Not listed in a countermeasure protocol; {enrollment:,} of them are listed "
                    "as ASV enrollment clips",
                    "2026-12-16 (issue #77), counted again by this run",
                ),
            ),
        ),
        *_table(
            ("Partition", "Protocol clips", "In the manifest", "Excluded", "Other audio files"),
            (
                (
                    split,
                    f"{entry['protocol_clips']:,}",
                    f"{entry['manifest_clips']:,}",
                    f"{entry['protocol_clips_excluded']:,}",
                    f"{entry['files_outside_manifest']:,}",
                )
                for split, entry in files.items()
            ),
        ),
        "## Kept, but worth knowing",
        "",
        f"- **Outside the serving limits:** {short:,} clips are shorter than "
        f"{MIN_DURATION_SECONDS:g} s and {long:,} are longer than {MAX_DURATION_SECONDS:g} s. "
        "They are used here, but the API refuses such uploads.",
        f"- **Byte-identical files:** {repeated['clips']:,} clips share a checksum with another "
        "clip. The same recording encoded differently would not be found this way.",
        "",
        "Train and development clips with a flag. They stay in the data:",
        "",
        *_table(
            ("Partition", "Class", "Clips", "Near-silent", "Clipped"),
            (
                (
                    split,
                    label,
                    f"{groups[label]['clips']:,}",
                    f"{groups[label]['flags']['near_silent']:,}",
                    f"{groups[label]['flags']['clipped']:,}",
                )
                for split, groups in comparison.items()
                for label in ("bonafide", "spoof")
            ),
        ),
        "Near-silent: peak below "
        f"{report['spec']['measurement']['near_silence_peak_dbfs']:g} dBFS. Clipped: at least "
        f"{report['spec']['measurement']['clipping_min_run_samples']} consecutive samples of one "
        "sign at full scale. The list of flagged clips stays local; its SHA-256 is "
        f"`{provenance['flagged_clips_sha256']}`.",
        "",
        "## Not checked",
        "",
        "- Silence and clipping in evaluation audio, which was not decoded for this analysis.",
        "- Overlap between original source recordings (deviation D2).",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Figures (ignored path)
# ---------------------------------------------------------------------------

_CLASS_COLORS = {"bonafide": "#257de0", "spoof": "#f47230"}
_TRIM_STEP_SECONDS = 512 / EXPECTED_SAMPLE_RATE_HZ  # the hop of the frozen trim rule
_INK, _MUTED, _GRID = "#191919", "#666666", "#e4e4e4"


def _style(axis: Any) -> None:
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color(_GRID)
    axis.tick_params(colors=_MUTED, length=0, labelsize=9)
    axis.grid(axis="y", color=_GRID, linewidth=0.8)
    axis.set_axisbelow(True)


def histogram_by_class(
    values: np.ndarray, spoof: np.ndarray, *, max_bins: int = 40
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Edges and per-class counts for one distribution panel.

    Bin widths are whole 32 ms trim steps so silence values do not straddle a
    boundary, and every edge is nudged by ``-1e-9`` so a value sitting exactly on
    a step (silence is an integer number of steps) falls inside one bin instead of
    scattering across two on floating-point noise. The last bin absorbs longer
    clips, so the returned counts sum to each class's clip count.
    """

    top = max(float(np.percentile(values, 99)), _TRIM_STEP_SECONDS)
    width = _TRIM_STEP_SECONDS * math.ceil(top / max_bins / _TRIM_STEP_SECONDS)
    edges = width * np.arange(math.ceil(top / width) + 1) - 1e-9
    counts = {
        cls: np.histogram(np.minimum(values[mask], edges[-1]), bins=edges)[0]
        for cls, mask in (("bonafide", ~spoof), ("spoof", spoof))
    }
    return edges, counts


def write_figures(
    records: Sequence[Mapping[str, Any]], comparison: Mapping[str, Any], out_dir: Path
) -> list[Path]:
    """Write the distribution and per-attack figures as PNG files."""

    from matplotlib.figure import Figure

    out_dir.mkdir(parents=True, exist_ok=True)
    shown = {name: _MEASUREMENT_LABELS[name] for name in ALLOWED_FEATURES}

    distributions = Figure(figsize=(11, 6), layout="constrained")
    grid = distributions.subplots(len(comparison), len(shown), squeeze=False)
    for axes, split in zip(grid, comparison, strict=True):
        members = [r for r in records if r["official_split"] == split]
        spoof = _spoof_mask(members)
        for axis, (name, label) in zip(axes, shown.items(), strict=True):
            values = _column(members, name)
            # At most 40 bins up to the 99th percentile; longer clips go in the last
            # one. Widths are whole 32 ms trim steps and edges are nudged off the
            # steps, or silence (an integer number of steps) would scatter into gaps.
            edges, counts = histogram_by_class(values, spoof)
            for cls, mask in (("bonafide", ~spoof), ("spoof", spoof)):
                axis.stairs(
                    100 * counts[cls] / mask.sum(),
                    edges,
                    color=_CLASS_COLORS[cls],
                    linewidth=2,
                    label="Bona fide" if cls == "bonafide" else "Spoof",
                )
            _style(axis)
            axis.set_xlabel(f"{label}, last bin includes longer", color=_MUTED, fontsize=9)
            axis.set_title(split.capitalize(), color=_INK, fontsize=10, loc="left")
        axes[0].set_ylabel("Clips in class (%)", color=_MUTED, fontsize=9)
    grid[0][0].legend(frameon=False, labelcolor=_INK, fontsize=9)
    distributions.suptitle("Duration and edge silence by class", color=_INK, fontsize=12)

    per_attack = Figure(figsize=(11, 6), layout="constrained")
    grid = per_attack.subplots(len(comparison), len(shown), squeeze=False, sharey=True)
    for axes, (split, groups) in zip(grid, comparison.items(), strict=True):
        attacks = [name for name in groups if name not in ("bonafide", "spoof")]
        for axis, (name, label) in zip(axes, shown.items(), strict=True):
            axis.axhline(0.5, color=_MUTED, linewidth=1.5, dashes=(6, 4))
            axis.plot(
                attacks,
                [groups[a]["auc_vs_bonafide"][name] for a in attacks],
                "o",
                markersize=9,
                color=_CLASS_COLORS["spoof"],
                markeredgecolor="white",
                markeredgewidth=2,
            )
            _style(axis)
            axis.set_ylim(-0.05, 1.05)
            axis.set_title(f"{split.capitalize()}: {label}", color=_INK, fontsize=10, loc="left")
        axes[0].set_ylabel("ROC AUC against bona fide", color=_MUTED, fontsize=9)
    per_attack.suptitle(
        "One measurement alone, per attack (dashed line, 0.5: no difference)",
        color=_INK,
        fontsize=12,
    )

    paths = [out_dir / "distributions_by_class.png", out_dir / "auc_per_attack.png"]
    for figure, path in zip((distributions, per_attack), paths, strict=True):
        figure.savefig(path, dpi=150, facecolor="white")
    return paths


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f"{path.name}.tmp")
    temp.write_text(text, encoding="utf-8")
    os.replace(temp, path)


def _dump(value: Any) -> str:
    return json.dumps(value, indent=2, sort_keys=False, allow_nan=False) + "\n"


def _tree_is_clean() -> bool | None:
    """Whether tracked files match the commit; ``None`` outside a repository."""

    try:
        result = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None
    return not result.stdout.strip() if result.returncode == 0 else None


def _load_verified_manifest(
    manifest_dir: Path, spec: ExplorationSpec
) -> tuple[Path, list[dict[str, Any]], str]:
    """Read the catalog and prove it is the one the reservation was frozen on."""

    catalog = manifest_dir / "manifest.sqlite"
    if not catalog.is_file():
        raise ExplorationRefused(
            "catalog_not_found",
            catalog=str(catalog),
            hint="rebuild the manifest with build-manifest",
        )
    rows, _ = read_manifest_sqlite(catalog)
    record = json.loads(spec.frozen_reservation.read_text(encoding="utf-8"))
    try:
        verify_frozen_reservation(rows, record)
    except ValueError as error:
        raise ExplorationRefused(
            "manifest_not_verified",
            detail=str(error),
            hint="run build-manifest and reserve-development first",
        ) from error
    return catalog, rows, str(record["manifest_hash_after"])


def run_measure_stage(
    *,
    spec: ExplorationSpec,
    manifest_dir: Path,
    out_dir: Path,
    workers: int,
    decode: Callable[[str, int], np.ndarray] = default_decode,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Measure every train and development clip and write the per-clip table.

    The returned record holds integrity facts only. It says nothing about how the
    classes differ, so it can be checked before ``select`` is scored.
    """

    la_root = os.environ.get(LA_ROOT_ENV_VAR)
    if not la_root:
        raise ExplorationRefused(
            "la_root_not_set", hint=f"set {LA_ROOT_ENV_VAR} to the extracted LA folder"
        )
    catalog, rows, manifest_hash = _load_verified_manifest(manifest_dir, spec)
    files = audit_dataset_files(Path(la_root), rows)

    started = time.perf_counter()
    measured_rows = [row for row in rows if row["official_split"] in MEASURED_SPLITS]
    records = measure_clips(
        measured_rows, spec=spec, workers=workers, decode=decode, progress=progress
    )
    elapsed = time.perf_counter() - started

    table_hash = write_table(records, out_dir / TABLE_NAME)
    flagged = {flag: [r["clip_id"] for r in records if r[flag]] for flag in FLAGS}
    _atomic_write(out_dir / FLAGGED_NAME, _dump(flagged))
    record = {
        "schema_version": EXPLORATION_VERSION,
        "measured_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "manifest_hash": manifest_hash,
        "catalog_sha256": file_checksum(catalog),
        "tracked_files_clean": _tree_is_clean(),
        "source_sha256": spec.source_sha256,
        "table_sha256": table_hash,
        "flagged_clips_sha256": file_checksum(out_dir / FLAGGED_NAME),
        "clips_measured": dict(sorted(Counter(r["official_split"] for r in records).items())),
        "dataset_files": files,
        "workers": workers,
        "measure_seconds": round(elapsed, 1),
    }
    _atomic_write(out_dir / MEASURE_RECORD_NAME, _dump(record))
    return record


def _load_measurements(
    out_dir: Path, spec: ExplorationSpec, manifest_hash: str
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    record_path, table_path = out_dir / MEASURE_RECORD_NAME, out_dir / TABLE_NAME
    flagged_path = out_dir / FLAGGED_NAME
    if not (record_path.is_file() and table_path.is_file() and flagged_path.is_file()):
        raise ExplorationRefused("not_measured", hint="run --stage measure first")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    current = {
        "schema_version": EXPLORATION_VERSION,
        "git_commit": git_commit(),
        "manifest_hash": manifest_hash,
        "source_sha256": spec.source_sha256,
        "table_sha256": file_checksum(table_path),
        "flagged_clips_sha256": file_checksum(out_dir / FLAGGED_NAME),
    }
    changed = sorted(key for key, value in current.items() if record.get(key) != value)
    if changed:
        raise ExplorationRefused(
            "measurements_are_stale", changed=changed, hint="run --stage measure again"
        )
    return record, read_table(table_path)


def _rerun_history(
    report_path: Path, scores_path: Path, unfinished_path: Path, reason: str | None
) -> list[dict[str, Any]]:
    """Refuse to score the ``select`` role again without a reason, keeping the trail.

    The role is consumed the moment ``shortcut_scores.csv`` is written, so a prior
    scores file counts as "already scored" even when the report was never written
    (an earlier run that failed after scoring). A reason is required in that case
    too; with no previous report to chain from, the entry records the orphan scores
    file in place of a previous run id.

    ``unfinished_path`` exists from just before a run scores until its reports
    are written. If it is still there, its trail is the newest one: a report on
    disk may belong to an older run, and the scores of two runs can be identical,
    so the files alone cannot show that the run happened.
    """

    report_exists = report_path.is_file()
    scores_exist = scores_path.is_file()
    unfinished_exists = unfinished_path.is_file()
    if not (report_exists or scores_exist or unfinished_exists):
        return []
    if not reason:
        detail: dict[str, Any] = {
            "hint": "an earlier run scored, or started to score, the select role; "
            "pass --rerun-reason to run it again"
        }
        if report_exists:
            detail["report"] = str(report_path)
        if scores_exist:
            detail["scores"] = str(scores_path)
        if unfinished_exists:
            detail["unfinished"] = str(unfinished_path)
        raise ExplorationRefused("already_scored", **detail)
    if unfinished_exists:
        try:
            unfinished = json.loads(unfinished_path.read_text(encoding="utf-8"))
            earlier = list(unfinished["rerun_history"])
            scores_sha256 = unfinished["scores_sha256"]
        except (ValueError, KeyError, TypeError) as error:
            raise ExplorationRefused(
                "unreadable_run_record",
                record=str(unfinished_path),
                hint="keep a copy, move the file away, and name the lost run in --rerun-reason",
            ) from error
        return [
            *earlier,
            {
                "previous_run_id": None,
                "previous_scores_sha256": scores_sha256,
                "reason": reason,
            },
        ]
    if report_exists:
        previous = json.loads(report_path.read_text(encoding="utf-8"))
        return [
            *previous["rerun_history"],
            {
                "previous_run_id": previous["provenance"]["run_id"],
                "previous_report_sha256": file_checksum(report_path),
                "reason": reason,
            },
        ]
    return [
        {
            "previous_run_id": None,
            "previous_scores_sha256": file_checksum(scores_path),
            "reason": reason,
        }
    ]


def run_report_stage(
    *,
    spec: ExplorationSpec,
    manifest_dir: Path,
    out_dir: Path,
    report_dir: Path,
    rerun_reason: str | None = None,
) -> dict[str, Any]:
    """Compare the classes, fit the baseline once and write the reports."""

    started = time.perf_counter()
    scores_path = out_dir / SCORES_NAME
    unfinished_path = out_dir / UNFINISHED_NAME
    history = _rerun_history(
        report_dir / REPORT_JSON_NAME, scores_path, unfinished_path, rerun_reason
    )
    if rerun_reason:
        reason_private = find_private_content(rerun_reason)
        if reason_private:
            raise ExplorationRefused(
                "private_content_in_rerun_reason",
                found=reason_private,
                hint="nothing was scored and no report was written",
            )
    catalog, rows, manifest_hash = _load_verified_manifest(manifest_dir, spec)
    measured, records = _load_measurements(out_dir, spec, manifest_hash)

    comparison = {
        split: compare_classes([r for r in records if r["official_split"] == split])
        for split in MEASURED_SPLITS
    }
    # From here until the reports are written, this file holds the trail. It is
    # written before scoring, so a run that stops while scoring is still listed.
    _atomic_write(unfinished_path, _dump({"rerun_history": history, "scores_sha256": None}))
    baseline, clip_scores = run_shortcut_baseline(records, spec)
    scores_text = "clip_id,development_role,label,score\n" + "".join(
        f"{s['clip_id']},{s['development_role']},{s['label']},{s['score']!r}\n"
        for s in clip_scores
    )
    _atomic_write(scores_path, scores_text)
    scores_sha256 = hashlib.sha256(scores_text.encode("utf-8")).hexdigest()
    _atomic_write(
        unfinished_path, _dump({"rerun_history": history, "scores_sha256": scores_sha256})
    )

    now = datetime.now(UTC)
    commit = git_commit()
    report = {
        "schema_version": EXPLORATION_VERSION,
        "descriptive_only": True,
        "provenance": {
            "run_id": f"{now:%Y%m%dT%H%M%SZ}-{commit[:8]}",
            "created_utc": now.isoformat(timespec="seconds"),
            "measured_utc": measured["measured_utc"],
            "git_commit": commit,
            "tracked_files_clean": _tree_is_clean(),
            "package_version": package_version(),
            "manifest_hash": manifest_hash,
            "source_sha256": spec.source_sha256,
            "clip_table_sha256": measured["table_sha256"],
            "flagged_clips_sha256": measured["flagged_clips_sha256"],
            "scores_sha256": scores_sha256,
            "seed": spec.seed,
            "dependency_versions": {
                **runtime_versions(),
                "scikit-learn": importlib.metadata.version("scikit-learn"),
            },
            "python": platform.python_version(),
            "system": platform.system(),
            "architecture": platform.machine(),
            "cpu_count": os.cpu_count(),
            "workers": measured["workers"],
            "measure_seconds": measured["measure_seconds"],
            "report_seconds": None,
        },
        "rerun_history": history,
        "spec": spec.declared,
        "trim": asdict(spec.trim),
        "duration_bins": [asdict(entry) for entry in spec.duration_bins],
        "catalog": run_catalog_queries(catalog),
        "durations": duration_counts(rows, spec.duration_bins),
        "clips_measured": measured["clips_measured"],
        "class_comparison": comparison,
        "shortcut_baseline": baseline,
        "dataset_files": measured["dataset_files"],
    }
    figures = write_figures(records, comparison, out_dir / "figures")
    report["provenance"]["report_seconds"] = round(time.perf_counter() - started, 1)

    texts = {
        REPORT_JSON_NAME: _dump(report),
        REPORT_MARKDOWN_NAME: render_summary(report),
        EXCLUSIONS_NAME: render_exclusions(report),
    }
    private = {name: found for name, text in texts.items() if (found := find_private_content(text))}
    if private:
        raise ExplorationRefused(
            "private_content_in_report", found=private, hint="no report was written"
        )
    for name, text in texts.items():
        _atomic_write(report_dir / name, text)
    unfinished_path.unlink(missing_ok=True)
    return {
        "run_id": report["provenance"]["run_id"],
        "reports": [str(report_dir / name) for name in texts],
        "figures": [str(path) for path in figures],
        "select_eer": baseline["select"]["eer"],
        "select_eer_interval": baseline["select"]["eer_interval"],
        "reading": baseline["reading"],
    }
