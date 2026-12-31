"""``probe-dev``: E0 of the silence-robust programme, on development ``select`` only (#84).

E0 measures how much the frozen Phase 1 CNNs rely on edge silence, without
training anything. It edits ``select`` clips (swaps edges between clips, trims,
swaps room tone), scores them through the normal CNN scoring path and writes:

- per-clip scores to a store in a folder git ignores (never committed);
- an aggregate report with no clip or speaker IDs, built from that store alone,
  so it can be rebuilt without scoring again (``--stage report``).

``--check`` verifies everything a run depends on and writes nothing.

Every scoring attempt writes its own record in the store folder before anything
is scored; the history of runs is read from those records and from a report
already at the report path, never guessed from the files a run leaves behind.

It reproduces each model's recorded ``dev_select_metrics`` first (the gate) and
edits nothing unless every model passes.

Every check that needs no audio runs before any clip is decoded, and torch is
imported only when the scorers are loaded: importing this module, building the
command's parser or refusing a run never imports ``torch`` or ``torchaudio``.

Refusals raise :class:`ProbeRefused`; the command prints them as JSON.
"""

from __future__ import annotations

import hashlib
import json
import os
import socket
import sqlite3
import subprocess
import uuid
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from voice_detector.edge_policy import (
    ANALYSIS_KEYS,
    PROBES_V3_VERSION,
    PROBES_VERSION,
    EdgeSettings,
    ProbeSettingsVersionError,
    TreatmentSettings,
    load_edge_settings,
    load_treatment_settings,
)
from voice_detector.silence_store import (
    ATTEMPT_VERSION,
    ATTEMPTS_DIR_NAME,
    COLUMN_MEANS_NAME,
    CONDITIONS,
    EDITED,
    FACTS_NAME,
    NATURAL_SELECT_NAME,
    PARITY_NAME,
    RUN_NAME,
    SKIP_REASONS,
    STORE_DIR_NAME,
    STORE_META_NAME,
    STORE_VERSION,
    TREATED_CONDITIONS,
    ProbeRefused,
    StoredRun,
    atomic_write,
    canonical_json,
    load_store,
    read_attempts,
    read_run,
    set_store_aside,
    subset_digest,
    write_attempt,
    write_column_means,
    write_condition,
    write_facts,
    write_meta,
    write_natural_select,
    write_run,
)

PINS_VERSION = "silence-bundle-pins-v1"
REPORT_VERSION = "silence-probe-report-v2"

TRIM_CONDITIONS = ("trim-30", "trim-20", "trim-40")
# The trim the published silence_trim diagnostic used; it must equal the frozen rule.
FROZEN_TRIM = "trim-30"
# A stage fixes the arm: E1 is the control arm, E2 the treated one (design 5.3).
PIN_ARM_OF_STAGE = {"e1": "control", "e2": "treated"}
PIN_STAGES = ("phase1", *PIN_ARM_OF_STAGE)
PIN_FAMILIES = ("clean", "augmented")
PIN_CHECKPOINTS = ("natural_best", "shuffle_best")
# The donor draw needs two donors in every group, and a short core never donates.
MIN_SMOKE_CLIPS = 3


# ---------------------------------------------------------------------------
# Settings: configs/silence/probes.yaml, silence-probes-v2
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Readings:
    """Design 5.1's limits for large and small reliance, as fractions of EER."""

    large_pooled: float
    large_pooled_lower: float
    large_attack: float
    large_attack_lower: float
    small_pooled_upper: float
    small_attack: float


@dataclass(frozen=True)
class ProbeSettings:
    """Everything ``probes.yaml`` declares: the edge edits and the E0 analysis."""

    edge: EdgeSettings
    conditions: tuple[str, ...]
    spoof_per_attack: int
    trims: Mapping[str, float]
    slw_min_windows: int
    slw_min_edge_share: float
    target_fpr: float
    n_resamples: int
    bootstrap_seed: int
    confidence_level: float
    readings: Readings
    sha256: str
    version: str = PROBES_VERSION
    # silence-probes-v3 only: the treatment that ``treated`` is built from.
    treatment: TreatmentSettings | None = None
    treatment_path: Path | None = None
    treatment_sha256: str | None = None


def _invalid(detail: str) -> ProbeRefused:
    return ProbeRefused("probe_settings_invalid", detail=detail)


def _exact(value: Any, name: str, keys: Sequence[str]) -> Mapping[str, Any]:
    if not isinstance(value, dict) or set(value) != set(keys):
        raise _invalid(f"{name} needs exactly these keys: {', '.join(keys)}")
    return value


def _fraction(section: Mapping[str, Any], key: str, name: str, *, closed: bool = False) -> float:
    value = section[key]
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise _invalid(f"{name}.{key} must be a number")
    value = float(value)
    if not (0.0 < value < 1.0 or (closed and value == 1.0)):
        raise _invalid(f"{name}.{key} must be in (0, 1{']' if closed else ')'}")
    return value


def _positive_int(section: Mapping[str, Any], key: str, name: str) -> int:
    value = section[key]
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise _invalid(f"{name}.{key} must be a positive integer")
    return value


def load_probe_settings(path: Path, *, sample_rate_hz: int) -> ProbeSettings:
    """Read and validate every key of ``probes.yaml``; refuse anything undeclared.

    The edge-edit keys are validated by :func:`edge_policy.load_edge_settings`,
    which also refuses unknown top-level keys, a repeated key and an old version.
    The E0 sections are validated here, nested keys included.
    """

    from voice_detector.evaluation import load_evaluation_spec

    path = Path(path)
    try:
        edge = load_edge_settings(path, sample_rate_hz=sample_rate_hz)
    except ProbeSettingsVersionError as exc:
        raise ProbeRefused(
            "probe_settings_invalid", detail=str(exc), found_version=exc.found, hint=exc.hint
        ) from exc
    except (ValueError, OSError) as exc:
        raise _invalid(str(exc)) from exc
    raw = load_evaluation_spec(path)
    if not set(ANALYSIS_KEYS) <= set(raw):  # load_edge_settings requires them
        raise _invalid(f"probe settings need {', '.join(ANALYSIS_KEYS)}")

    conditions = raw["conditions"]
    if not isinstance(conditions, list) or not all(isinstance(c, str) for c in conditions):
        raise _invalid("conditions must be a list of names")
    if len(set(conditions)) != len(conditions):
        raise _invalid("a condition is declared twice")
    version = raw["version"]
    declared = CONDITIONS + (TREATED_CONDITIONS if version == PROBES_V3_VERSION else ())
    if unknown := [c for c in conditions if c not in declared]:
        raise ProbeRefused("unknown_condition", unknown=unknown, known=list(declared))
    if missing := [c for c in declared if c not in conditions]:
        raise _invalid(f"conditions must declare every condition of {version}; missing {missing}")
    if conditions[0] != "natural":
        raise _invalid("natural must be the first condition: the gate scores it")

    subset = _exact(raw["subset"], "subset", ("role", "bonafide", "spoof_per_attack"))
    if subset["role"] != "select" or subset["bonafide"] != "all":
        raise _invalid("subset must be role select with all bona fide clips")
    spoof_per_attack = _positive_int(subset, "spoof_per_attack", "subset")

    if raw["donors"] != "scored_clips":
        raise _invalid("donors must be scored_clips, the implemented rule")

    trims = _exact(raw["trims"], "trims", TRIM_CONDITIONS)
    trim_db: dict[str, float] = {}
    for name in TRIM_CONDITIONS:
        value = trims[name]
        if isinstance(value, bool) or not isinstance(value, int | float) or value <= 0:
            raise _invalid(f"trims.{name} must be a positive number")
        trim_db[name] = float(value)

    split = _exact(raw["column_split"], "column_split", ("edges", "edge_column"))
    if split["edges"] != "frozen_silence_trim" or split["edge_column"] != "any_overlap":
        raise _invalid("column_split must be edges frozen_silence_trim, edge_column any_overlap")

    slw = _exact(raw["silent_last_window"], "silent_last_window", ("min_windows", "min_edge_share"))
    min_windows = _positive_int(slw, "min_windows", "silent_last_window")
    min_share = _fraction(slw, "min_edge_share", "silent_last_window", closed=True)

    point = _exact(raw["operating_point"], "operating_point", ("target_fpr", "condition"))
    target_fpr = _fraction(point, "target_fpr", "operating_point")
    if point["condition"] != "natural":
        raise _invalid("operating_point.condition must be natural")

    boot = _exact(
        raw["bootstrap"], "bootstrap", ("unit", "n_resamples", "seed", "confidence_level")
    )
    if boot["unit"] != "speaker":
        raise _invalid("bootstrap.unit must be speaker")
    n_resamples = _positive_int(boot, "n_resamples", "bootstrap")
    seed = boot["seed"]
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise _invalid("bootstrap.seed must be an integer")
    level = _fraction(boot, "confidence_level", "bootstrap")

    readings = _exact(raw["readings"], "readings", ("large", "small"))
    large = _exact(
        readings["large"], "readings.large", ("pooled", "pooled_lower", "attack", "attack_lower")
    )
    small = _exact(readings["small"], "readings.small", ("pooled_upper", "attack"))
    limits = Readings(
        large_pooled=_fraction(large, "pooled", "readings.large"),
        large_pooled_lower=_fraction(large, "pooled_lower", "readings.large"),
        large_attack=_fraction(large, "attack", "readings.large"),
        large_attack_lower=_fraction(large, "attack_lower", "readings.large"),
        small_pooled_upper=_fraction(small, "pooled_upper", "readings.small"),
        small_attack=_fraction(small, "attack", "readings.small"),
    )

    treatment, treatment_path, treatment_sha256 = None, None, None
    if version == PROBES_V3_VERSION:
        treatment_path, treatment = _load_treatment(path, raw["edge_policy"], edge)
        treatment_sha256 = hashlib.sha256(treatment_path.read_bytes()).hexdigest()

    return ProbeSettings(
        version=version,
        treatment=treatment,
        treatment_path=treatment_path,
        treatment_sha256=treatment_sha256,
        edge=edge,
        conditions=tuple(conditions),
        spoof_per_attack=spoof_per_attack,
        trims=trim_db,
        slw_min_windows=min_windows,
        slw_min_edge_share=min_share,
        target_fpr=target_fpr,
        n_resamples=n_resamples,
        bootstrap_seed=seed,
        confidence_level=level,
        readings=limits,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )


def _load_treatment(
    probes_path: Path, name: Any, edge: EdgeSettings
) -> tuple[Path, TreatmentSettings]:
    """The treatment file named beside the probe settings, with the same cut and pool."""

    if not isinstance(name, str) or Path(name).name != name:
        raise _invalid("edge_policy must be the name of a file beside the probe settings")
    path = probes_path.parent / name
    try:
        treatment = load_treatment_settings(path, sample_rate_hz=edge.sample_rate_hz)
    except (ValueError, OSError) as exc:
        raise _invalid(f"edge_policy: {exc}") from exc
    shared = (
        "top_db",
        "frame_length",
        "hop_length",
        "min_core_seconds",
        "min_segment_seconds",
        "crossfade_seconds",
    )
    if differ := [key for key in shared if getattr(treatment, key) != getattr(edge, key)]:
        raise _invalid(
            f"edge_policy and the probe settings differ in {differ}: one room-tone pool "
            "serves both"
        )
    return path, treatment


def check_trim_rule(settings: ProbeSettings, robustness_spec_path: Path) -> dict[str, float]:
    """``trim-30`` must be the frozen ``silence_trim`` rule; return that rule.

    The other trims use the same rule (frame sizes, minimum length, fallback) at
    another ``top_db``.
    """

    from voice_detector.eval_scoring import ScoringPreflightError, load_robustness_spec

    try:
        spec = load_robustness_spec(Path(robustness_spec_path), required=("silence_trim",))
    except ScoringPreflightError as exc:
        raise ProbeRefused("trim_rule_drifted", detail=str(exc)) from exc
    frozen = spec.conditions["silence_trim"]
    if settings.trims[FROZEN_TRIM] != frozen["top_db"]:
        raise ProbeRefused(
            "trim_rule_drifted",
            declared=settings.trims[FROZEN_TRIM],
            frozen=frozen["top_db"],
            hint=f"{FROZEN_TRIM} must equal silence_trim.top_db of the robustness spec",
        )
    return {
        "top_db": float(frozen["top_db"]),
        "min_duration_seconds": frozen["min_duration_seconds"],
    }


@dataclass(frozen=True)
class Trimmed:
    waveform: Any  # np.ndarray
    kept_original: bool


def trim_waveform(
    waveform: Any, top_db: float, rule: Mapping[str, float], *, sample_rate_hz: int
) -> Trimmed:
    """The frozen ``silence_trim`` function at ``top_db``, with the frozen minimum length."""

    from voice_detector.augmentation import silence_trim

    result = silence_trim(
        waveform,
        sample_rate=sample_rate_hz,
        top_db=float(top_db),
        min_duration_seconds=float(rule["min_duration_seconds"]),
    )
    return Trimmed(result.waveform, bool(result.kept_original))


# ---------------------------------------------------------------------------
# Column split (design 5.1): which time columns of a window see the edges
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ColumnGeometry:
    """How a scoring window maps to mel frames and to the CNN's time columns.

    The mel transform is centred (torchaudio's default), so a window of ``W``
    samples gives ``W // hop + 1`` frames. Two ``MaxPool2d(2)`` layers leave
    ``frames // 4`` columns, and column ``t`` sees frames ``4t - 7`` to ``4t + 10``.
    """

    window_samples: int
    n_fft: int
    hop_length: int

    @classmethod
    def from_mel(cls, mel: Mapping[str, Any]) -> ColumnGeometry:
        window = int(round(float(mel["window_seconds"]) * int(mel["sample_rate_hz"])))
        return cls(window, int(mel["n_fft"]), int(mel["hop_length"]))

    @property
    def n_frames(self) -> int:
        return self.window_samples // self.hop_length + 1

    @property
    def n_columns(self) -> int:
        return (self.n_frames // 2) // 2

    def frames(self, column: int) -> tuple[int, int]:
        """Inclusive frame range of ``column``."""

        return max(0, 4 * column - 7), min(self.n_frames - 1, 4 * column + 10)

    def samples(self, column: int) -> tuple[int, int]:
        """Half-open window-sample range ``column`` reads, within the window."""

        lo, hi = self.frames(column)
        half = self.n_fft // 2
        return (
            max(0, self.hop_length * lo - half),
            min(self.window_samples, self.hop_length * hi + half),
        )


def _clip_ranges(start: int, stop: int, window: int, p0: int, p1: int) -> list[tuple[int, int]]:
    """Clip-sample ranges that window positions ``[p0, p1)`` read.

    A full window reads ``start + p`` (``repeat_pad`` drops a folded tail); a
    short one is tiled, so it reads ``start + p mod L``.
    """

    length = stop - start
    if length >= window:
        return [(start + p0, start + p1)]
    n = p1 - p0
    if n >= length:
        return [(start, stop)]
    r0 = p0 % length
    end = r0 + n
    ranges = [(start + r0, start + min(end, length))]
    if end > length:
        ranges.append((start, start + end - length))
    return ranges


def edge_column_mask(
    spans: Sequence[tuple[int, int]], core: tuple[int, int], geometry: ColumnGeometry
) -> Any:
    """``(n_windows, n_columns)`` booleans: True where a column reads any edge sample.

    ``core`` is the half-open range the frozen ``silence_trim`` rule keeps; a
    clip the rule keeps whole has ``core == (0, n_samples)`` and no edges.
    """

    import numpy as np

    a, b = core
    mask = np.zeros((len(spans), geometry.n_columns), dtype=bool)
    for w, (start, stop) in enumerate(spans):
        for t in range(geometry.n_columns):
            p0, p1 = geometry.samples(t)
            mask[w, t] = any(
                lo < a or hi > b
                for lo, hi in _clip_ranges(start, stop, geometry.window_samples, p0, p1)
            )
    return mask


def frozen_core(
    waveform: Any, rule: Mapping[str, float], *, sample_rate_hz: int
) -> tuple[tuple[int, int], bool]:
    """The core the frozen ``silence_trim`` keeps, and whether it kept the clip whole."""

    from voice_detector.exploration import TrimSettings, _frozen_trim_edges

    start, stop, kept = _frozen_trim_edges(
        waveform,
        sample_rate_hz=sample_rate_hz,
        trim=TrimSettings(
            top_db=float(rule["top_db"]), min_duration_seconds=float(rule["min_duration_seconds"])
        ),
    )
    return ((0, int(waveform.size)) if kept else (start, stop)), kept


def _overlap(lo: int, hi: int, a: int, b: int) -> int:
    return max(0, min(hi, b) - max(lo, a))


def window_edge_shares(
    spans: Sequence[tuple[int, int]], core: tuple[int, int], window_samples: int
) -> list[float]:
    """The share of each window's ``window_samples`` positions that read an edge sample."""

    a, b = core
    shares = []
    for start, stop in spans:
        length = stop - start
        if length >= window_samples:
            outside = window_samples - _overlap(start, start + window_samples, a, b)
        else:
            tiles, rest = divmod(window_samples, length)
            outside = tiles * (length - _overlap(start, stop, a, b))
            outside += rest - _overlap(start, start + rest, a, b)
        shares.append(outside / window_samples)
    return shares


def is_silent_last_window(shares: Sequence[float], settings: ProbeSettings) -> bool:
    """Design Appendix B: two or more windows, the last mostly edge."""

    return len(shares) >= settings.slw_min_windows and shares[-1] >= settings.slw_min_edge_share


@dataclass(frozen=True)
class LeftOut:
    """A clip's score with its edge columns left out of the average."""

    score: float | None  # None: no window kept a speech column
    n_windows_dropped: int


def edges_left_out(window_scores: Any, column_scores: Any, mask: Any) -> LeftOut:
    """Mean over windows of each window's speech-column mean.

    A window with no edge column keeps its own score, so a clip without edges
    scores exactly as it does naturally. A window with only edge columns is
    dropped from the clip mean.
    """

    import numpy as np

    kept: list[float] = []
    dropped = 0
    for w in range(len(window_scores)):
        speech = ~mask[w]
        if speech.all():
            kept.append(float(window_scores[w]))
        elif speech.any():
            kept.append(float(np.mean(column_scores[w][speech])))
        else:
            dropped += 1
    return LeftOut(float(np.mean(kept)) if kept else None, dropped)


# ---------------------------------------------------------------------------
# Pins: configs/silence/bundle_pins.yaml
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BundlePin:
    """The hash a bundle directory must have, and what it is.

    ``arm`` and ``checkpoint`` are None for a Phase 1 bundle and set for an E1 or
    E2 one, whose run record must say the same.
    """

    name: str
    bundle_hash: str
    stage: str
    family: str
    seed: int
    arm: str | None = None
    checkpoint: str | None = None


_PIN_KEYS = ("bundle_hash", "stage", "family", "seed")
_STUDY_PIN_KEYS = (*_PIN_KEYS, "arm", "checkpoint")


def load_bundle_pins(path: Path) -> dict[str, BundlePin]:
    """Read the pins file; refuse an unknown version, key or value."""

    from voice_detector.evaluation import load_evaluation_spec

    try:
        raw = load_evaluation_spec(Path(path))
    except (ValueError, OSError) as exc:
        raise ProbeRefused("bundle_pins_invalid", detail=str(exc)) from exc
    if not isinstance(raw, dict) or set(raw) != {"version", "pins"}:
        raise ProbeRefused("bundle_pins_invalid", detail="needs exactly version and pins")
    if raw["version"] != PINS_VERSION:
        raise ProbeRefused("bundle_pins_invalid", detail=f"version must be {PINS_VERSION}")
    if not isinstance(raw["pins"], dict) or not raw["pins"]:
        raise ProbeRefused("bundle_pins_invalid", detail="pins must be a non-empty mapping")
    pins: dict[str, BundlePin] = {}
    for name, entry in raw["pins"].items():
        if not isinstance(entry, dict):
            raise ProbeRefused("bundle_pins_invalid", pin=str(name), detail="not a mapping")
        keys = _STUDY_PIN_KEYS if entry.get("stage") in PIN_ARM_OF_STAGE else _PIN_KEYS
        if set(entry) != set(keys):
            raise ProbeRefused(
                "bundle_pins_invalid", pin=str(name), detail=f"needs exactly {list(keys)}"
            )
        digest = entry["bundle_hash"]
        if not (
            isinstance(digest, str)
            and len(digest) == 64
            and not set(digest) - set("0123456789abcdef")
        ):
            raise ProbeRefused("bundle_pins_invalid", pin=str(name), detail="bad bundle_hash")
        if entry["stage"] not in PIN_STAGES or entry["family"] not in PIN_FAMILIES:
            raise ProbeRefused(
                "bundle_pins_invalid", pin=str(name), detail="unknown stage or family"
            )
        if isinstance(entry["seed"], bool) or not isinstance(entry["seed"], int):
            raise ProbeRefused(
                "bundle_pins_invalid", pin=str(name), detail="seed must be an integer"
            )
        if entry["stage"] in PIN_ARM_OF_STAGE:
            if entry["arm"] != PIN_ARM_OF_STAGE[entry["stage"]]:
                raise ProbeRefused(
                    "bundle_pins_invalid", pin=str(name), detail="the arm does not match the stage"
                )
            if entry["checkpoint"] not in PIN_CHECKPOINTS:
                raise ProbeRefused(
                    "bundle_pins_invalid", pin=str(name), detail="unknown checkpoint"
                )
        pins[str(name)] = BundlePin(
            str(name),
            digest,
            entry["stage"],
            entry["family"],
            entry["seed"],
            entry.get("arm"),
            entry.get("checkpoint"),
        )
    if len({pin.bundle_hash for pin in pins.values()}) != len(pins):
        raise ProbeRefused("bundle_pins_invalid", detail="two pins share a hash")
    return pins


# ---------------------------------------------------------------------------
# Output paths
# ---------------------------------------------------------------------------


def _git(directory: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(directory), *args], capture_output=True, text=True, check=False
    )


def _existing_parent(path: Path) -> Path:
    for candidate in (path, *path.parents):
        if candidate.is_dir():
            return candidate
    return Path("/")


def _repository_root(path: Path) -> Path | None:
    result = _git(_existing_parent(path), "rev-parse", "--show-toplevel")
    return Path(result.stdout.strip()).resolve() if result.returncode == 0 else None


def writes_into_repository(path: Path, *, directory: bool) -> bool:
    """Whether writing ``path`` would put content git does not ignore in a repository.

    True when ``path`` is inside a work tree and is tracked, holds tracked files,
    or is not ignored. A folder is judged by a file inside it.
    """

    path = Path(path).resolve()
    root = _repository_root(path)
    if root is None:
        return False
    relative = path.relative_to(root).as_posix()
    if relative == ".":
        return True
    if _git(root, "ls-files", "--", relative).stdout.strip():
        return True
    probe = f"{relative}/probe-dev-store-check" if directory else relative
    return _git(root, "check-ignore", "-q", "--", probe).returncode != 0


def check_output_paths(out_dir: Path, report_path: Path) -> tuple[Path, Path]:
    """Both outputs must be ignored by git, or outside any repository, and apart."""

    out_dir, report_path = Path(out_dir).resolve(), Path(report_path).resolve()
    if (
        out_dir == report_path
        or report_path.is_relative_to(out_dir)
        or out_dir.is_relative_to(report_path)
    ):
        raise ProbeRefused(
            "output_paths_overlap",
            out_dir=str(out_dir),
            report=str(report_path),
            hint="the report and the per-clip store must not contain each other",
        )
    if out_dir.exists() and not out_dir.is_dir():
        raise ProbeRefused("out_dir_not_ignored", out_dir=str(out_dir), detail="not a folder")
    if writes_into_repository(out_dir, directory=True):
        raise ProbeRefused(
            "out_dir_not_ignored",
            out_dir=str(out_dir),
            hint="the per-clip store must be git-ignored or outside the repository",
        )
    if report_path.is_dir() or writes_into_repository(report_path, directory=False):
        raise ProbeRefused(
            "report_path_not_ignored",
            report=str(report_path),
            hint="the report is generated output: write it to an ignored path such as artifacts/",
        )
    return out_dir, report_path


def _is_tracked(path: Path, root: Path | None) -> bool:
    """True only for a file that git tracks in the checkout that is running."""

    if root is None:
        return False
    path, root = Path(path).resolve(), root.resolve()
    if not path.is_relative_to(root):
        return False
    relative = path.relative_to(root).as_posix()
    return _git(root, "ls-files", "--error-unmatch", "--", relative).returncode == 0


def check_history_private(
    reason: str | None,
    history: Sequence[Mapping[str, Any]],
    *,
    hostname: str | None = None,
) -> None:
    """Refuse a reason the report's private-content scan would refuse later.

    ``hostname`` is the host that scored, checked besides this one.
    """

    found = _private(reason or "", hostname)
    if found:
        raise ProbeRefused(
            "private_content_in_rerun_reason",
            found=found,
            hint="nothing was scored; leave paths, host names and IDs out of the reason",
        )
    found = _private(canonical_json(list(history)), hostname)
    if found:
        raise ProbeRefused(
            "private_content_in_rerun_reason",
            found=found,
            hint="an earlier record holds it: edit that text in the record named by its "
            "run ID, and keep the file",
        )


def _private(text: str, hostname: str | None) -> list[str]:
    from voice_detector.exploration import find_private_content

    found = set(find_private_content(text))
    if hostname:
        found |= set(find_private_content(text, hostname=hostname))
    return sorted(found)


@dataclass(frozen=True)
class EarlierReport:
    """What a report already at the report path says about runs and rebuilds."""

    sha256: str
    run_id: str
    commit: str | None
    trail: list[dict[str, Any]]  # every run it records, its own included
    report_history: list[dict[str, Any]]


def read_report(report_path: Path) -> EarlierReport | None:
    """The report at ``report_path``; None without one, refused if it cannot be read."""

    report_path = Path(report_path)
    if not report_path.exists():
        return None
    try:
        data = report_path.read_bytes()
        report = json.loads(data.decode("utf-8"))
        provenance = report["provenance"]
        run_id = provenance["run_id"]
        trail = list(report["rerun_history"])
        history = list(report.get("report_history", []))
        if not isinstance(run_id, str) or not all(isinstance(e, dict) for e in trail + history):
            raise ValueError("not a probe-dev report")
        own = {
            "run_id": run_id,
            "started_at": provenance.get("started_at"),
            "reason": provenance.get("rerun_reason"),
            "git_commit": provenance.get("git_commit"),
            "store_sha256": provenance.get("store_sha256"),
            "outcome": "scored",
        }
        commit = provenance.get("report_git_commit")
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise ProbeRefused(
            "unreadable_report",
            report=str(report_path),
            hint="keep a copy, move the file away and repeat the same command",
        ) from error
    digest = hashlib.sha256(data).hexdigest()
    return EarlierReport(digest, run_id, commit, [*trail, own], history)


def merge_history(*trails: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """One entry per run ID, oldest first, filled from every trail that names it.

    The first value of a field wins, except that a readable record replaces an
    unreadable one. Entries without a run ID are kept once each.
    """

    merged: dict[str, dict[str, Any]] = {}
    unnamed: list[dict[str, Any]] = []
    for trail in trails:
        for entry in trail:
            run_id = entry.get("run_id")
            if run_id is None:
                if dict(entry) not in unnamed:
                    unnamed.append(dict(entry))
            elif run_id not in merged or merged[run_id].get("unreadable"):
                merged[run_id] = dict(entry)
            elif not entry.get("unreadable"):
                for key, value in entry.items():
                    if merged[run_id].get(key) is None:
                        merged[run_id][key] = value
    entries = [*unnamed, *merged.values()]
    return sorted(
        entries, key=lambda e: (str(e.get("started_at") or ""), str(e.get("run_id") or ""))
    )


def _record_trails(records: Sequence[Mapping[str, Any]]) -> list[list[Mapping[str, Any]]]:
    """The records' own entries first, then the history each one saw at its start."""

    own = [{k: v for k, v in r.items() if k not in ("earlier", "schema_version")} for r in records]
    return [own, *(r.get("earlier", []) for r in records)]


def _stored_entries(out_dir: Path) -> tuple[list[list[Mapping[str, Any]]], str | None]:
    """The finished store's run and its history, or the hash of one that cannot be read."""

    if not (out_dir / STORE_META_NAME).is_file():
        return [], None
    try:
        run, store_sha256 = read_run(out_dir)
        own = {
            "run_id": run["run_id"],
            "started_at": run.get("started_at"),
            "reason": run.get("rerun_reason"),
            "git_commit": run.get("git_commit"),
            "store_sha256": store_sha256,
            "outcome": "scored",
        }
        return [[own], [dict(e) for e in run["rerun_history"]]], None
    except (ProbeRefused, OSError, ValueError, KeyError, TypeError):
        return [], _sha256(out_dir / STORE_META_NAME)


def rerun_history(out_dir: Path, report_path: Path, reason: str | None) -> list[dict[str, Any]]:
    """Every earlier attempt, one entry each; refused without a reason if there is one.

    Read from the attempt records of ``out_dir``, the finished store there and
    the report at ``report_path``. Files that show an attempt but name none are
    listed as one untraced entry.
    """

    out_dir = Path(out_dir)
    records = read_attempts(out_dir)
    report = read_report(report_path)
    left = [n for n in (STORE_META_NAME, PARITY_NAME, STORE_DIR_NAME) if (out_dir / n).exists()]
    left += sorted(p.name for p in out_dir.glob("previous-*"))
    if not (records or report or left):
        return []
    if not reason:
        detail: dict[str, Any] = {
            "hint": "an earlier run scored, or started to score, the select role; "
            "pass --rerun-reason to run it again"
        }
        if report is not None:
            detail["report"] = str(report_path)
        if records:
            detail["attempts"] = len(records)
        if left:
            detail["left_in_out_dir"] = left
        raise ProbeRefused("already_scored", **detail)
    stored, lost_sha256 = _stored_entries(out_dir)
    history = merge_history(
        *_record_trails(records), *stored, report.trail if report is not None else []
    )
    if lost_sha256 and not any(e.get("store_sha256") == lost_sha256 for e in history):
        history.insert(0, {"run_id": None, "untraced": True, "store_sha256": lost_sha256})
    return history or [{"run_id": None, "untraced": True}]


def report_rerun_history(
    out_dir: Path, run: Mapping[str, Any], displaced: Sequence[Mapping[str, Any]]
) -> tuple[list[dict[str, Any]], bool]:
    """``(every other attempt, whether this run's own record was found)`` for a report.

    Later attempts are listed too, so that building an older run's report cannot
    hide them. For a store moved aside, the records are in the folder above:
    they are read if they hold this run. ``displaced`` is what a report about to
    be replaced records.
    """

    records = read_attempts(out_dir)
    parent = Path(out_dir).parent
    if (parent / ATTEMPTS_DIR_NAME / f"{run['run_id']}.json").is_file():
        records += read_attempts(parent)
    found = any(r["run_id"] == run["run_id"] for r in records)
    merged = merge_history(*_record_trails(records), run["rerun_history"], displaced)
    return [e for e in merged if e.get("run_id") != run["run_id"]], found


# ---------------------------------------------------------------------------
# Bundles
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CheckedBundle:
    """A bundle that passed every check that needs no deserialisation."""

    path: Path
    pin: BundlePin
    descriptor: Any  # eval_scoring.BundleDescriptor


_CONFUSION_CELLS = ("tn", "fp", "fn", "tp")


def _metric(metrics: Mapping[str, Any], path: str, bundle: str) -> Any:
    """The value at a dotted ``path`` of a recorded metrics block; missing is refused."""

    value: Any = metrics
    seen: list[str] = []
    for key in path.split("."):
        if not isinstance(value, Mapping):
            raise ProbeRefused(
                "recorded_metrics_invalid",
                bundle=bundle,
                field=".".join(seen),
                problem="not a mapping",
            )
        seen.append(key)
        if key not in value:
            raise ProbeRefused(
                "recorded_metrics_invalid",
                bundle=bundle,
                field=".".join(seen),
                problem="missing",
            )
        value = value[key]
    return value


def check_metric_fields(metrics: Mapping[str, Any], bundle: str) -> None:
    """Every value the gate reads is present, of its type and in range.

    Counts are non-negative integers; ``eer`` and ``roc_auc`` are finite numbers
    from 0 to 1; ``threshold`` is a finite number. A boolean is none of these. The
    refusal never repeats the value.
    """

    def refuse(path: str, problem: str) -> None:
        raise ProbeRefused("recorded_metrics_invalid", bundle=bundle, field=path, problem=problem)

    cells = tuple(f"confusion.{cell}" for cell in _CONFUSION_CELLS)
    for path in ("n_clips", "n_bonafide", "n_spoof", *cells):
        value = _metric(metrics, path, bundle)
        if type(value) is not int or value < 0:
            refuse(path, "not a non-negative integer")
    for path in ("eer", "roc_auc"):
        value = _metric(metrics, path, bundle)
        if type(value) not in (int, float):
            refuse(path, "not a number")
        # NaN and the infinities fail this too; no float() of a huge integer.
        if not 0 <= value <= 1:
            refuse(path, "not a finite number from 0 to 1")
    value = _metric(metrics, "threshold", bundle)
    if type(value) not in (int, float):
        refuse("threshold", "not a number")
    if not -float("inf") < value < float("inf"):
        refuse("threshold", "not a finite number")


def check_metric_totals(metrics: Mapping[str, Any], bundle: str) -> None:
    """The counts add up the way ``evaluate_clip_scores`` builds them."""

    confusion = metrics["confusion"]
    for path, total, expected in (
        ("n_clips", metrics["n_clips"], metrics["n_bonafide"] + metrics["n_spoof"]),
        ("confusion.tn+confusion.fp", confusion["tn"] + confusion["fp"], metrics["n_bonafide"]),
        ("confusion.fn+confusion.tp", confusion["fn"] + confusion["tp"], metrics["n_spoof"]),
    ):
        if total != expected:
            raise ProbeRefused(
                "recorded_metrics_invalid",
                bundle=bundle,
                field=path,
                problem="does not match the class counts",
            )


def check_study_record(record: Mapping[str, Any], pin: BundlePin) -> None:
    """An E1 or E2 bundle's run record says what its pin says.

    The hash alone cannot tell a natural-best bundle pinned under the
    shuffle-best name from the right one.
    """

    for key, pinned in (
        ("arm", pin.arm),
        ("family", pin.family),
        ("checkpoint_role", pin.checkpoint),
        ("seed", pin.seed),
        ("run_label", pin.name),
    ):
        if record.get(key) != pinned:
            raise ProbeRefused(
                "bundle_invalid", bundle=pin.name, detail=f"{key} differs from its pin"
            )


def check_bundles(
    bundle_dirs: Sequence[Path],
    pins: Mapping[str, BundlePin],
    *,
    reservation: Mapping[str, Any],
    reservation_sha256: str,
    study_config: Mapping[str, Any],
    treated: bool = False,
) -> list[CheckedBundle]:
    """Check each bundle from its hash and JSON run record only, before any torch load.

    ``treated`` is the v3 probe set: it is for the models trained after E0, so
    Phase 1 bundles are refused and none is required.
    """

    from voice_detector.eval_scoring import (
        BundleProvenanceError,
        ScoringPreflightError,
        UnsupportedModelFamily,
        _role_counts,
        check_bundle_files,
        check_bundle_provenance,
        check_mel_matches_study,
        describe_bundle,
    )
    from voice_detector.hashing import hash_directory
    from voice_detector.preprocessing import PREPROCESSING_VERSION

    if not bundle_dirs:
        raise ProbeRefused("no_bundles", hint="pass --bundle once per CNN")
    if treated:
        for bundle_dir in bundle_dirs:
            pin = pins.get(Path(bundle_dir).name)
            if pin is not None and pin.stage == "phase1":
                raise ProbeRefused(
                    "treated_refused_for_phase1",
                    bundle=pin.name,
                    hint="the treated conditions apply to the E1 and E2 models only; "
                    "probe Phase 1 models with probes.yaml",
                )
    checked: list[CheckedBundle] = []
    seen: set[str] = set()
    for bundle_dir in bundle_dirs:
        bundle_dir = Path(bundle_dir)
        name = bundle_dir.name
        if name in seen:
            raise ProbeRefused("duplicate_bundle", bundle=name)
        seen.add(name)
        pin = pins.get(name)
        if pin is None:
            raise ProbeRefused("bundle_not_pinned", bundle=name, pinned=sorted(pins))
        if not bundle_dir.is_dir():
            raise ProbeRefused("bundle_not_found", bundle=str(bundle_dir))
        actual = hash_directory(bundle_dir)
        if actual != pin.bundle_hash:
            raise ProbeRefused(
                "bundle_hash_mismatch", bundle=name, pinned=pin.bundle_hash, actual=actual
            )
        try:
            descriptor = describe_bundle(bundle_dir)
        except UnsupportedModelFamily as exc:
            raise ProbeRefused("unsupported_model_family", bundle=name, detail=str(exc)) from exc
        except ScoringPreflightError as exc:
            raise ProbeRefused("bundle_invalid", bundle=name, detail=str(exc)) from exc
        if descriptor.model_family != "cnn":
            raise ProbeRefused(
                "unsupported_model_family",
                bundle=name,
                family=descriptor.model_family,
                hint="probe-dev reads per-column CNN scores; it scores CNN bundles only",
            )
        if descriptor.seed != pin.seed:
            raise ProbeRefused("bundle_invalid", bundle=name, detail="seed differs from its pin")
        if pin.stage in PIN_ARM_OF_STAGE:
            check_study_record(descriptor.run_record, pin)
        try:
            check_mel_matches_study(descriptor, study_config)
        except ScoringPreflightError as exc:
            raise ProbeRefused("mel_mismatch", bundle=name, detail=str(exc)) from exc
        try:
            check_bundle_files(descriptor, bundle_dir)
        except ScoringPreflightError as exc:
            raise ProbeRefused("bundle_invalid", bundle=name, detail=str(exc)) from exc
        # Before the provenance check, which reads the class counts of this block.
        metrics = descriptor.run_record.get("dev_select_metrics")
        if not isinstance(metrics, Mapping) or not metrics:
            raise ProbeRefused("no_select_metrics", bundle=name)
        check_metric_fields(metrics, name)
        # The gate scores at the bundle's threshold, so the recorded confusion
        # counts are comparable only if they were taken at the same one.
        if metrics["threshold"] != descriptor.threshold:
            raise ProbeRefused(
                "recorded_metrics_invalid",
                bundle=name,
                field="threshold",
                problem="differs from the bundle's threshold",
            )
        try:
            check_bundle_provenance(
                descriptor,
                reservation,
                reservation_sha256,
                preprocessing_version=PREPROCESSING_VERSION,
                bundle_hash=actual,
                accepted_hashes=[p.bundle_hash for p in pins.values()],
            )
        except BundleProvenanceError as exc:
            raise ProbeRefused("bundle_provenance_mismatch", bundle=name, detail=str(exc)) from exc
        # check_bundle_provenance returns early for a pinned bundle without
        # provenance, before its own count check: so check the counts here.
        expected = _role_counts(reservation, "select")
        got = (metrics["n_bonafide"], metrics["n_spoof"])
        if got != expected:
            raise ProbeRefused(
                "select_counts_mismatch",
                bundle=name,
                recorded=list(got),
                reservation=list(expected),
            )
        check_metric_totals(metrics, name)
        checked.append(CheckedBundle(bundle_dir, pin, descriptor))
    required = () if treated else pins.items()
    missing = sorted(n for n, p in required if p.stage == "phase1" and n not in seen)
    if missing:
        raise ProbeRefused(
            "missing_bundles",
            missing=missing,
            hint="a reading needs every pinned Phase 1 CNN: pass --bundle once per pin",
        )
    return checked


# ---------------------------------------------------------------------------
# Rows
# ---------------------------------------------------------------------------


def require_select_rows(rows: Sequence[Mapping[str, Any]]) -> None:
    """Refuse every row that is not development ``select``, before any decode."""

    bad = [
        str(row.get("clip_id"))
        for row in rows
        if row.get("official_split") != "development" or row.get("development_role") != "select"
    ]
    if bad:
        raise ProbeRefused(
            "row_not_select",
            n_rows=len(bad),
            hint="probe-dev scores development select clips only; "
            "evaluation, train and threshold rows are refused",
        )


def require_pool_rows(rows: Sequence[Mapping[str, Any]], label: str) -> None:
    """Room tone comes from train clips of one label only."""

    if not rows:
        raise ProbeRefused("pool_rows_invalid", label=label, detail="no train clips of this label")
    bad = [r for r in rows if r.get("official_split") != "train" or r.get("label") != label]
    if bad:
        raise ProbeRefused(
            "pool_rows_invalid",
            label=label,
            n_rows=len(bad),
            hint="a room-tone pool takes train clips of its own label only",
        )


def _checked_audio_rows(
    rows: Sequence[Mapping[str, Any]], label: str, path_exists: Callable[[str], bool]
) -> list[Mapping[str, Any]]:
    """Train rows a pool decodes: unique, with a path, a checksum and a file."""

    ids = [str(r["clip_id"]) for r in rows]
    problems = []
    if len(set(ids)) != len(ids):
        problems.append("a clip_id appears twice")
    if any(not r.get("local_path") for r in rows):
        problems.append("a clip has no local_path")
    elif any(not path_exists(str(r["local_path"])) for r in rows):
        problems.append("an audio file is missing")
    digests = [r.get("checksum_sha256") for r in rows]
    if any(not (isinstance(d, str) and len(d) == 64) for d in digests):
        problems.append("a clip has no checksum_sha256")
    if problems:
        raise ProbeRefused("pool_rows_invalid", label=label, problems=problems)
    return sorted(rows, key=lambda r: str(r["clip_id"]))


def select_rows(rows: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [
        r
        for r in rows
        if r.get("official_split") == "development" and r.get("development_role") == "select"
    ]


def pool_rows(rows: Sequence[Mapping[str, Any]], label: str) -> list[Mapping[str, Any]]:
    return [r for r in rows if r.get("official_split") == "train" and r.get("label") == label]


# ---------------------------------------------------------------------------
# Preflight
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProbeInputs:
    """The command's arguments plus the frozen settings files it reads."""

    probes_path: Path
    bundle_dirs: tuple[Path, ...]
    pins_path: Path
    manifest_dir: Path
    reservation_path: Path
    out_dir: Path
    report_path: Path
    rerun_reason: str | None = None
    all_spoof: bool = False
    max_clips: int | None = None
    evaluation_protocol_path: Path = Path("configs/evaluation_protocol.yaml")
    robustness_spec_path: Path = Path("configs/robustness_spec.yaml")
    study_config_path: Path = Path("configs/cnn_study.yaml")
    # silence-probes-v3 only: compare-silence's rules, fixed when E1 is first scored.
    compare_settings_path: Path | None = None


@dataclass
class Preflight:
    """What every check before decoding established."""

    inputs: ProbeInputs
    settings: ProbeSettings
    trim_rule: dict[str, float]
    bundles: list[CheckedBundle]
    tolerances: Any  # eval_scoring.ParityTolerances
    select: list[Mapping[str, Any]]
    pool_rows: dict[str, list[Mapping[str, Any]]]
    out_dir: Path
    report_path: Path
    rerun_history: list[dict[str, Any]]
    hashes: dict[str, str] = field(default_factory=dict)
    commit: str = "unknown"
    tracked_files_clean: bool = True
    # Read again before the report: the code must not move under a run.
    code_state: Callable[[], Any] | None = None


def plan_subset(
    select: Sequence[Mapping[str, Any]], settings: ProbeSettings, inputs: ProbeInputs
) -> tuple[list[Mapping[str, Any]], list[Mapping[str, Any]], bool]:
    """``(select clips the run scores, probe subset, whether it takes all spoof)``.

    A smoke run caps each group first and then takes every spoof clip left.
    """

    smoke = inputs.max_clips is not None
    all_spoof = bool(inputs.all_spoof or smoke)
    scored = _limit(select, inputs.max_clips) if smoke else list(select)
    return scored, draw_subset(scored, settings, all_spoof=all_spoof), all_spoof


def check_writable(out_dir: Path, report_path: Path) -> None:
    """Both outputs can be created, judged without creating anything."""

    for folder in (out_dir, report_path.parent):
        blocked = any(p.exists() and not p.is_dir() for p in (folder, *folder.parents))
        if blocked or not os.access(_existing_parent(folder), os.W_OK | os.X_OK):
            raise ProbeRefused("output_not_writable", folder=str(folder))


def check_report_text(
    settings: ProbeSettings,
    bundles: Sequence[CheckedBundle],
    select: Sequence[Mapping[str, Any]],
    hashes: Mapping[str, str],
) -> None:
    """Scan the report text that is known before scoring for private content.

    A word of it that equals the host name would otherwise refuse the report
    after an hour of scoring, and again on every rebuild on this host.
    """

    from voice_detector.exploration import find_private_content
    from voice_detector.manifest import package_version
    from voice_detector.runtime import scoring_library_versions

    host = socket.gethostname()
    if any(name.isdigit() for name in (host, host.split(".")[0])):
        raise ProbeRefused(
            "private_content_in_report",
            kinds=["hostname"],
            hint="a host name of digits only matches the report's numbers; run elsewhere",
        )
    found = find_private_content(
        canonical_json(
            {
                "words": REPORT_WORDS.split(),
                "experiment": experiment_text(settings.version),
                "groups": ["pooled", *sorted({clip_group(row) for row in select})],
                "notes": [
                    *notes_for(settings.version),
                    SMOKE_NOTE,
                    CODE_CHANGED_NOTE,
                    NO_RECORDS_NOTE,
                    ROOM_TONE_NOTE,
                ],
                "conditions": list(settings.conditions),
                "models": [b.pin.name for b in bundles],
                "families": sorted({b.pin.family for b in bundles}),
                "settings_sha256": dict(hashes),
                "package_version": package_version(),
                "library_versions": scoring_library_versions(),
                "hardware": _hardware(None),
            }
        )
    )
    if found:
        raise ProbeRefused(
            "private_content_in_report",
            kinds=found,
            hint="nothing was scored; text a report can hold matches the private-content scan",
        )


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require_clean_tree(state: Any) -> None:
    if state.changed is None or state.changed:
        raise ProbeRefused(
            "tracked_files_changed",
            changed=list(state.changed) if state.changed is not None else "git cannot say",
            hint="E0 records the commit it ran on; commit or discard tracked changes first",
        )


def load_reservation(path: Path) -> tuple[dict[str, Any], str]:
    """The frozen development reservation and the hash of its file."""

    from voice_detector.eval_scoring import check_reservation_coverage
    from voice_detector.reservation import parse_frozen_record

    reservation_path = Path(path)
    if not reservation_path.is_file():
        raise ProbeRefused("reservation_mismatch", detail="the reservation record is missing")
    reservation_bytes = reservation_path.read_bytes()
    try:
        reservation, _ = parse_frozen_record(
            reservation_bytes.decode("utf-8"), source=str(reservation_path)
        )
        check_reservation_coverage(reservation)
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        raise ProbeRefused("reservation_mismatch", detail=f"{type(exc).__name__}: {exc}") from exc
    return reservation, hashlib.sha256(reservation_bytes).hexdigest()


def load_catalog(
    manifest_dir: Path, reservation: Mapping[str, Any]
) -> tuple[list[Mapping[str, Any]], Path]:
    """The manifest rows, checked against the reservation, and the catalog file."""

    from voice_detector.manifest import read_manifest_sqlite
    from voice_detector.reservation import verify_frozen_reservation

    catalog = Path(manifest_dir) / "manifest.sqlite"
    if not catalog.is_file():
        raise ProbeRefused("catalog_not_found", hint="rebuild the manifest with build-manifest")
    try:
        rows, _ = read_manifest_sqlite(catalog)
    except (sqlite3.Error, ValueError, KeyError) as exc:
        raise ProbeRefused("catalog_unreadable", detail=f"{type(exc).__name__}: {exc}") from exc
    try:
        verify_frozen_reservation(rows, reservation)
    except ValueError as exc:
        raise ProbeRefused("reservation_mismatch", detail=str(exc)) from exc
    return rows, catalog


def check_compare_settings(
    path: Path | None,
    settings: ProbeSettings,
    tracked: Callable[[Path, Path | None], bool],
    root: Path | None,
) -> str | None:
    """A v3 run needs compare-silence's settings: committed, complete, for this probe file.

    Their hash goes into run.json, so the rules are fixed before E1 is first
    read; compare-silence refuses a store scored under other ones. Returns the
    hash, or None for a v2 run, which takes none.
    """

    if settings.version != PROBES_V3_VERSION:
        if path is not None:
            raise ProbeRefused(
                "arguments_not_used",
                arguments=["--compare-settings"],
                hint="only silence-probes-v3 runs take compare settings",
            )
        return None
    if path is None:
        raise ProbeRefused(
            "missing_arguments",
            missing=["--compare-settings"],
            hint="pass configs/silence/compare_e1e2.yaml",
        )
    from voice_detector.silence_compare import load_compare_settings

    if not tracked(Path(path), root):
        raise ProbeRefused(
            "settings_not_tracked",
            file=Path(path).name,
            hint="pass the committed files under configs/silence/",
        )
    compare = load_compare_settings(Path(path))
    if compare.probes_sha256 != settings.sha256:
        raise ProbeRefused(
            "compare_settings_invalid", detail="they name another probe settings file"
        )
    boot = (compare.n_resamples, compare.confidence_level, compare.bootstrap_seed)
    if boot != (settings.n_resamples, settings.confidence_level, settings.bootstrap_seed):
        raise ProbeRefused("compare_settings_invalid", detail="the bootstrap differs")
    if not compare.complete:
        raise ProbeRefused(
            "compare_settings_incomplete",
            hint="the Phase 1 trim rises must be declared before any E1 or E2 store exists",
        )
    return compare.sha256


def preflight(
    inputs: ProbeInputs,
    *,
    code_state: Callable[[], Any] | None = None,
    path_exists: Callable[[str], bool] | None = None,
    is_tracked: Callable[[Path, Path | None], bool] | None = None,
) -> Preflight:
    """Every check that needs no audio, in the order the cheapest fail first.

    ``code_state`` and ``path_exists`` are replaceable for tests; by default they
    are git's view of the tracked files and the manifest's file resolver, and
    ``is_tracked(path, root)`` is git's view of one settings file.
    """

    import yaml

    from voice_detector.eval_scoring import (
        ParityTolerances,
        ScoringPreflightError,
        validate_scoring_rows,
    )
    from voice_detector.evaluation import load_evaluation_spec

    if inputs.max_clips is not None and inputs.max_clips < MIN_SMOKE_CLIPS:
        raise ProbeRefused("invalid_max_clips", max_clips=inputs.max_clips, minimum=MIN_SMOKE_CLIPS)
    out_dir, report_path = check_output_paths(inputs.out_dir, inputs.report_path)
    history = rerun_history(out_dir, report_path, inputs.rerun_reason)
    check_history_private(inputs.rerun_reason, history)

    if code_state is None:
        from voice_detector.manifest import code_state as code_state_fn

        code_state = code_state_fn
    state = code_state()
    require_clean_tree(state)

    # The criteria must not move: the settings and pins are tracked files (so the
    # clean-tree check pins their bytes to the commit), and the frozen configs are
    # read from the checkout that is running, not from the current folder.
    root = None if state.root is None else Path(state.root)
    tracked = is_tracked or _is_tracked
    for path in (inputs.probes_path, inputs.pins_path):
        if not tracked(Path(path), root):
            raise ProbeRefused(
                "settings_not_tracked",
                file=Path(path).name,
                hint="pass the committed files under configs/silence/",
            )
    if root is not None:
        inputs = replace(
            inputs,
            evaluation_protocol_path=root / inputs.evaluation_protocol_path,
            robustness_spec_path=root / inputs.robustness_spec_path,
            study_config_path=root / inputs.study_config_path,
        )

    study = yaml.safe_load(Path(inputs.study_config_path).read_text(encoding="utf-8")) or {}
    sample_rate = int(study.get("mel", {}).get("sample_rate_hz", 0))
    settings = load_probe_settings(inputs.probes_path, sample_rate_hz=sample_rate)
    trim_rule = check_trim_rule(settings, inputs.robustness_spec_path)
    if settings.treatment is not None:
        if not tracked(settings.treatment_path, root):
            raise ProbeRefused(
                "settings_not_tracked",
                file=settings.treatment_path.name,
                hint="pass the committed files under configs/silence/",
            )
        mel = study.get("mel", {})
        if settings.treatment.window_seconds != mel.get("window_seconds"):
            raise _invalid("edge_policy window_seconds is not the CNN's window")
    try:
        tolerances = ParityTolerances.from_spec(
            load_evaluation_spec(Path(inputs.evaluation_protocol_path))
        )
    except (ScoringPreflightError, ValueError, OSError) as exc:
        raise ProbeRefused("parity_tolerances_invalid", detail=str(exc)) from exc
    compare_sha256 = check_compare_settings(inputs.compare_settings_path, settings, tracked, root)
    pins = load_bundle_pins(inputs.pins_path)

    reservation, reservation_sha256 = load_reservation(inputs.reservation_path)

    bundles = check_bundles(
        inputs.bundle_dirs,
        pins,
        reservation=reservation,
        reservation_sha256=reservation_sha256,
        study_config=study,
        treated=settings.treatment is not None,
    )

    rows, catalog = load_catalog(inputs.manifest_dir, reservation)

    select = select_rows(rows)
    require_select_rows(select)
    if path_exists is None:
        from voice_detector.manifest import resolve_local_path

        def path_exists(local_path: str) -> bool:
            return resolve_local_path(local_path).is_file()

    try:
        select = validate_scoring_rows(select, "development", path_exists=path_exists)
    except ScoringPreflightError as exc:
        raise ProbeRefused("rows_invalid", detail=str(exc)) from exc
    pools: dict[str, list[Mapping[str, Any]]] = {}
    for label in ("bonafide", "spoof"):
        chosen = pool_rows(rows, label)
        require_pool_rows(chosen, label)
        pools[label] = _checked_audio_rows(chosen, label, path_exists)

    hashes = {
        "probes": settings.sha256,
        "bundle_pins": _sha256(inputs.pins_path),
        "evaluation_protocol": _sha256(inputs.evaluation_protocol_path),
        "robustness_spec": _sha256(inputs.robustness_spec_path),
        "cnn_study": _sha256(inputs.study_config_path),
        "reservation": reservation_sha256,
        "catalog": _sha256(catalog),
        "manifest": str(reservation["manifest_hash_after"]),
    }
    if settings.treatment_sha256 is not None:
        hashes["edge_policy"] = settings.treatment_sha256
    if compare_sha256 is not None:
        hashes["compare"] = compare_sha256
    # Everything below needs the rows and settings, and no audio.
    plan_subset(select, settings, inputs)
    check_writable(out_dir, report_path)
    check_report_text(settings, bundles, select, hashes)
    return Preflight(
        inputs=inputs,
        settings=settings,
        trim_rule=trim_rule,
        bundles=bundles,
        tolerances=tolerances,
        select=select,
        pool_rows=pools,
        out_dir=out_dir,
        report_path=report_path,
        rerun_history=history,
        hashes=hashes,
        commit=str(state.commit),
        tracked_files_clean=True,
        code_state=code_state,
    )


def gate_entry(
    natural_scores: Sequence[float],
    rows: Sequence[Mapping[str, Any]],
    bundle: CheckedBundle,
    tolerances: Any,
) -> dict[str, Any]:
    """One model's gate entry: natural ``select`` scores against ``dev_select_metrics``."""

    import numpy as np

    from voice_detector.eval_scoring import compare_with_recorded
    from voice_detector.metrics import evaluate_clip_scores
    from voice_detector.scoring import SCORE_DIRECTION

    got = evaluate_clip_scores(
        [str(r["clip_id"]) for r in rows],
        [str(r["label"]) for r in rows],
        np.asarray(natural_scores, dtype=np.float64),
        threshold=bundle.descriptor.threshold,
        score_direction=SCORE_DIRECTION,
    ).as_dict()
    return compare_with_recorded(
        got, bundle.descriptor.run_record.get("dev_select_metrics") or {}, tolerances
    )


# ---------------------------------------------------------------------------
# Subset, clip facts and donors
# ---------------------------------------------------------------------------


def clip_group(row: Mapping[str, Any]) -> str:
    return "bonafide" if row["label"] == "bonafide" else str(row["attack_id"])


def draw_subset(
    rows: Sequence[Mapping[str, Any]], settings: ProbeSettings, *, all_spoof: bool = False
) -> list[Mapping[str, Any]]:
    """The probe subset: :func:`draw_subset_rows` with the probe settings' numbers."""

    return draw_subset_rows(
        rows,
        spoof_per_attack=settings.spoof_per_attack,
        seed=settings.edge.seed,
        all_spoof=all_spoof,
    )


def draw_subset_rows(
    rows: Sequence[Mapping[str, Any]], *, spoof_per_attack: int, seed: int, all_spoof: bool = False
) -> list[Mapping[str, Any]]:
    """Every bona fide clip and ``spoof_per_attack`` clips of each attack, sorted by ID.

    Each attack's draw comes from ``seed`` and the attack alone, over its clips
    sorted by ID, so neither row order nor the other attacks change it.
    ``all_spoof`` takes every spoof clip (the declared rescoring of design 5.1).
    """

    import numpy as np

    from voice_detector.augmentation import derive_clip_seed

    require_select_rows(rows)
    by_group: dict[str, list[Mapping[str, Any]]] = {}
    for row in sorted(rows, key=lambda r: str(r["clip_id"])):
        by_group.setdefault(clip_group(row), []).append(row)
    if "bonafide" not in by_group or len(by_group) < 2:
        raise ProbeRefused("subset_invalid", detail="select needs bona fide and spoof clips")
    chosen: list[Mapping[str, Any]] = list(by_group.pop("bonafide"))
    for attack, members in sorted(by_group.items()):
        if all_spoof:
            chosen += members
            continue
        if len(members) < spoof_per_attack:
            raise ProbeRefused(
                "subset_invalid",
                attack=attack,
                available=len(members),
                declared=spoof_per_attack,
            )
        rng = np.random.default_rng(derive_clip_seed(f"subset|{attack}", seed))
        picks = rng.choice(len(members), size=spoof_per_attack, replace=False)
        chosen += [members[i] for i in sorted(picks)]
    return sorted(chosen, key=lambda r: str(r["clip_id"]))


def subset_hash(rows: Sequence[Mapping[str, Any]]) -> str:
    return subset_digest((str(row["clip_id"]), clip_group(row)) for row in rows)


@dataclass(frozen=True)
class ClipFacts:
    """What the frozen rules say about one natural clip; computed once."""

    clip_id: str
    group: str
    speaker_id: str
    n_samples: int
    core: tuple[int, int]  # frozen silence_trim, (0, n) when it keeps the clip whole
    kept_whole: bool
    n_windows: int
    edge_shares: tuple[float, ...]
    silent_last_window: bool
    short_core: bool  # the probe cut leaves under min_core_seconds: never a donor
    edge_columns: tuple[int, ...]  # edge columns in each window


def clip_facts(
    row: Mapping[str, Any],
    waveform: Any,
    settings: ProbeSettings,
    trim_rule: Mapping[str, float],
    geometry: ColumnGeometry,
) -> ClipFacts:
    from voice_detector.edge_policy import cut_edges
    from voice_detector.preprocessing import window_spans

    sample_rate = settings.edge.sample_rate_hz
    core, kept = frozen_core(waveform, trim_rule, sample_rate_hz=sample_rate)
    spans = window_spans(
        int(waveform.size), window_samples=geometry.window_samples, n_fft=geometry.n_fft
    )
    shares = tuple(window_edge_shares(spans, core, geometry.window_samples))
    return ClipFacts(
        clip_id=str(row["clip_id"]),
        group=clip_group(row),
        speaker_id=str(row["speaker_id"]),
        n_samples=int(waveform.size),
        core=core,
        kept_whole=kept,
        n_windows=len(spans),
        edge_shares=shares,
        silent_last_window=is_silent_last_window(shares, settings),
        short_core=not cut_edges(waveform, settings.edge).usable,
        edge_columns=tuple(int(n) for n in edge_column_mask(spans, core, geometry).sum(axis=1)),
    )


def donor_hash(donors: Mapping[str, str]) -> str:
    digest = hashlib.sha256()
    for clip_id in sorted(donors):
        digest.update(f"{clip_id}|{donors[clip_id]}\n".encode())
    return digest.hexdigest()


def draw_donors(
    rows: Sequence[Mapping[str, Any]],
    facts: Mapping[str, ClipFacts],
    settings: ProbeSettings,
    condition: str,
) -> dict[str, str]:
    """Each clip's donor for one shuffle condition, drawn with the probe seed."""

    short_core = [clip_id for clip_id, fact in facts.items() if fact.short_core]
    return draw_donor_ids(rows, short_core, settings.edge.seed, condition)


def draw_donor_ids(
    rows: Sequence[Mapping[str, Any]], short_core: Collection[str], seed: int, condition: str
) -> dict[str, str]:
    """Each clip's donor for one shuffle condition, from ``clip_rng`` alone.

    ``shuffle-control`` takes a clip of the same group; ``shuffle-test`` a bona
    fide or a spoof clip with even odds, whatever the clip is. ``short_core`` names
    the clips whose cut leaves a short core: they never donate. No label, model or
    order is an input.
    """

    from voice_detector.edge_policy import DonorIndex, clip_rng

    index = DonorIndex(rows, short_core=short_core)
    pick = {"shuffle-control": index.same_group, "shuffle-test": index.label_blind}[condition]
    seeded = SimpleNamespace(seed=seed)  # clip_rng reads nothing but the seed
    return {
        str(row["clip_id"]): pick(
            str(row["clip_id"]), clip_rng(seeded, condition, str(row["clip_id"]))
        )
        for row in sorted(rows, key=lambda r: str(r["clip_id"]))
    }


class EditDigest:
    """``edit_sha256`` of one condition (WP3c): which audio each subset clip was scored on.

    A clip that was edited adds ``clip_id|dtype|shape|`` and the bytes of the exact
    array the models scored; a skipped clip adds ``clip_id|skip_reason``. The
    per-clip digests are folded in clip-ID order, so two runs that agree here
    scored the same audio whatever their commits. ``natural`` covers the subset
    clips only, like every other condition.
    """

    def __init__(self) -> None:
        self._clips: dict[str, str] = {}

    def add(self, clip_id: str, waveform: Any, how: str) -> None:
        import numpy as np

        digest = hashlib.sha256(f"{clip_id}|".encode())
        if waveform is None:
            digest.update(how.encode())
        else:
            array = np.ascontiguousarray(waveform)
            digest.update(f"{array.dtype.str}|{array.shape}|".encode())
            digest.update(array.tobytes())
        self._clips[clip_id] = digest.hexdigest()

    def hexdigest(self) -> str:
        folded = hashlib.sha256()
        for clip_id in sorted(self._clips):
            folded.update(f"{self._clips[clip_id]}\n".encode())
        return folded.hexdigest()


# ---------------------------------------------------------------------------
# Conditions
# ---------------------------------------------------------------------------


@dataclass
class ConditionContext:
    """What the edits read: settings, the frozen trim, donors and room-tone pools."""

    settings: ProbeSettings
    trim_rule: Mapping[str, float]
    decode: Callable[[Mapping[str, Any]], Any]
    rows_by_id: Mapping[str, Mapping[str, Any]]
    donors: dict[str, dict[str, str]] = field(default_factory=dict)
    pools: dict[str, Any] = field(default_factory=dict)  # label -> RoomTonePool
    n_fft: int = 0  # for the scoring windows of ``treated``


def edit_clip(condition: str, row: Mapping[str, Any], waveform: Any, ctx: ConditionContext):
    """``(edited waveform or None, how)``; ``None`` keeps the natural score."""

    from voice_detector.edge_policy import (
        add_leading_tone,
        clip_rng,
        replace_edges_with_tone,
        swap_edges,
    )

    clip_id = str(row["clip_id"])
    edge = ctx.settings.edge
    if condition in TREATED_CONDITIONS:
        return _treated_clip(condition, clip_id, waveform, ctx)
    if condition in ("shuffle-control", "shuffle-test"):
        donor = ctx.donors[condition][clip_id]
        result = swap_edges(waveform, ctx.decode(ctx.rows_by_id[donor]), edge)
    elif condition in TRIM_CONDITIONS:
        trimmed = trim_waveform(
            waveform,
            ctx.settings.trims[condition],
            ctx.trim_rule,
            sample_rate_hz=edge.sample_rate_hz,
        )
        return (None, "kept_original") if trimmed.kept_original else (trimmed.waveform, EDITED)
    elif condition in ("tone-real", "tone-fake"):
        pool = ctx.pools["bonafide" if condition == "tone-real" else "spoof"]
        result = replace_edges_with_tone(waveform, pool, clip_rng(edge, condition, clip_id), edge)
    elif condition == "add-1s":
        result = add_leading_tone(
            waveform, ctx.pools["bonafide"], clip_rng(edge, condition, clip_id), edge
        )
    else:
        raise ProbeRefused("unknown_condition", unknown=[condition], known=list(CONDITIONS))
    return (result.waveform, EDITED) if result.edited else (None, str(result.skipped))


def _treated_clip(condition: str, clip_id: str, waveform: Any, ctx: ConditionContext):
    """Rule C: one training window per natural scoring window, joined without a crossfade.

    ``window_spans`` returns exactly those windows again, so scoring is unchanged.
    ``treated-no-fill`` makes the same draws and repeats the kept core alone.
    """

    import numpy as np

    from voice_detector.edge_policy import clip_plan, probe_rng, tile_to, treat_window
    from voice_detector.preprocessing import window_spans

    treatment = ctx.settings.treatment
    length = treatment.window_samples
    seed = ctx.settings.edge.seed
    n_windows = len(window_spans(waveform.size, window_samples=length, n_fft=ctx.n_fft))
    windows = []
    for k in range(n_windows):
        rng = probe_rng(seed, clip_id, k)
        if condition == "treated":
            window = treat_window(waveform, rng, ctx.pools["bonafide"], treatment).window
        else:
            cut, plan = clip_plan(waveform, rng, treatment)
            window = (
                None
                if plan is None
                else tile_to(cut.core[plan.core_from : plan.core_to], length)
            )
        if window is None:
            return None, "short_core"
        windows.append(window)
    return np.concatenate(windows), EDITED


# ---------------------------------------------------------------------------
# The run: gate, subset, conditions (serial; condition -> clip -> models)
# ---------------------------------------------------------------------------

# tone-fake runs last so the spoof pool (about 1.5 GB) is built once, at the end.
RUN_ORDER = (
    *(c for c in CONDITIONS if c != "tone-fake"),
    *TREATED_CONDITIONS,
    "tone-fake",
)


@dataclass
class ProbeResult:
    """Everything the statistics and the report read; no audio."""

    gate: dict[str, dict[str, Any]]
    smoke: bool
    all_spoof: bool  # the policy the subset was drawn with: asked for, or a smoke run
    max_clips_per_group: int | None  # the smoke cap applied before the draw
    models: list[str]
    facts: dict[str, ClipFacts]  # every select clip scored by the gate
    subset: list[Mapping[str, Any]]
    subset_sha256: str
    donor_sha256: dict[str, str]
    # condition -> model -> clip_id -> score; natural also has its edges-left-out score
    scores: dict[str, dict[str, dict[str, float]]]
    left_out: dict[str, dict[str, float | None]]  # model -> clip_id -> score
    # model -> clip_id -> (mean edge-column score or None, mean speech-column score or None)
    column_means: dict[str, dict[str, tuple[float | None, float | None]]]
    edits: dict[str, dict[str, str]]  # condition -> clip_id -> edited or a skip reason
    pools: dict[str, dict[str, Any]]
    seconds: dict[str, float]
    store_sha256: str = ""
    threads: int | None = None


def verified_decoder(sample_rate_hz: int) -> Callable[[Mapping[str, Any]], Any]:
    """Decode a row only if its bytes are the manifest's (``decode_verified``)."""

    from voice_detector.eval_scoring import AudioChecksumError, decode_verified

    def decode(row: Mapping[str, Any]) -> Any:
        try:
            return decode_verified(
                str(row["local_path"]), sample_rate_hz, str(row["checksum_sha256"])
            )
        except AudioChecksumError as exc:
            raise ProbeRefused(
                "audio_checksum_mismatch", clip_id=str(row["clip_id"]), detail=str(exc)
            ) from exc
        except (OSError, RuntimeError, ValueError) as exc:
            raise ProbeRefused(
                "audio_unreadable", clip_id=str(row["clip_id"]), detail=type(exc).__name__
            ) from exc

    return decode


def load_pinned_scorer(bundle: CheckedBundle) -> Any:
    """The CNN scorer, hash-verified again as it loads. The only place torch is imported."""

    from voice_detector.cnn_scoring import load_cnn_scorer

    return load_cnn_scorer(
        bundle.path,
        expected_bundle_hash=bundle.pin.bundle_hash,
        expected_threshold=bundle.descriptor.threshold,
    )


def _load_scorers(
    bundles: Sequence[CheckedBundle], load_scorer: Callable[[CheckedBundle], Any]
) -> dict[str, Any]:
    """Each bundle's scorer by name; whatever a load raises becomes a refusal."""

    scorers = {}
    for bundle in bundles:
        try:
            scorers[bundle.pin.name] = load_scorer(bundle)
        except ProbeRefused:
            raise
        except Exception as exc:  # torch and the loader raise many kinds
            raise ProbeRefused(
                "bundle_load_failed",
                bundle=bundle.pin.name,
                detail=f"{type(exc).__name__}: {exc}",
            ) from exc
    return scorers


def _geometry(bundles: Sequence[CheckedBundle]) -> ColumnGeometry:
    shapes = {ColumnGeometry.from_mel(b.descriptor.run_record["mel_config"]) for b in bundles}
    if len(shapes) != 1:
        raise ProbeRefused("mel_mismatch", detail="the bundles window audio differently")
    return shapes.pop()


def _finite(value: float, clip_id: str, model: str, condition: str) -> float:
    import math

    if not math.isfinite(value):
        raise ProbeRefused("nonfinite_score", clip_id=clip_id, model=model, condition=condition)
    return float(value)


def _limit(rows: Sequence[Mapping[str, Any]], per_group: int) -> list[Mapping[str, Any]]:
    """The first ``per_group`` clips of each group by ID (smoke runs only)."""

    seen: dict[str, int] = {}
    kept = []
    for row in sorted(rows, key=lambda r: str(r["clip_id"])):
        group = clip_group(row)
        if seen.get(group, 0) < per_group:
            seen[group] = seen.get(group, 0) + 1
            kept.append(row)
    return kept


def run_probes(
    pre: Preflight,
    *,
    load_scorer: Callable[[CheckedBundle], Any] = load_pinned_scorer,
    decode: Callable[[Mapping[str, Any]], Any] | None = None,
    progress: Callable[[str], None] | None = None,
    torch_threads: int | None = None,
) -> ProbeResult:
    """Score the gate, then every condition, and write the store the report reads.

    Nothing is decoded before the rows are checked again here, and nothing is
    written before every scorer has loaded. The attempt is then recorded, and
    its record is given the outcome when scoring ends or refuses. If any model
    misses its recorded ``dev_select_metrics``, the natural scores and the parity
    table are kept, no ``store.json`` is written and the run is refused with
    ``parity_failed``.
    """

    say = progress or (lambda message: None)
    settings = pre.settings
    max_clips = pre.inputs.max_clips
    smoke = max_clips is not None
    require_select_rows(pre.select)
    for label, rows in pre.pool_rows.items():
        require_pool_rows(rows, label)
    select, subset, all_spoof = plan_subset(pre.select, settings, pre.inputs)
    geometry = _geometry(pre.bundles)
    if decode is None:
        decode = verified_decoder(settings.edge.sample_rate_hz)

    # A scorer that cannot load must not leave a run behind.
    scorers = _load_scorers(pre.bundles, load_scorer)

    from voice_detector.runtime import configure_torch

    torch_threads = torch_threads or os.cpu_count() or 1
    configure_torch(torch_threads, deterministic=True)  # a no-op without torch

    replaced = read_report(pre.report_path)
    attempt = {
        "schema_version": ATTEMPT_VERSION,
        "run_id": uuid.uuid4().hex,
        "started_at": datetime.now(UTC).isoformat(timespec="microseconds"),
        "reason": pre.inputs.rerun_reason,
        "smoke": smoke,
        "max_clips": max_clips,
        "all_spoof": all_spoof,
        "git_commit": pre.commit,
        "probes_sha256": settings.sha256,
        "replaced_report": None
        if replaced is None
        else {"run_id": replaced.run_id, "sha256": replaced.sha256},
        "outcome": None,  # stays so if the process dies or raises unexpectedly
        "store_sha256": None,
        "earlier": pre.rerun_history,
    }
    out_dir = pre.out_dir
    write_attempt(out_dir, attempt)
    set_store_aside(out_dir)
    try:
        result = _score_run(
            pre,
            attempt,
            scorers=scorers,
            select=select,
            subset=subset,
            all_spoof=all_spoof,
            geometry=geometry,
            decode=decode,
            say=say,
            torch_threads=torch_threads,
        )
    except ProbeRefused as refusal:
        write_attempt(out_dir, {**attempt, "outcome": refusal.reason})
        raise
    write_attempt(out_dir, {**attempt, "outcome": "scored", "store_sha256": result.store_sha256})
    return result


def _score_run(
    pre: Preflight,
    attempt: Mapping[str, Any],
    *,
    scorers: Mapping[str, Any],
    select: Sequence[Mapping[str, Any]],
    subset: list[Mapping[str, Any]],
    all_spoof: bool,
    geometry: ColumnGeometry,
    decode: Callable[[Mapping[str, Any]], Any],
    say: Callable[[str], None],
    torch_threads: int,
) -> ProbeResult:
    """The scoring of a recorded attempt, up to its ``store.json``."""

    import time

    import numpy as np

    from voice_detector.edge_policy import build_room_tone_pool
    from voice_detector.eval_scoring import parity_passed

    settings = pre.settings
    max_clips = pre.inputs.max_clips
    smoke = max_clips is not None
    models = list(scorers)
    out_dir = pre.out_dir

    def score(waveform: Any, clip_id: str, condition: str) -> dict[str, Any]:
        out = {}
        for model in models:
            result = scorers[model].score_with_columns(waveform)
            value = _finite(float(np.mean(result.window_scores)), clip_id, model, condition)
            out[model] = (value, result)
        return out

    seconds: dict[str, float] = {}
    # silence-probes-v3 only, so that E0's run.json keeps its keys.
    fingerprint = settings.version == PROBES_V3_VERSION
    in_subset = {str(r["clip_id"]) for r in subset}
    edit_digests: dict[str, EditDigest] = {"natural": EditDigest()}
    started = time.perf_counter()
    facts: dict[str, ClipFacts] = {}
    natural: dict[str, dict[str, float]] = {m: {} for m in models}
    left_out: dict[str, dict[str, float | None]] = {m: {} for m in models}
    column_means: dict[str, dict[str, tuple[float | None, float | None]]] = {m: {} for m in models}
    for i, row in enumerate(select):
        clip_id = str(row["clip_id"])
        waveform = decode(row)
        fact = clip_facts(row, waveform, settings, pre.trim_rule, geometry)
        facts[clip_id] = fact
        if fingerprint and clip_id in in_subset:
            edit_digests["natural"].add(clip_id, waveform, "natural")
        for model, (value, result) in score(waveform, clip_id, "natural").items():
            natural[model][clip_id] = value
            mask = edge_column_mask(result.spans, fact.core, geometry)
            left_out[model][clip_id] = edges_left_out(
                result.window_scores, result.column_scores, mask
            ).score
            columns = np.asarray(result.column_scores)
            column_means[model][clip_id] = (
                float(columns[mask].mean()) if mask.any() else None,
                float(columns[~mask].mean()) if (~mask).any() else None,
            )
        if (i + 1) % 1000 == 0:
            say(f"natural: {i + 1}/{len(select)} clips")
    seconds["natural"] = round(time.perf_counter() - started, 1)

    # Before the gate, so that a run it refuses still leaves its predictions.
    natural_select = write_natural_select(out_dir, natural)
    gate = {}
    for bundle in pre.bundles:
        name = bundle.pin.name
        if smoke:
            gate[name] = {"checked": False, "within_tolerance": False, "smoke": True}
        else:
            values = [natural[name][str(r["clip_id"])] for r in select]
            gate[name] = gate_entry(values, select, bundle, pre.tolerances)
    parity = {"smoke": smoke, "models": gate, "natural_select_sha256": natural_select}
    atomic_write(out_dir / PARITY_NAME, canonical_json(parity))
    if not smoke and not parity_passed(gate):
        raise ProbeRefused(
            "parity_failed",
            parity=str(out_dir / PARITY_NAME),
            failed=sorted(m for m, e in gate.items() if not e.get("within_tolerance")),
        )

    rows_by_id = {str(r["clip_id"]): r for r in subset}
    subset_facts = {c: facts[c] for c in rows_by_id}
    ctx = ConditionContext(settings, pre.trim_rule, decode, rows_by_id, n_fft=geometry.n_fft)
    donor_sha256 = {}
    for condition in ("shuffle-control", "shuffle-test"):
        try:
            ctx.donors[condition] = draw_donors(subset, subset_facts, settings, condition)
        except ValueError as exc:
            raise ProbeRefused("subset_invalid", condition=condition, detail=str(exc)) from exc
        donor_sha256[condition] = donor_hash(ctx.donors[condition])

    def pool(label: str) -> Any:
        try:
            return build_room_tone_pool(
                pre.pool_rows[label], decode, label=label, settings=settings.edge
            )
        except ValueError as exc:
            if isinstance(exc.__cause__, ProbeRefused):  # e.g. audio_checksum_mismatch
                raise exc.__cause__ from exc
            raise ProbeRefused("pool_rows_invalid", label=label, detail=str(exc)) from exc

    pools: dict[str, dict[str, Any]] = {}
    scores = {"natural": {m: {c: natural[m][c] for c in rows_by_id} for m in models}}
    edits: dict[str, dict[str, str]] = {"natural": {c: "natural" for c in rows_by_id}}
    store: dict[str, str] = {FACTS_NAME: write_facts(out_dir, facts)}
    for condition in (c for c in RUN_ORDER if c in settings.conditions):
        if condition == "natural":
            pass
        else:
            if condition == "tone-real":
                ctx.pools["bonafide"] = pool("bonafide")
            if condition == "tone-fake":
                ctx.pools["spoof"] = pool("spoof")
            started = time.perf_counter()
            scores[condition] = {m: {} for m in models}
            edits[condition] = {}
            edit_digests[condition] = EditDigest()
            for row in subset:
                clip_id = str(row["clip_id"])
                edited, how = edit_clip(condition, row, decode(row), ctx)
                edits[condition][clip_id] = how
                edit_digests[condition].add(clip_id, edited, how)
                if edited is None:
                    for model in models:
                        scores[condition][model][clip_id] = natural[model][clip_id]
                else:
                    for model, (value, _) in score(edited, clip_id, condition).items():
                        scores[condition][model][clip_id] = value
            seconds[condition] = round(time.perf_counter() - started, 1)
            if condition == "tone-fake":
                pools["spoof"] = {
                    "sha256": ctx.pools["spoof"].sha256,
                    **ctx.pools["spoof"].provenance,
                }
                ctx.pools.pop("spoof")  # release it
            if condition == "tone-real":
                pools["bonafide"] = {
                    "sha256": ctx.pools["bonafide"].sha256,
                    **ctx.pools["bonafide"].provenance,
                }
        records = [
            {
                "condition": condition,
                "clip_id": clip_id,
                "group": subset_facts[clip_id].group,
                "speaker_id": subset_facts[clip_id].speaker_id,
                "model": model,
                "score": repr(scores[condition][model][clip_id]),
                "edges_left_out_score": (
                    repr(left_out[model][clip_id])
                    if condition == "natural" and left_out[model][clip_id] is not None
                    else ""
                ),
                "edit": edits[condition][clip_id],
                "silent_last_window": int(subset_facts[clip_id].silent_last_window),
            }
            for clip_id in rows_by_id
            for model in models
        ]
        store[condition] = write_condition(out_dir, condition, records)
        say(f"{condition}: done")

    after = None
    if pre.code_state is not None:
        state = pre.code_state()
        clean = state.changed is not None and not state.changed
        after = {"commit": str(state.commit), "clean": clean}
    subset_sha256 = subset_hash(subset)
    subset_means = {m: {c: column_means[m][c] for c in rows_by_id} for m in models}
    store[NATURAL_SELECT_NAME] = natural_select
    store[COLUMN_MEANS_NAME] = write_column_means(out_dir, subset_means)
    store[RUN_NAME] = write_run(
        out_dir,
        _run_record(
            pre,
            smoke=smoke,
            all_spoof=all_spoof,
            models=models,
            gate=gate,
            pools=pools,
            seconds=seconds,
            subset_sha256=subset_sha256,
            donor_sha256=donor_sha256,
            threads=torch_threads,
            code_state_after=after,
            attempt=attempt,
            edit_sha256=(
                {c: d.hexdigest() for c, d in sorted(edit_digests.items())}
                if fingerprint
                else None
            ),
        ),
    )
    meta = {
        "schema_version": STORE_VERSION,
        "smoke": smoke,
        "models": models,
        "conditions": list(settings.conditions),
        "subset_sha256": subset_sha256,
        "donor_sha256": donor_sha256,
        "room_tone_sha256": {label: entry["sha256"] for label, entry in pools.items()},
        "files_sha256": dict(sorted(store.items())),
    }
    store_sha256 = write_meta(out_dir, meta)
    return ProbeResult(
        gate=gate,
        smoke=smoke,
        all_spoof=all_spoof,
        max_clips_per_group=max_clips,
        models=models,
        facts=facts,
        subset=subset,
        subset_sha256=subset_sha256,
        donor_sha256=donor_sha256,
        scores=scores,
        left_out={m: {c: left_out[m][c] for c in rows_by_id} for m in models},
        column_means=subset_means,
        edits=edits,
        pools=pools,
        seconds=seconds,
        store_sha256=store_sha256,
        threads=torch_threads,
    )


def _run_record(
    pre: Preflight,
    *,
    smoke: bool,
    all_spoof: bool,
    models: Sequence[str],
    gate: Mapping[str, Any],
    pools: Mapping[str, Any],
    seconds: Mapping[str, float],
    subset_sha256: str,
    donor_sha256: Mapping[str, str],
    threads: int,
    code_state_after: Mapping[str, Any] | None,
    attempt: Mapping[str, Any],
    edit_sha256: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """``run.json``: what the report needs about the run, fixed when it scored.

    A silence-probes-v3 run also records, for ``compare-silence``, each bundle's
    stage, arm and checkpoint role (its pin, which ``check_study_record`` held
    against its run record) and ``edit_sha256``; E0's run.json keeps its keys.

    ``hostname`` stays in the store: a rebuild on another host must still refuse
    a report that names the one that scored.
    """

    from voice_detector.manifest import package_version
    from voice_detector.runtime import scoring_library_versions

    bundles = {b.pin.name: b for b in pre.bundles}
    roles = edit_sha256 is not None
    record = {
        "run_id": attempt["run_id"],
        "started_at": attempt["started_at"],
        "rerun_reason": attempt["reason"],
        "replaced_report": attempt["replaced_report"],
        "smoke": smoke,
        "all_spoof": all_spoof,
        "max_clips_per_group": pre.inputs.max_clips,
        "models": list(models),
        "bundles": {
            m: {
                "bundle_hash": bundles[m].pin.bundle_hash,
                "family": bundles[m].pin.family,
                "seed": bundles[m].pin.seed,
                "frozen_threshold": float(bundles[m].descriptor.threshold),
                **(
                    {
                        "stage": bundles[m].pin.stage,
                        "arm": bundles[m].pin.arm,
                        "checkpoint_role": bundles[m].pin.checkpoint,
                    }
                    if roles
                    else {}
                ),
            }
            for m in models
        },
        "git_commit": pre.commit,
        "tracked_files_clean": pre.tracked_files_clean,
        "code_state_after_scoring": code_state_after,
        "package_version": package_version(),
        "settings_sha256": dict(sorted(pre.hashes.items())),
        "probes_sha256": pre.settings.sha256,
        "sample_rate_hz": pre.settings.edge.sample_rate_hz,
        "seeds": {"probe": pre.settings.edge.seed, "bootstrap": pre.settings.bootstrap_seed},
        "library_versions": scoring_library_versions(),
        "hardware": _hardware(threads),
        "hostname": socket.gethostname(),
        "seconds_per_condition": dict(seconds),
        "subset_sha256": subset_sha256,
        "donor_sha256": dict(donor_sha256),
        "room_tone": dict(pools),
        "gate": dict(gate),
        "rerun_history": attempt["earlier"],
    }
    if edit_sha256 is not None:
        record["edit_sha256"] = dict(edit_sha256)
    return record


# ---------------------------------------------------------------------------
# Report (aggregates only: no clip ID, speaker ID, path or host name)
# ---------------------------------------------------------------------------

EXPERIMENT = "E0: frozen Phase 1 CNNs on development select clips"
TREATED_EXPERIMENT = "Silence probes of retrained CNNs on development select clips"
TREATED_SELECTION_NOTE = (
    "The checkpoints were selected on select clips, so every level here is optimistic."
)
ROOM_TONE_NOTE = "The room tone was cut from train clips the CNNs were trained on."
SMOKE_NOTE = "Smoke run (--max-clips): not evidence; no gate check and no reading."
CODE_CHANGED_NOTE = (
    "The commit or the tracked files changed while this run scored: see "
    "provenance.code_state_after_scoring."
)
NO_RECORDS_NOTE = (
    "No record of this run's attempt was found beside its store, so later attempts may be "
    "missing from rerun_history."
)
# The fixed words of a report and of run.json, so that preflight can refuse a host
# of that name before scoring. Words that come from the inputs, such as settings
# names and model families, are scanned from their source in check_report_text.
# Tests build runs and fail if a word is in neither.
REPORT_WORDS = """
    add-1s all_spoof at_frozen_threshold at_own_5pct_point attempt_records_found edge_policy treated
    compare
    treated-no-fill
    balanced_accuracy bonafide bootstrap bundle_hash bundle_hashes checked chosen_on ci_lower
    ci_upper clean column_means column_split complete conditions confusion confusion_delta
    cpu_count cpu_model detection_rate detection_rate_interval difference donor_sha256
    edge_column_mean edges_left_out edges_left_out_minus_natural edited edits eer eer_abs_delta
    eer_interval experiment false false_alarm_rate false_alarm_rate_interval family fn fp
    frozen_threshold git_commit groups h2 hardware inconclusive issue kept_original label large
    large_attacks large_pooled lead library_versions macro_f1 max_clips max_clips_per_group
    median_score_shift median_score_shift_interval minuend minus_natural n_bonafide n_clips
    n_clips_excluded n_clips_with_edges n_excluded n_paired n_segments n_silent_last_window
    n_speakers n_speakers_bonafide n_speakers_spoof n_spoof n_valid_resamples no_edges note
    notes null outcome own_5pct_point package_version pooled pools previous_report_commit
    previous_report_sha256 previous_run_id probes_sha256 q00 q10 q100 q25 q50 q75 q90 reason
    reliance replaced_report report_git_commit report_history report_library_versions
    rerun_reason roc_auc roc_auc_abs_delta room_tone run_id sample_rate_hz schema_version
    seconds_per_condition seed seeds segment_seconds_quantiles segments_per_group_and_side
    settings_sha256 sha256 short_core shuffle-control shuffle-control_minus_natural shuffle-test
    silence-probe-report-v2 small speech_column_mean spoof started_at status store_sha256
    subset_sha256 subtrahend target_fpr tn tone-fake tone-real torch_threads total_seconds tp
    tracked_files_clean trail trim-20 trim-30 trim-30_minus_edges_left_out trim-40 true unknown
    unreadable untraced within_tolerance without_silent_last_window
    written
"""
NOTES = (
    "The trims run on the probe subset, not on the F10 clip set, so their EERs are not "
    "the published silence_trim numbers.",
    "Two or three models are not a population: a reading describes these bundles only.",
    "Scores are uncalibrated: higher means more likely synthetic. All rates are on "
    "development select clips of the training attacks; nothing here says how unseen "
    "attacks behave.",
    "The Phase 1 checkpoints were selected on select clips, so every level here is optimistic.",
    "Each model's own threshold is chosen once on natural clips and then held fixed, so "
    "intervals leave out its uncertainty.",
    "Each shuffle condition has one donor draw, and donors cross speakers, so intervals "
    "leave out donor uncertainty.",
    "Intervals resample speakers. A speaker may hold one class only: see the speaker counts "
    "per class.",
    "Macro F1 depends on the class balance, and this subset's balance is chosen by design.",
    "The all_clips reading is the decision reading; the view without silent last windows is "
    "a sensitivity check. Other intervals are descriptive, without a multiplicity correction.",
    "H7 (design 5.1): its 3-point rule applies to the point differences in "
    "tone_fake_minus_tone_real.",
)
def experiment_text(version: str) -> str:
    return TREATED_EXPERIMENT if version == PROBES_V3_VERSION else EXPERIMENT


def notes_for(version: str) -> tuple[str, ...]:
    """E0's notes; the later models were not selected in Phase 1."""

    if version != PROBES_V3_VERSION:
        return NOTES
    return tuple(
        TREATED_SELECTION_NOTE if note.startswith("The Phase 1 checkpoints") else note
        for note in NOTES
    )


H2_CONTRASTS = (
    ("trim-30_minus_edges_left_out", "trim-30", "edges_left_out"),
    ("edges_left_out_minus_natural", "edges_left_out", "natural"),
    ("shuffle-control_minus_natural", "shuffle-control", "natural"),
)


def _hardware(threads: int | None) -> dict[str, Any]:
    import platform
    import sys

    model = platform.processor() or platform.machine()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("model name"):
                model = line.split(":", 1)[1].strip()
                break
    # Preflight passes no thread count and must not read torch.
    torch = None if threads is None else sys.modules.get("torch")
    return {
        "cpu_model": model,
        "cpu_count": os.cpu_count(),
        "torch_threads": threads if torch is None else torch.get_num_threads(),
    }


def _edit_counts(stored: StoredRun) -> dict[str, Any]:
    group_of = dict(zip(stored.ids, stored.groups, strict=True))
    out: dict[str, Any] = {}
    for condition, edits in stored.edits.items():
        per_group: dict[str, dict[str, int]] = {}
        for clip_id, how in edits.items():
            counts = per_group.setdefault(
                group_of[clip_id], {k: 0 for k in (EDITED, *SKIP_REASONS)}
            )
            if how in counts:
                counts[how] += 1
        out[condition] = dict(sorted(per_group.items()))
    return out


def model_statistics(stored: StoredRun, model: str, settings: ProbeSettings) -> dict[str, Any]:
    """One model's part of the report, from the stored scores alone."""

    import numpy as np

    from voice_detector import silence_stats as st

    clips = st.Clips(stored.ids, stored.groups, stored.speakers)
    boot = st.Resampler(
        st.Bootstrap(settings.n_resamples, settings.bootstrap_seed, settings.confidence_level)
    )
    bundle = stored.run["bundles"][model]
    natural = stored.scores["natural"][model]
    own = st.own_threshold(clips, natural, settings.target_fpr)
    frozen = float(bundle["frozen_threshold"])
    left_out = stored.left_out[model]
    series = {
        **{c: stored.scores[c][model] for c in settings.conditions},
        "edges_left_out": left_out,
    }

    def view(chosen: Any) -> dict[str, Any]:
        reliance = st.every_group(
            chosen, st.paired_difference, series["shuffle-test"], series["shuffle-control"], boot
        )
        return {
            "conditions": {
                condition: st.by_group_metrics(
                    chosen, series[condition], natural, own=own, frozen=frozen, boot=boot
                )
                for condition in settings.conditions
            },
            "tone_fake_minus_tone_real": st.every_group(
                chosen,
                st.tone_contrast,
                series["tone-fake"],
                series["tone-real"],
                threshold=own,
                boot=boot,
            ),
            "reliance": reliance,
            "reading": None if stored.run["smoke"] else st.reading(reliance, settings.readings),
            "h2": {
                name: st.every_group(chosen, st.paired_difference, series[a], series[b], boot)
                for name, a, b in H2_CONTRASTS
            },
        }

    def without_edges(group: Any) -> dict[str, Any]:
        values = st.scores_of(group, left_out)
        kept = np.isfinite(values)
        eer = st.eer(values[kept], group.is_spoof[kept]) if kept.any() else float("nan")
        return {"eer": st.finite(eer), "n_clips_excluded": int((~kept).sum())}

    everything = view(clips)
    without = clips.where(~np.array(stored.silent_last_window, dtype=bool))
    return {
        "family": bundle["family"],
        "seed": bundle["seed"],
        "frozen_threshold": frozen,
        "own_5pct_point": {
            "threshold": own,
            "chosen_on": "natural",
            "target_fpr": settings.target_fpr,
        },
        "conditions": everything.pop("conditions"),
        "column_split": {
            "column_means": st.column_means(clips, stored.column_means[model]),
            "edges_left_out": st.every_group(clips, without_edges),
        },
        "tone_fake_minus_tone_real": everything.pop("tone_fake_minus_tone_real"),
        "all_clips": everything,
        "without_silent_last_window": {"n_clips": len(without.ids), **view(without)},
    }


def build_report(
    stored: StoredRun,
    settings: ProbeSettings,
    *,
    report_commit: str,
    rerun_history: Sequence[Mapping[str, Any]],
    report_history: Sequence[Mapping[str, Any]],
    attempt_records_found: bool,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """The report of a stored run.

    ``rerun_history`` lists every other scoring attempt, earlier or later;
    ``report_history`` the reports a rebuild replaced or explained.
    """

    from voice_detector.runtime import scoring_library_versions

    say = progress or (lambda message: None)
    run = stored.run
    groups: dict[str, dict[str, Any]] = {}
    for group, speaker, silent in zip(
        stored.groups, stored.speakers, stored.silent_last_window, strict=True
    ):
        entry = groups.setdefault(group, {"n_clips": 0, "speakers": set(), "n_slw": 0})
        entry["n_clips"] += 1
        entry["speakers"].add(speaker)
        entry["n_slw"] += int(silent)
    subset = {
        "sha256": run["subset_sha256"],
        "all_spoof": run["all_spoof"],
        "max_clips_per_group": run["max_clips_per_group"],
        "groups": {
            g: {
                "n_clips": e["n_clips"],
                "n_speakers": len(e["speakers"]),
                "n_silent_last_window": e["n_slw"],
            }
            for g, e in sorted(groups.items())
        },
    }
    models = {}
    for model in run["models"]:
        say(f"statistics: {model}")
        models[model] = model_statistics(stored, model, settings)
    return {
        "schema_version": REPORT_VERSION,
        "status": "smoke" if run["smoke"] else "complete",
        "issue": 84,
        "experiment": experiment_text(settings.version),
        "provenance": {
            "run_id": run["run_id"],
            "started_at": run["started_at"],
            "rerun_reason": run["rerun_reason"],
            "attempt_records_found": attempt_records_found,
            "git_commit": run["git_commit"],
            "report_git_commit": report_commit,
            "tracked_files_clean": run["tracked_files_clean"],
            "code_state_after_scoring": run["code_state_after_scoring"],
            "package_version": run["package_version"],
            "settings_sha256": run["settings_sha256"],
            "bundle_hashes": {m: b["bundle_hash"] for m, b in run["bundles"].items()},
            "seeds": run["seeds"],
            "library_versions": run["library_versions"],
            "report_library_versions": scoring_library_versions(),
            "hardware": run["hardware"],
            "seconds_per_condition": run["seconds_per_condition"],
            "store_sha256": stored.sha256,
            "donor_sha256": run["donor_sha256"],
        },
        "rerun_history": list(rerun_history),
        "report_history": list(report_history),
        "subset": subset,
        "room_tone": {"pools": run["room_tone"], "note": ROOM_TONE_NOTE},
        "gate": run["gate"],
        "edits": _edit_counts(stored),
        "models": models,
        "notes": [
            *notes_for(settings.version),
            *([SMOKE_NOTE] if run["smoke"] else []),
            *([CODE_CHANGED_NOTE] if _code_changed(run) else []),
            *([] if attempt_records_found else [NO_RECORDS_NOTE]),
        ],
    }


def write_report(
    report: Mapping[str, Any], *, report_path: Path, hostname: str | None = None
) -> str:
    """Scan the text for private content, then write it atomically; return its hash.

    ``hostname`` is the host that scored, checked besides this one.
    """

    text = canonical_json(report)
    found = _private(text, hostname)
    if found:
        raise ProbeRefused("private_content_in_report", kinds=found)
    atomic_write(report_path, text)
    return hashlib.sha256(text.encode()).hexdigest()


def _replacement(reason: str, report: EarlierReport | None) -> dict[str, Any]:
    """A ``report_history`` entry: why, and the report replaced, if there was one."""

    return {
        "reason": reason,
        "previous_run_id": None if report is None else report.run_id,
        "previous_report_sha256": None if report is None else report.sha256,
        "previous_report_commit": None if report is None else report.commit,
    }


def replaced_reports(
    report_path: Path, run: Mapping[str, Any], reason: str | None
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """``(report_history, the runs the report there records)`` for a rebuild.

    No reason is needed when there is no report, or when the report there is the
    very file the run found when it started. Any other is replaced only with a
    reason. A reason is always recorded, and earlier entries are always kept.
    """

    report = read_report(report_path)
    replaced = run["replaced_report"]
    expected = report is None or (replaced is not None and replaced["sha256"] == report.sha256)
    if not expected and not reason:
        raise ProbeRefused(
            "report_exists",
            report=str(report_path),
            hint="pass --rerun-reason to replace it; --stage report scores nothing",
        )
    history = [] if report is None else list(report.report_history)
    if reason:
        history.append(_replacement(reason, report))
    return history, [] if report is None else report.trail


def check_run_text(
    run: Mapping[str, Any],
    rerun_history: Sequence[Mapping[str, Any]],
    report_history: Sequence[Mapping[str, Any]],
) -> None:
    """Scan what the report will hold, apart from its numbers, before statistics.

    A rebuild can run on another host than the one preflight checked.
    """

    fixed = [
        *NOTES,
        TREATED_SELECTION_NOTE,
        TREATED_EXPERIMENT,
        SMOKE_NOTE,
        CODE_CHANGED_NOTE,
        NO_RECORDS_NOTE,
        ROOM_TONE_NOTE,
    ]
    parts = (
        (
            "a word a report can hold matches: build it on a host with another name",
            {"words": REPORT_WORDS.split(), "notes": fixed},
        ),
        (
            "run.json in the store holds it",
            {key: value for key, value in run.items() if key != "hostname"},
        ),
        (
            "an earlier record or report holds it: edit that text in the record named by "
            "its run ID, and keep the file",
            {"rerun_history": list(rerun_history), "report_history": list(report_history)},
        ),
    )
    for hint, part in parts:
        found = _private(canonical_json(part), run["hostname"])
        if found:
            raise ProbeRefused("private_content_in_report", kinds=found, hint=hint)


def _publish(
    stored: StoredRun,
    settings: ProbeSettings,
    *,
    report_path: Path,
    out_dir: Path,
    report_commit: str,
    report_history: Sequence[Mapping[str, Any]],
    displaced: Sequence[Mapping[str, Any]],
    progress: Callable[[str], None] | None,
) -> dict[str, Any]:
    history, found = report_rerun_history(out_dir, stored.run, displaced)
    check_run_text(stored.run, history, report_history)
    report = build_report(
        stored,
        settings,
        report_commit=report_commit,
        rerun_history=history,
        report_history=report_history,
        attempt_records_found=found,
        progress=progress,
    )
    digest = write_report(report, report_path=report_path, hostname=stored.run["hostname"])
    return {
        "status": report["status"],
        "report": str(report_path),
        "report_sha256": digest,
        "store_sha256": stored.sha256,
        "readings": {
            m: None if stored.run["smoke"] else entry["all_clips"]["reading"]["reading"]
            for m, entry in report["models"].items()
        },
    }


# ---------------------------------------------------------------------------
# The command's three forms: score and report, report only, check only
# ---------------------------------------------------------------------------


def _code_changed(run: Mapping[str, Any]) -> bool:
    after = run["code_state_after_scoring"]
    return after is not None and (after["commit"] != run["git_commit"] or not after["clean"])


def run_probe_dev(
    inputs: ProbeInputs,
    *,
    preflight_fn: Callable[[ProbeInputs], Preflight] | None = None,
    progress: Callable[[str], None] | None = None,
    **run_kwargs: Any,
) -> dict[str, Any]:
    """The whole command: checks, scoring, then the report from the stored run."""

    # Imported before scoring: a module that fails to import must not cost a run,
    # and one that changes meanwhile must not be read half way.
    from voice_detector import silence_stats  # noqa: F401

    say = progress or (lambda message: None)
    pre = (preflight_fn or preflight)(inputs)
    run_probes(pre, progress=progress, **run_kwargs)
    # Said before the statistics, so that any failure after this is not rescored.
    say("scores saved in --out-dir; if the report fails, build it with --stage report")
    try:
        stored = load_store(pre.out_dir)
        if _code_changed(stored.run):
            raise ProbeRefused(
                "code_changed_during_run",
                scored_at=pre.commit,
                now=stored.run["code_state_after_scoring"]["commit"],
            )
        # A report there is replaced without asking for a reason after scoring. One
        # that the run did not find when it started is recorded as replaced.
        there = read_report(pre.report_path)
        report_history = [] if there is None else list(there.report_history)
        found_at_start = stored.run["replaced_report"] or {}
        if there is not None and there.sha256 != found_at_start.get("sha256"):
            report_history.append(_replacement("written while the run scored", there))
        return _publish(
            stored,
            pre.settings,
            report_path=pre.report_path,
            out_dir=pre.out_dir,
            report_commit=pre.commit,
            report_history=report_history,
            displaced=[] if there is None else there.trail,
            progress=progress,
        )
    except ProbeRefused as refusal:
        refusal.details["scores_saved"] = "build the report with --stage report once this is fixed"
        raise


@dataclass(frozen=True)
class ReportInputs:
    """What ``--stage report`` reads: the settings and a finished store."""

    probes_path: Path
    out_dir: Path
    report_path: Path
    rerun_reason: str | None = None


def rebuild_report(
    inputs: ReportInputs,
    *,
    code_state: Callable[[], Any] | None = None,
    is_tracked: Callable[[Path, Path | None], bool] | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Build the report of a stored run again: no bundle, manifest or audio is read.

    Nothing is scored, so this is not a rerun. It refuses a store that is not
    complete or has changed, a run its gate refused, and other settings than
    the ones the run used.
    """

    from voice_detector.eval_scoring import parity_passed

    out_dir, report_path = check_output_paths(inputs.out_dir, inputs.report_path)
    if code_state is None:
        from voice_detector.manifest import code_state as code_state_fn

        code_state = code_state_fn
    state = code_state()
    require_clean_tree(state)
    root = None if state.root is None else Path(state.root)
    if not (is_tracked or _is_tracked)(Path(inputs.probes_path), root):
        raise ProbeRefused(
            "settings_not_tracked",
            file=Path(inputs.probes_path).name,
            hint="pass the committed files under configs/silence/",
        )
    stored = load_store(out_dir)
    run = stored.run
    if not run["smoke"] and not parity_passed(run["gate"]):
        raise ProbeRefused("parity_failed", hint="the stored run's gate did not pass")
    settings = load_probe_settings(inputs.probes_path, sample_rate_hz=run["sample_rate_hz"])
    if settings.treatment is not None:
        if not (is_tracked or _is_tracked)(settings.treatment_path, root):
            raise ProbeRefused(
                "settings_not_tracked",
                file=settings.treatment_path.name,
                hint="pass the committed files under configs/silence/",
            )
        if settings.treatment_sha256 != run["settings_sha256"].get("edge_policy"):
            raise ProbeRefused(
                "settings_changed",
                scored_with=run["settings_sha256"].get("edge_policy"),
                now=settings.treatment_sha256,
                hint="build the report with the edge_policy.yaml the run used",
            )
    if settings.sha256 != run["probes_sha256"]:
        raise ProbeRefused(
            "settings_changed",
            scored_with=run["probes_sha256"],
            now=settings.sha256,
            hint="build the report with the probes.yaml the run used",
        )
    report_history, displaced = replaced_reports(report_path, run, inputs.rerun_reason)
    check_history_private(inputs.rerun_reason, report_history, hostname=run["hostname"])
    check_writable(out_dir, report_path)
    return _publish(
        stored,
        settings,
        report_path=report_path,
        out_dir=out_dir,
        report_commit=str(state.commit),
        report_history=report_history,
        displaced=displaced,
        progress=progress,
    )


def verify_checksum(row: Mapping[str, Any]) -> None:
    """Refuse a file whose bytes are not the manifest's; decodes nothing."""

    from voice_detector.manifest import resolve_local_path

    try:
        digest = _sha256(resolve_local_path(str(row["local_path"])))
    except OSError as exc:
        raise ProbeRefused(
            "audio_unreadable", clip_id=str(row["clip_id"]), detail=type(exc).__name__
        ) from exc
    if digest != row["checksum_sha256"]:
        raise ProbeRefused("audio_checksum_mismatch", clip_id=str(row["clip_id"]))


def check_probe_dev(
    inputs: ProbeInputs,
    *,
    preflight_fn: Callable[[ProbeInputs], Preflight] | None = None,
    load_scorer: Callable[[CheckedBundle], Any] = load_pinned_scorer,
    verify: Callable[[Mapping[str, Any]], None] = verify_checksum,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """``--check``: everything a run depends on, verified without scoring or writing.

    The preflight, then every scorer's load, then the checksum of every file a
    run can decode: the slowest step last.
    """

    say = progress or (lambda message: None)
    pre = (preflight_fn or preflight)(inputs)
    _, subset, _ = plan_subset(pre.select, pre.settings, pre.inputs)
    _geometry(pre.bundles)
    _load_scorers(pre.bundles, load_scorer)
    rows = [*pre.select, *(row for pool in pre.pool_rows.values() for row in pool)]
    for i, row in enumerate(rows):
        verify(row)
        if (i + 1) % 5000 == 0:
            say(f"checksums: {i + 1}/{len(rows)} files")
    return {
        "status": "check_ok",
        "models": [b.pin.name for b in pre.bundles],
        "n_select": len(pre.select),
        "n_subset": len(subset),
        "subset_sha256": subset_hash(subset),
        "n_files_verified": len(rows),
    }
