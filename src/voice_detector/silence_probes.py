"""``probe-dev``: E0 of the silence-robust programme, on development ``select`` only (#84).

E0 measures how much the frozen Phase 1 CNNs rely on edge silence, without
training anything. It edits ``select`` clips (swaps edges between clips, trims,
swaps room tone), scores them through the normal CNN scoring path and writes:

- per-clip scores to a store in a folder git ignores (never committed);
- an aggregate report with no clip or speaker IDs.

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
import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from voice_detector.edge_policy import (
    ANALYSIS_KEYS,
    EdgeSettings,
    ProbeSettingsVersionError,
    load_edge_settings,
)

PINS_VERSION = "silence-bundle-pins-v1"
STORE_VERSION = "silence-probe-store-v1"
REPORT_VERSION = "silence-probe-report-v1"

# The conditions WP3a implements, in the order they run. ``treated`` is WP3b's.
CONDITIONS = (
    "natural",
    "shuffle-control",
    "shuffle-test",
    "trim-30",
    "trim-20",
    "trim-40",
    "tone-real",
    "tone-fake",
    "add-1s",
)
TRIM_CONDITIONS = ("trim-30", "trim-20", "trim-40")
# The trim the published silence_trim diagnostic used; it must equal the frozen rule.
FROZEN_TRIM = "trim-30"
PIN_STAGES = ("phase1",)
PIN_FAMILIES = ("clean", "augmented")

STORE_DIR_NAME = "store"
STORE_META_NAME = "store.json"
PARITY_NAME = "parity.json"
UNFINISHED_NAME = "unfinished_run.json"


class ProbeRefused(ValueError):
    """A guard stopped the run. ``reason`` and ``details`` explain it as data."""

    def __init__(self, reason: str, **details: Any) -> None:
        super().__init__(f"{reason}: {details}")
        self.reason = reason
        self.details = details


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
    if unknown := [c for c in conditions if c not in CONDITIONS]:
        raise ProbeRefused("unknown_condition", unknown=unknown, known=list(CONDITIONS))
    if missing := [c for c in CONDITIONS if c not in conditions]:
        raise _invalid(f"conditions must declare every E0 condition; missing {missing}")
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

    return ProbeSettings(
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

    WP4 adds arm and checkpoint fields; until then a pin has exactly these.
    """

    name: str
    bundle_hash: str
    stage: str
    family: str
    seed: int


_PIN_KEYS = ("bundle_hash", "stage", "family", "seed")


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
        if not isinstance(entry, dict) or set(entry) != set(_PIN_KEYS):
            raise ProbeRefused(
                "bundle_pins_invalid", pin=str(name), detail=f"needs exactly {list(_PIN_KEYS)}"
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
        pins[str(name)] = BundlePin(
            str(name), digest, entry["stage"], entry["family"], entry["seed"]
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


def rerun_history(out_dir: Path, report_path: Path, reason: str | None) -> list[dict[str, Any]]:
    """Refuse to run again without a reason; chain the reasons (``_rerun_history``)."""

    from voice_detector.exploration import ExplorationRefused, _rerun_history

    try:
        return _rerun_history(
            report_path,
            Path(out_dir) / STORE_META_NAME,
            Path(out_dir) / UNFINISHED_NAME,
            reason,
        )
    except ExplorationRefused as refusal:
        raise ProbeRefused(refusal.reason, **refusal.details) from refusal


# ---------------------------------------------------------------------------
# Bundles
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CheckedBundle:
    """A bundle that passed every check that needs no deserialisation."""

    path: Path
    pin: BundlePin
    descriptor: Any  # eval_scoring.BundleDescriptor


def check_bundles(
    bundle_dirs: Sequence[Path],
    pins: Mapping[str, BundlePin],
    *,
    reservation: Mapping[str, Any],
    reservation_sha256: str,
    study_config: Mapping[str, Any],
) -> list[CheckedBundle]:
    """Check each bundle from its hash and JSON run record only, before any torch load."""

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
        try:
            check_mel_matches_study(descriptor, study_config)
        except ScoringPreflightError as exc:
            raise ProbeRefused("mel_mismatch", bundle=name, detail=str(exc)) from exc
        try:
            check_bundle_files(descriptor, bundle_dir)
        except ScoringPreflightError as exc:
            raise ProbeRefused("bundle_invalid", bundle=name, detail=str(exc)) from exc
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
        metrics = descriptor.run_record.get("dev_select_metrics")
        if not isinstance(metrics, Mapping) or not metrics:
            raise ProbeRefused("no_select_metrics", bundle=name)
        # check_bundle_provenance returns early for a pinned bundle without
        # provenance, before its own count check: so check the counts here.
        expected = _role_counts(reservation, "select")
        got = (metrics.get("n_bonafide"), metrics.get("n_spoof"))
        if got != expected:
            raise ProbeRefused(
                "select_counts_mismatch",
                bundle=name,
                recorded=list(got),
                reservation=list(expected),
            )
        checked.append(CheckedBundle(bundle_dir, pin, descriptor))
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


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def preflight(
    inputs: ProbeInputs,
    *,
    code_state: Callable[[], Any] | None = None,
    path_exists: Callable[[str], bool] | None = None,
) -> Preflight:
    """Every check that needs no audio, in the order the cheapest fail first.

    ``code_state`` and ``path_exists`` are replaceable for tests; by default they
    are git's view of the tracked files and the manifest's file resolver.
    """

    import yaml

    from voice_detector.eval_scoring import (
        ParityTolerances,
        ScoringPreflightError,
        check_reservation_coverage,
        validate_scoring_rows,
    )
    from voice_detector.evaluation import load_evaluation_spec
    from voice_detector.manifest import read_manifest_sqlite
    from voice_detector.reservation import parse_frozen_record, verify_frozen_reservation

    if inputs.max_clips is not None and inputs.max_clips < 1:
        raise ProbeRefused("invalid_max_clips", max_clips=inputs.max_clips)
    out_dir, report_path = check_output_paths(inputs.out_dir, inputs.report_path)
    history = rerun_history(out_dir, report_path, inputs.rerun_reason)

    if code_state is None:
        from voice_detector.manifest import code_state as code_state_fn

        code_state = code_state_fn
    state = code_state()
    if state.changed is None or state.changed:
        raise ProbeRefused(
            "tracked_files_changed",
            changed=list(state.changed) if state.changed is not None else "git cannot say",
            hint="E0 records the commit it ran on; commit or discard tracked changes first",
        )

    study = yaml.safe_load(Path(inputs.study_config_path).read_text(encoding="utf-8")) or {}
    sample_rate = int(study.get("mel", {}).get("sample_rate_hz", 0))
    settings = load_probe_settings(inputs.probes_path, sample_rate_hz=sample_rate)
    trim_rule = check_trim_rule(settings, inputs.robustness_spec_path)
    try:
        tolerances = ParityTolerances.from_spec(
            load_evaluation_spec(Path(inputs.evaluation_protocol_path))
        )
    except (ScoringPreflightError, ValueError, OSError) as exc:
        raise ProbeRefused("parity_tolerances_invalid", detail=str(exc)) from exc
    pins = load_bundle_pins(inputs.pins_path)

    reservation_path = Path(inputs.reservation_path)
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
    reservation_sha256 = hashlib.sha256(reservation_bytes).hexdigest()

    bundles = check_bundles(
        inputs.bundle_dirs,
        pins,
        reservation=reservation,
        reservation_sha256=reservation_sha256,
        study_config=study,
    )

    catalog = Path(inputs.manifest_dir) / "manifest.sqlite"
    if not catalog.is_file():
        raise ProbeRefused("catalog_not_found", hint="rebuild the manifest with build-manifest")
    rows, _ = read_manifest_sqlite(catalog)
    try:
        verify_frozen_reservation(rows, reservation)
    except ValueError as exc:
        raise ProbeRefused("reservation_mismatch", detail=str(exc)) from exc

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


def canonical_json(value: Any) -> str:
    return json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
