"""Edge-silence edits for the development probes of silence reliance (#84).

The *edges* of a clip are the leading and trailing stretches the cut rule removes;
the *core* is what stays, pauses inside the speech included. The edits here put
other material at the edges of the same core: another clip's edges, or room tone
from a pool of train-partition audio. Each junction crossfades over the first or
last few milliseconds of the core; the rest of it is not changed. Scoring the
edited clips is not done here.

Every random choice comes from :func:`clip_rng`, so results do not depend on the
order clips are processed in, and every model sees the same edited audio.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from voice_detector.augmentation import derive_clip_seed

PROBES_VERSION = "silence-probes-v2"  # also part of every pool digest: do not change
# v2's keys plus ``edge_policy``: the probes of the E1 and E2 models.
PROBES_V3_VERSION = "silence-probes-v3"
# The training treatment (I2'', design 4.2). Any change to the rule changes this name.
EDGE_POLICY_VERSION = "edge-policy-v1"
# Versions this loader knows and refuses, with what to do instead.
LEGACY_VERSIONS = {
    "silence-probes-v1": "v1 predates probe-dev; rewrite the file as silence-probes-v2 "
    "(configs/silence/probes.yaml shows every key)",
}
LABELS = ("bonafide", "spoof")
_EDGE_KEYS = (
    "version",
    "declared_on",
    "sample_rate_hz",
    "seed",
    "cut",
    "pool",
    "crossfade_seconds",
    "add_seconds",
)
# Top-level sections that ``voice_detector.silence_probes`` reads and validates.
# This module only requires that they are there, so no key goes unchecked.
ANALYSIS_KEYS = (
    "conditions",
    "subset",
    "donors",
    "trims",
    "column_split",
    "silent_last_window",
    "operating_point",
    "bootstrap",
    "readings",
)


class CutSettings(Protocol):
    """What the cut and the room-tone pool read from a settings object."""

    sample_rate_hz: int
    top_db: float
    frame_length: int
    hop_length: int
    min_core_seconds: float
    min_segment_seconds: float
    crossfade_seconds: float

    def samples(self, seconds: float) -> int: ...


class ProbeSettingsVersionError(ValueError):
    """The settings file has another schema version; ``hint`` says what to do."""

    def __init__(self, found: Any) -> None:
        self.found = found
        self.hint = LEGACY_VERSIONS.get(str(found), f"the version must be {PROBES_VERSION}")
        super().__init__(
            f"probe settings version is {found!r}, not {PROBES_VERSION}: {self.hint}"
        )


@dataclass(frozen=True)
class EdgeSettings:
    """Settings of a probe settings file (``configs/silence/``) at one sample rate."""

    sample_rate_hz: int
    seed: int
    top_db: float
    frame_length: int
    hop_length: int
    min_core_seconds: float
    min_segment_seconds: float
    crossfade_seconds: float
    add_seconds: float

    def __post_init__(self) -> None:
        for name in ("sample_rate_hz", "top_db", "frame_length", "hop_length"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        for name in ("min_core_seconds", "crossfade_seconds", "add_seconds"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        # A looped segment grows by its length less one crossfade each time.
        if self.min_segment_seconds <= 2 * self.crossfade_seconds:
            raise ValueError("min_segment_seconds must be more than twice crossfade_seconds")

    def samples(self, seconds: float) -> int:
        return int(round(seconds * self.sample_rate_hz))


def load_edge_settings(path: Path, *, sample_rate_hz: int) -> EdgeSettings:
    """Read the probe settings; refuse a missing, unknown or wrongly typed value.

    ``sample_rate_hz`` is the rate the waveforms were decoded at. The frame sizes
    are in samples, so a rate other than the declared one is refused.
    """

    # A YAML loader that refuses a repeated key instead of keeping the last one.
    from voice_detector.evaluation import load_evaluation_spec

    raw = load_evaluation_spec(Path(path))
    # The version first, so an old file gets the version error and not a key list.
    if not isinstance(raw, dict):
        raise ValueError("probe settings must be a mapping")
    if raw.get("version") not in (PROBES_VERSION, PROBES_V3_VERSION):
        raise ProbeSettingsVersionError(raw.get("version"))
    extra = ("edge_policy",) if raw["version"] == PROBES_V3_VERSION else ()
    top = _section(raw, "probe settings", _EDGE_KEYS + ANALYSIS_KEYS + extra)
    if _integer(top, "sample_rate_hz") != sample_rate_hz:
        raise ValueError(
            f"probe settings are for {top['sample_rate_hz']} Hz, not {sample_rate_hz} Hz"
        )
    cut = _section(top["cut"], "cut", ("top_db", "frame_length", "hop_length", "min_core_seconds"))
    pool = _section(top["pool"], "pool", ("min_segment_seconds",))
    return EdgeSettings(
        sample_rate_hz=sample_rate_hz,
        seed=_integer(top, "seed"),
        top_db=_number(cut, "top_db"),
        frame_length=_integer(cut, "frame_length"),
        hop_length=_integer(cut, "hop_length"),
        min_core_seconds=_number(cut, "min_core_seconds"),
        min_segment_seconds=_number(pool, "min_segment_seconds"),
        crossfade_seconds=_number(top, "crossfade_seconds"),
        add_seconds=_number(top, "add_seconds"),
    )


def _section(value: Any, name: str, keys: tuple[str, ...]) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != set(keys):
        raise ValueError(f"{name} needs exactly these keys: {', '.join(keys)}")
    return value


def _number(section: Mapping[str, Any], key: str) -> float:
    value = section[key]
    if isinstance(value, bool) or not isinstance(value, int | float) or not np.isfinite(value):
        raise ValueError(f"{key} must be a number")
    return float(value)


def _integer(section: Mapping[str, Any], key: str) -> int:
    value = section[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{key} must be an integer")
    return value


def clip_rng(settings: EdgeSettings, condition: str, clip_id: str) -> np.random.Generator:
    """The generator for one clip under one condition. It takes no label."""

    return np.random.default_rng(derive_clip_seed(f"{condition}|{clip_id}", settings.seed))


# ---------------------------------------------------------------------------
# Cut and join
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Cut:
    """A clip split into its two edges and its core. ``usable`` is False for a short core."""

    lead: np.ndarray
    core: np.ndarray
    trail: np.ndarray
    usable: bool


def cut_edges(waveform: np.ndarray, settings: CutSettings) -> Cut:
    """Split a mono clip with the energy rule, relative to its own loudest frame.

    Audio with no frame ``top_db`` below the loudest, all zeros included, has no edges.
    """

    import librosa

    _require_clip(waveform)
    _, (start, end) = librosa.effects.trim(
        waveform,
        top_db=settings.top_db,
        frame_length=settings.frame_length,
        hop_length=settings.hop_length,
    )
    core = waveform[start:end]
    return Cut(
        lead=waveform[:start],
        core=core,
        trail=waveform[end:],
        usable=core.size >= settings.samples(settings.min_core_seconds),
    )


def _require_clip(waveform: np.ndarray) -> None:
    if waveform.ndim != 1 or waveform.size == 0:
        raise ValueError("a clip must be a non-empty one-dimensional waveform")
    if not np.all(np.isfinite(waveform)):
        raise ValueError("a clip holds samples that are not finite")


def join(parts: Sequence[np.ndarray], fade: int) -> np.ndarray:
    """Concatenate with equal-power crossfades of ``fade`` samples.

    Each junction shortens the result by the overlap, which is less than ``fade``
    only where a side is shorter than that. Empty parts add no junction.
    """

    out = np.zeros(0, dtype=np.float32)
    for part in parts:
        overlap = min(fade, out.size, part.size)
        if overlap:
            ramp = (np.arange(overlap, dtype=np.float32) + 0.5) / overlap * (np.pi / 2)
            mixed = out[-overlap:] * np.cos(ramp) + part[:overlap] * np.sin(ramp)
            out = np.concatenate([out[:-overlap], mixed, part[overlap:]])
        else:
            out = np.concatenate([out, part])
    return out.astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# Room tone
# ---------------------------------------------------------------------------


class RoomTonePool:
    """Non-speech segments to fill edges with, at the level they were recorded."""

    def __init__(
        self,
        segments: Sequence[np.ndarray],
        *,
        sha256: str,
        fade: int,
        provenance: Mapping[str, Any] | None = None,
    ) -> None:
        if not segments:
            raise ValueError("the room-tone pool is empty")
        if min(segment.size for segment in segments) <= 2 * fade:
            raise ValueError("every pool segment must be longer than two crossfades")
        self._segments = tuple(segments)
        self._fade = fade
        self.sha256 = sha256
        # What the pool was cut from, as counts and lengths only (no clip IDs).
        self.provenance = dict(provenance or {})

    def __len__(self) -> int:
        return len(self._segments)

    def tone(self, n_samples: int, rng: np.random.Generator) -> np.ndarray:
        """``n_samples`` from one segment: a random stretch of it, or the segment looped."""

        return self.draw(n_samples, rng)[0]

    def draw(self, n_samples: int, rng: np.random.Generator) -> tuple[np.ndarray, int, int]:
        """:meth:`tone`, with the segment's length and how often it was looped."""

        segment = self._segments[rng.integers(len(self._segments))]
        if segment.size >= n_samples:
            start = rng.integers(segment.size - n_samples + 1)
            return segment[start : start + n_samples].copy(), segment.size, 0
        out = segment
        loops = 0
        while out.size < n_samples:
            out = join([out, segment], self._fade)
            loops += 1
        return out[:n_samples].copy(), segment.size, loops


def build_room_tone_pool(
    rows: Iterable[Mapping[str, Any]],
    load: Callable[[Mapping[str, Any]], np.ndarray],
    *,
    label: str,
    settings: CutSettings,
) -> RoomTonePool:
    """Cut the pool from the edges of train clips of one label.

    Every row is checked before any audio is decoded: a row outside the train
    partition, or of the other label, refuses the whole pool. Exact zeros at the
    ends of an edge are dropped, being padding and not room tone.
    """

    if label not in LABELS:
        raise ValueError(f"label must be one of {LABELS}")
    ordered = sorted(rows, key=lambda row: str(row["clip_id"]))
    for row in ordered:
        if row["official_split"] != "train":
            raise ValueError("room tone comes from the train partition only")
        if row["label"] != label:
            raise ValueError(f"this pool takes {label} clips only")
    _require_unique(ordered)

    minimum = settings.samples(settings.min_segment_seconds)
    digest = hashlib.sha256(
        f"{PROBES_VERSION}|{label}|{settings.sample_rate_hz}|{settings.top_db}|"
        f"{settings.frame_length}|{settings.hop_length}|{settings.min_core_seconds}|"
        f"{settings.min_segment_seconds}".encode()
    )
    segments: list[np.ndarray] = []
    sources: list[tuple[str, str]] = []
    for row in ordered:
        try:
            cut = cut_edges(load(row), settings)
        except Exception as exc:
            raise ValueError(f"clip {row['clip_id']}: {exc}") from exc
        if not cut.usable:
            continue
        for side, edge in (("lead", cut.lead), ("trail", cut.trail)):
            sounding = np.flatnonzero(edge)
            if sounding.size == 0:
                continue
            # A copy, so the pool does not keep every decoded clip alive.
            segment = np.array(edge[sounding[0] : sounding[-1] + 1], dtype=np.float32)
            if segment.size < minimum:
                continue
            digest.update(f"|{row['clip_id']}|{side}|{segment.size}|".encode())
            digest.update(segment.astype("<f4").tobytes())
            segments.append(segment)
            sources.append((str(row.get("attack_id") or "bonafide"), side))
    return RoomTonePool(
        segments,
        sha256=digest.hexdigest(),
        fade=settings.samples(settings.crossfade_seconds),
        provenance=_pool_provenance(label, segments, sources, settings.sample_rate_hz),
    )


def _pool_provenance(
    label: str,
    segments: Sequence[np.ndarray],
    sources: Sequence[tuple[str, str]],
    sample_rate_hz: int,
) -> dict[str, Any]:
    """Segment counts per attack and side, and segment-length quantiles in seconds."""

    counts: dict[str, dict[str, int]] = {}
    for group, side in sources:
        per_side = counts.setdefault(group, {"lead": 0, "trail": 0})
        per_side[side] += 1
    seconds = np.array([segment.size for segment in segments], dtype=np.float64) / sample_rate_hz
    quantiles = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)
    return {
        "label": label,
        "n_segments": len(segments),
        "segments_per_group_and_side": dict(sorted(counts.items())),
        "segment_seconds_quantiles": {
            f"q{int(q * 100):02d}": round(float(np.quantile(seconds, q)), 4) for q in quantiles
        }
        if seconds.size
        else {},
        "total_seconds": round(float(seconds.sum()), 3),
    }


def _require_unique(rows: Sequence[Mapping[str, Any]]) -> None:
    if len({str(row["clip_id"]) for row in rows}) != len(rows):
        raise ValueError("a clip_id appears twice")


# ---------------------------------------------------------------------------
# Donors
# ---------------------------------------------------------------------------


class DonorIndex:
    """Which development ``select`` clip lends its edges to another.

    ``rows`` are all the clips that may be edited or may donate. ``short_core``
    names those whose :func:`cut_edges` result is not usable: they can still ask
    for a donor, but never are one, because what the cut calls their edges may be
    their speech.
    """

    def __init__(
        self, rows: Iterable[Mapping[str, Any]], *, short_core: Collection[str] = ()
    ) -> None:
        ordered = sorted(rows, key=lambda row: str(row["clip_id"]))
        _require_unique(ordered)
        self._group_of = {str(row["clip_id"]): _group(row) for row in ordered}
        short = {str(clip_id) for clip_id in short_core}
        if unknown := short - set(self._group_of):
            raise ValueError(f"short_core names clips that are not in the rows: {sorted(unknown)}")
        self._groups: dict[str, list[str]] = {group: [] for group in self._group_of.values()}
        self._sides: dict[str, list[str]] = {label: [] for label in LABELS}
        for row in ordered:
            clip_id = str(row["clip_id"])
            if clip_id not in short:
                self._groups[self._group_of[clip_id]].append(clip_id)
                self._sides[row["label"]].append(clip_id)
        if not all(self._sides.values()):
            raise ValueError("donors need both bona fide and spoof clips")
        if min(len(members) for members in self._groups.values()) < 2:
            raise ValueError("every group needs two donors, so no clip is its own donor")

    def same_group(self, clip_id: str, rng: np.random.Generator) -> str:
        """Another clip of the same group: bona fide, or the same attack."""

        return _other(self._groups[self._indexed(clip_id)], clip_id, rng)

    def label_blind(self, clip_id: str, rng: np.random.Generator) -> str:
        """Half the time a bona fide donor, half a spoof one, whatever ``clip_id`` is."""

        self._indexed(clip_id)
        side = self._sides[LABELS[rng.integers(2)]]
        return _other(side, clip_id, rng)

    def _indexed(self, clip_id: str) -> str:
        """The group of an indexed clip; anything else gets no donor."""

        if clip_id not in self._group_of:
            raise ValueError(f"clip {clip_id!r} is not one of the select clips indexed")
        return self._group_of[clip_id]


def _group(row: Mapping[str, Any]) -> str:
    """The donor group of a ``select`` row. Refuses every other partition and role."""

    if row["official_split"] != "development" or row.get("development_role") != "select":
        raise ValueError("probes read the development select role only")
    if row["label"] == "bonafide":
        return "bonafide"
    if row["label"] == "spoof" and row.get("attack_id"):
        return str(row["attack_id"])
    raise ValueError("a row needs label bonafide, or spoof with an attack_id")


def _other(members: Sequence[str], clip_id: str, rng: np.random.Generator) -> str:
    while True:
        donor = members[rng.integers(len(members))]
        if donor != clip_id:
            return donor


# ---------------------------------------------------------------------------
# Edits
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EdgeEdit:
    """An edited clip.

    ``skipped`` says why the clip came back as it was: ``"short_core"`` or
    ``"no_edges"`` (there was nothing to replace). None means it was edited.
    """

    waveform: np.ndarray
    skipped: str | None = None

    @property
    def edited(self) -> bool:
        return self.skipped is None


def swap_edges(recipient: np.ndarray, donor: np.ndarray, settings: EdgeSettings) -> EdgeEdit:
    """``recipient``'s core between ``donor``'s edges (the two shuffle conditions).

    A donor with a short core is refused: see :class:`DonorIndex`.
    """

    own = cut_edges(recipient, settings)
    if not own.usable:
        return EdgeEdit(recipient.copy(), skipped="short_core")
    lent = cut_edges(donor, settings)
    if not lent.usable:
        raise ValueError("the donor's core is too short for it to lend edges")
    if not any(edge.size for edge in (own.lead, own.trail, lent.lead, lent.trail)):
        return EdgeEdit(recipient.copy(), skipped="no_edges")
    fade = settings.samples(settings.crossfade_seconds)
    return EdgeEdit(join([lent.lead, own.core, lent.trail], fade))


def replace_edges_with_tone(
    waveform: np.ndarray,
    pool: RoomTonePool,
    rng: np.random.Generator,
    settings: EdgeSettings,
) -> EdgeEdit:
    """Room tone where the edges were; the clip keeps its length."""

    cut = cut_edges(waveform, settings)
    if not cut.usable:
        return EdgeEdit(waveform.copy(), skipped="short_core")
    if not (cut.lead.size or cut.trail.size):
        return EdgeEdit(waveform.copy(), skipped="no_edges")
    fade = settings.samples(settings.crossfade_seconds)
    # Each tone is longer by what its junction with the core takes away again.
    spare = min(fade, cut.core.size)
    lead, trail = (
        pool.tone(edge.size + spare, rng) if edge.size else edge for edge in (cut.lead, cut.trail)
    )
    return EdgeEdit(join([lead, cut.core, trail], fade))


def add_leading_tone(
    waveform: np.ndarray,
    pool: RoomTonePool,
    rng: np.random.Generator,
    settings: EdgeSettings,
) -> EdgeEdit:
    """``add_seconds`` of room tone before the whole clip, crossfaded into its start."""

    _require_clip(waveform)
    fade = settings.samples(settings.crossfade_seconds)
    tone = pool.tone(settings.samples(settings.add_seconds) + min(fade, waveform.size), rng)
    return EdgeEdit(join([tone, waveform], fade))


# ---------------------------------------------------------------------------
# The training treatment (I2'', design 4.2 steps 1-4)
# ---------------------------------------------------------------------------
#
# Nothing here takes a label, a clip ID or a manifest row: a caller turns the ID
# into a generator first, so the label cannot reach the audio.

_TREATMENT_KEYS = (
    "version",
    "declared_on",
    "sample_rate_hz",
    "cut",
    "pool",
    "crossfade_seconds",
    "window_seconds",
    "max_non_speech_share",
)
SIDES = ("start", "end")


@dataclass(frozen=True)
class TreatmentSettings:
    """Settings of ``configs/silence/edge_policy.yaml``. It holds no seed."""

    sample_rate_hz: int
    top_db: float
    frame_length: int
    hop_length: int
    min_core_seconds: float
    min_segment_seconds: float
    crossfade_seconds: float
    window_seconds: float
    max_non_speech_share: float

    def __post_init__(self) -> None:
        for name in ("sample_rate_hz", "top_db", "frame_length", "hop_length"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        for name in ("min_core_seconds", "crossfade_seconds", "window_seconds"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.min_segment_seconds <= 2 * self.crossfade_seconds:
            raise ValueError("min_segment_seconds must be more than twice crossfade_seconds")
        if not 0 <= self.max_non_speech_share < 1:
            raise ValueError("max_non_speech_share must be from 0 to below 1")
        if self.min_core_seconds >= self.window_seconds:
            raise ValueError("min_core_seconds must be shorter than window_seconds")

    def samples(self, seconds: float) -> int:
        return int(round(seconds * self.sample_rate_hz))

    @property
    def window_samples(self) -> int:
        return self.samples(self.window_seconds)


def load_treatment_settings(path: Path, *, sample_rate_hz: int) -> TreatmentSettings:
    """Read the treatment's rule; refuse a missing, unknown or wrongly typed value."""

    from voice_detector.evaluation import load_evaluation_spec

    raw = load_evaluation_spec(Path(path))
    if not isinstance(raw, dict) or raw.get("version") != EDGE_POLICY_VERSION:
        raise ValueError(f"treatment settings must have version {EDGE_POLICY_VERSION}")
    top = _section(raw, "treatment settings", _TREATMENT_KEYS)
    if _integer(top, "sample_rate_hz") != sample_rate_hz:
        raise ValueError(
            f"treatment settings are for {top['sample_rate_hz']} Hz, not {sample_rate_hz} Hz"
        )
    cut = _section(top["cut"], "cut", ("top_db", "frame_length", "hop_length", "min_core_seconds"))
    pool = _section(top["pool"], "pool", ("min_segment_seconds",))
    return TreatmentSettings(
        sample_rate_hz=sample_rate_hz,
        top_db=_number(cut, "top_db"),
        frame_length=_integer(cut, "frame_length"),
        hop_length=_integer(cut, "hop_length"),
        min_core_seconds=_number(cut, "min_core_seconds"),
        min_segment_seconds=_number(pool, "min_segment_seconds"),
        crossfade_seconds=_number(top, "crossfade_seconds"),
        window_seconds=_number(top, "window_seconds"),
        max_non_speech_share=_number(top, "max_non_speech_share"),
    )


def _seeded(text: str) -> np.random.Generator:
    return np.random.default_rng(int(hashlib.sha256(text.encode()).hexdigest()[:16], 16))


def training_rng(run_seed: int, clip_id: str, epoch: int) -> np.random.Generator:
    """The treatment's generator for one training clip in one epoch, counted from 0."""

    return _seeded(f"{run_seed}|treat|{clip_id}|{epoch}")


def probe_rng(probe_seed: int, clip_id: str, window: int) -> np.random.Generator:
    """The ``treated`` probe's generator for one scoring window. Never a training one."""

    return _seeded(f"{probe_seed}|treated|{clip_id}|{window}")


@dataclass(frozen=True)
class WindowPlan:
    """One window's draws, in samples. ``core_from``/``core_to`` index into the core."""

    share: float
    lead_fraction: float
    side: str
    budget: int
    lead: int
    trail: int
    core_from: int
    core_to: int


def plan_window(
    core_samples: int, rng: np.random.Generator, settings: TreatmentSettings
) -> WindowPlan:
    """Design 4.2 steps 1 to 4. All three draws are made whatever the core's length."""

    length = settings.window_samples
    share = float(rng.uniform(0.0, settings.max_non_speech_share))
    lead_fraction = float(rng.random())
    side = SIDES[int(rng.integers(len(SIDES)))]
    budget = int(round(length * (1 - share)))
    if core_samples < budget:
        filler = min(int(round(core_samples * share / (1 - share))), length - core_samples)
        lead = int(round(lead_fraction * filler))
        return WindowPlan(
            share, lead_fraction, side, budget, lead, filler - lead, 0, core_samples
        )
    filler = length - budget
    if side == "start":
        return WindowPlan(share, lead_fraction, side, budget, filler, 0, 0, budget)
    return WindowPlan(
        share, lead_fraction, side, budget, 0, filler, core_samples - budget, core_samples
    )


def clip_plan(
    waveform: np.ndarray, rng: np.random.Generator, settings: TreatmentSettings
) -> tuple[Cut, WindowPlan | None]:
    """The treatment's cut and, unless the core is too short, its draws."""

    cut = cut_edges(waveform, settings)
    return cut, plan_window(cut.core.size, rng, settings) if cut.usable else None


@dataclass(frozen=True)
class TreatmentRecord:
    """Where everything ended up, in samples.

    ``core_start``/``core_stop`` are positions in the unit, at the middle of each
    crossfade. ``source_start``/``source_stop`` are the kept core in the clip.
    """

    plan: WindowPlan
    source_start: int
    source_stop: int
    unit_samples: int
    core_start: int
    core_stop: int
    tiles: float
    cut_at_edge: bool
    segment_samples: tuple[int, ...]
    segment_loops: tuple[int, ...]


@dataclass(frozen=True)
class Treated:
    """A treated window. All three are None for a short core, which is left to the caller."""

    window: np.ndarray | None
    unit: np.ndarray | None
    record: TreatmentRecord | None

    @property
    def skipped(self) -> str | None:
        return "short_core" if self.window is None else None


def tile_to(unit: np.ndarray, n_samples: int) -> np.ndarray:
    """``unit`` repeated and cut to ``n_samples``: ``cnn_dataset.repeat_pad``, without torch."""

    if unit.size >= n_samples:
        return unit[:n_samples]
    return np.tile(unit, n_samples // unit.size + 1)[:n_samples]


def treat_window(
    waveform: np.ndarray,
    rng: np.random.Generator,
    pool: RoomTonePool,
    settings: TreatmentSettings,
) -> Treated:
    """One training window of ``waveform``. The only entry point of the treatment."""

    cut, plan = clip_plan(waveform, rng, settings)
    if plan is None:
        return Treated(None, None, None)
    piece = cut.core[plan.core_from : plan.core_to]
    fade = settings.samples(settings.crossfade_seconds)
    # Each filler is longer by what its junction with the core takes away again.
    spare = min(fade, piece.size)
    segments: list[int] = []
    loops: list[int] = []
    parts = [piece[:0], piece, piece[:0]]
    for at, wanted in ((0, plan.lead), (2, plan.trail)):
        if wanted:
            parts[at], segment, looped = pool.draw(wanted + spare, rng)
            segments.append(segment)
            loops.append(looped)
    unit = join(parts, fade)
    length = settings.window_samples
    core_start = plan.lead + spare // 2 if plan.lead else 0
    core_stop = plan.lead + piece.size - (spare // 2 if plan.trail else 0)
    if cut.core.size >= plan.budget:
        cut_at_edge = cut.core.size > plan.budget
    else:
        # A partial last tile that ends inside the core cuts the speech.
        cut_at_edge = core_start < length % unit.size < core_stop
    record = TreatmentRecord(
        plan=plan,
        source_start=cut.lead.size + plan.core_from,
        source_stop=cut.lead.size + plan.core_to,
        unit_samples=unit.size,
        core_start=core_start,
        core_stop=core_stop,
        tiles=length / unit.size,
        cut_at_edge=cut_at_edge,
        segment_samples=tuple(segments),
        segment_loops=tuple(loops),
    )
    return Treated(tile_to(unit, length), unit, record)


def natural_unit(
    waveform: np.ndarray, crop_rng: np.random.Generator, n_samples: int
) -> tuple[np.ndarray, int]:
    """An untreated clip as ``crop-v2`` shows it, before tiling, and where the crop starts.

    ``crop_rng`` is :func:`voice_detector.crop_policy.crop_rng` for the clip and
    epoch. The same draw as ``cnn_dataset._random_crop``, which needs torch.
    """

    if waveform.size <= n_samples:
        return waveform, 0
    start = int(crop_rng.integers(0, waveform.size - n_samples + 1))
    return waveform[start : start + n_samples], start
