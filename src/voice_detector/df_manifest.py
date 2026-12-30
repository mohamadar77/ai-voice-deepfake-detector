"""Builder of the combined manifest for the ASVspoof 2021 DF transfer test.

The manifest holds the ASVspoof 2019 LA development rows, copied unchanged from an
existing LA manifest whose hash is checked, and one evaluation row per ``eval``,
``notrim`` trial of ASVspoof 2021 DF. DF trials are never training or development rows.
A ``clip_tags`` table in the same catalog tags every evaluation clip with its source,
codec, vocoder and source recording.

Work goes from cheap to expensive: the DF metadata, the source file map and the LA
manifest are fully checked before any audio is read, and ``load_df_trials`` can check
the metadata alone. The output folder appears only when the build has succeeded.

The order of the metadata's first nine fields is fixed here; the last four are not used.
The caller states the layout of each file map (``SourceMapLayout``), the names of the
codecs and vocoder classes, and what a bona fide trial holds in the attack and vocoder
fields (``expected_df_eval``). ``load_df_settings`` reads those of the real release from
``configs/df/manifest.yaml``.

Input that fails a check raises ``DfManifestRefused`` with a ``reason`` and its evidence.
Errors of the file system itself, such as a full disk, are raised as they are.
"""

from __future__ import annotations

import errno
import hashlib
import io
import json
import os
import shutil
import sqlite3
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from voice_detector.manifest import (
    AUDIO_SUFFIX,
    EXPECTED_CHANNELS,
    EXPECTED_SAMPLE_RATE_HZ,
    VALID_LABELS,
    build_catalog_meta,
    compute_analysis_fields_hash,
    compute_manifest_hash,
    manifest_summary,
    read_manifest_sqlite,
    validate_manifest,
    write_manifest_csv,
    write_manifest_sqlite,
)
from voice_detector.tags import ClipTags, clip_tags_sha256, read_clip_tags, write_clip_tags

LA_SOURCE = "asvspoof"
VCC_SOURCES = ("vcc2018", "vcc2020")
SOURCES = frozenset({LA_SOURCE, *VCC_SOURCES})
SUBSETS = frozenset({"progress", "eval", "hidden"})
NO_CODEC = "nocodec"

_METADATA_FIELDS = 13
_MISSING = "-"
_RECORDING_SUFFIXES = ("_HUB", "_SPO")

CATALOG_NAME = "manifest.sqlite"
CSV_NAME = "manifest.csv"
SUMMARY_NAME = "manifest_summary.json"

SETTINGS_VERSION = "df-manifest-v1"
_PROGRESS_EVERY = 10_000  # files


class DfManifestRefused(ValueError):
    """A guard stopped the build. ``reason`` and ``details`` explain it as data.

    ``details`` is complete; the message shortens long lists.
    """

    def __init__(self, reason: str, **details: Any) -> None:
        shown = {
            name: [*value[:5], f"and {len(value) - 5} more"]
            if isinstance(value, list) and len(value) > 5
            else value
            for name, value in details.items()
        }
        super().__init__(f"{reason}: {shown}")
        self.reason = reason
        self.details = details


def _some(items: Iterable[str], n: int = 5) -> dict[str, Any]:
    """A count and at most ``n`` examples, for the evidence of a refusal."""

    ordered = sorted(items)
    return {"n": len(ordered), "examples": ordered[:n]}


# ---------------------------------------------------------------------------
# What the release must contain
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DfExpectations:
    """What the metadata and file maps must match exactly.

    The two mappings by ``(source, label)`` list every pair with a non-zero count, so a
    pair that is left out must not occur.
    """

    metadata_rows: int  # over all subsets
    clips: Mapping[tuple[str, str], int]
    clips_without_recording: Mapping[tuple[str, str], int]
    speakers: int
    vcc_speakers: int
    vcc_spoof_speakers: int
    # Per VCC source. Each recording must also occur on a bona fide trial.
    vcc_recordings: Mapping[str, int]
    # Per label: the 2019 trials without a codec, which the wiring check scores.
    la_no_codec_clips: Mapping[str, int]
    codecs: frozenset[str]
    vocoders: frozenset[str]
    # What a bona fide trial holds in the attack and in the vocoder field.
    bonafide_attack: str
    bonafide_vocoder: str
    # SHA-256 of the input files; ``None`` skips the check, for synthetic inputs only. The
    # counts alone would accept a file in which two trials have been swapped.
    metadata_sha256: str | None
    source_map_sha256: frozenset[str] | None


def expected_df_eval(
    codecs: Iterable[str],
    vocoders: Iterable[str],
    *,
    bonafide_attack: str,
    bonafide_vocoder: str,
) -> DfExpectations:
    """The counts and file hashes of the real release, as listed in ``docs/data.md``.

    The names of the codecs and vocoder classes and the two bona fide values have to be
    given, as they are spelt in ``trial_metadata.txt``.
    """

    codecs, vocoders = frozenset(codecs), frozenset(vocoders)
    if len(codecs) != 9 or NO_CODEC not in codecs or len(vocoders) != 5:
        raise ValueError(
            f"the release has 9 codec conditions, one of them {NO_CODEC!r}, and 5 vocoder "
            f"classes; got {sorted(codecs)} and {sorted(vocoders)}"
        )
    return DfExpectations(
        metadata_rows=611_829,
        clips={
            (LA_SOURCE, "bonafide"): 7_939,
            (LA_SOURCE, "spoof"): 73_856,
            ("vcc2018", "bonafide"): 3_780,
            ("vcc2018", "spoof"): 182_403,
            ("vcc2020", "bonafide"): 3_150,
            ("vcc2020", "spoof"): 262_800,
        },
        # Text-to-speech has no source recording.
        clips_without_recording={(LA_SOURCE, "spoof"): 56_997},
        speakers=93,
        vcc_speakers=26,
        vcc_spoof_speakers=14,
        vcc_recordings={"vcc2018": 420, "vcc2020": 350},
        la_no_codec_clips={"bonafide": 386, "spoof": 3_453},
        codecs=codecs,
        vocoders=vocoders,
        bonafide_attack=bonafide_attack,
        bonafide_vocoder=bonafide_vocoder,
        metadata_sha256="70e0e7d5964562cb0166e79143f73beaeaf77ee18e799fa4156355a57006d800",
        source_map_sha256=frozenset({
            "f9faba9e43870b5cf30493332d30b7b98f602ea306989c9eabdde87a68fb70e4",  # VCTK
            "ac89dc6525c8f339800553c4006743e967efaed14ec33c6298bb722c667367fd",  # VCC
        }),
    )


# ---------------------------------------------------------------------------
# Reading the two metadata files
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DfTrial:
    """One ``eval``, ``notrim`` trial."""

    clip_id: str
    speaker_id: str
    label: str
    attack_id: str | None
    source: str
    codec: str
    vocoder: str | None
    source_recording: str | None


@dataclass(frozen=True)
class SourceMapLayout:
    """Where a file map row holds the trial and its recording; fields count from 0.

    The real maps name the recording of a bona fide trial and the source recording of a
    converted one in different fields, so there may be several. A row fills at most one.
    """

    n_fields: int
    trial_field: int
    recording_fields: tuple[int, ...]
    header_rows: int
    delimiter: str | None  # ``None`` for any run of whitespace

    def __post_init__(self) -> None:
        columns = (self.trial_field, *self.recording_fields)
        if not self.recording_fields or len(set(columns)) != len(columns):
            raise ValueError(f"one trial field and other recording fields are needed: {self}")
        if not all(0 <= c < self.n_fields for c in columns):
            raise ValueError(f"every field must be below n_fields: {self}")
        if self.header_rows < 0:
            raise ValueError("header_rows must not be negative")


def _mapping(value: Any, name: str, keys: Iterable[str]) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or set(value) != set(keys):
        got = sorted(map(str, value)) if isinstance(value, Mapping) else type(value).__name__
        raise ValueError(f"{name} must hold exactly the keys {sorted(keys)}, got {got}")
    return value


def _names(value: Any, name: str) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value):
        raise ValueError(f"{name} must be a list of non-empty strings, got {value!r}")
    if len(set(value)) != len(value):
        raise ValueError(f"{name} names a value twice: {value}")
    return value


def _integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return value


def load_df_settings(path: Path | str) -> tuple[DfExpectations, SourceMapLayout, str]:
    """The settings of the real release and the SHA-256 of the file they came from."""

    import yaml

    from voice_detector.evaluation import _UniqueKeyLoader  # refuses a repeated key

    try:
        data = Path(path).read_bytes()
        raw = _mapping(
            yaml.load(data.decode("utf-8"), Loader=_UniqueKeyLoader),
            "the settings",
            ("version", "codecs", "vocoders", "bonafide", "source_map_layout"),
        )
        if raw["version"] != SETTINGS_VERSION:
            raise ValueError(f"version must be {SETTINGS_VERSION!r}, got {raw['version']!r}")
        bonafide = _mapping(raw["bonafide"], "bonafide", ("attack", "vocoder"))
        for name, value in bonafide.items():
            _names([value], f"bonafide.{name}")
        fields = _mapping(
            raw["source_map_layout"],
            "source_map_layout",
            ("n_fields", "trial_field", "recording_fields", "header_rows", "delimiter"),
        )
        if not isinstance(fields["recording_fields"], list):
            raise ValueError("source_map_layout.recording_fields must be a list")
        delimiter = fields["delimiter"]
        if delimiter is not None and not (isinstance(delimiter, str) and delimiter):
            raise ValueError(f"delimiter must be a non-empty string or null, got {delimiter!r}")
        expected = expected_df_eval(
            _names(raw["codecs"], "codecs"),
            _names(raw["vocoders"], "vocoders"),
            bonafide_attack=bonafide["attack"],
            bonafide_vocoder=bonafide["vocoder"],
        )
        layout = SourceMapLayout(
            n_fields=_integer(fields["n_fields"], "n_fields"),
            trial_field=_integer(fields["trial_field"], "trial_field"),
            recording_fields=tuple(
                _integer(field, "recording_fields") for field in fields["recording_fields"]
            ),
            header_rows=_integer(fields["header_rows"], "header_rows"),
            delimiter=delimiter,
        )
    except (
        # PyYAML raises the last three itself, on a bad explicit tag or very deep nesting.
        OSError, ValueError, TypeError, yaml.YAMLError, LookupError, AttributeError,
        RecursionError,
    ) as error:
        raise DfManifestRefused(
            "settings_invalid", path=str(path), detail=f"{type(error).__name__}: {error}"
        ) from error
    return expected, layout, hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class DfMetadata:
    """The checked trials, sorted by clip, with their counts and input hashes."""

    trials: tuple[DfTrial, ...]
    counts: Mapping[str, Any]
    metadata_sha256: str
    source_maps: tuple[Mapping[str, str], ...]  # name and SHA-256 of each file map


def _read_text(path: Path) -> tuple[str, str]:
    """The text of a file and the SHA-256 of the same bytes."""

    try:
        if not path.is_file():
            raise DfManifestRefused("input_not_found", path=str(path))
        data = path.read_bytes()
    except OSError as error:
        raise DfManifestRefused("input_unreadable", path=str(path), detail=str(error)) from error
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as error:
        raise DfManifestRefused("input_not_text", path=str(path), detail=str(error)) from error
    return text, hashlib.sha256(data).hexdigest()


def normalize_recording(raw: str) -> str | None:
    """One spelling per source recording, or ``None`` when the map names none."""

    value = raw.strip().replace("/", "_")
    for suffix in _RECORDING_SUFFIXES:
        if value.endswith(suffix):
            value = value.removesuffix(suffix)
            break
    if not value:
        raise ValueError(f"no recording in {raw!r}")
    return None if value == _MISSING else value


def parse_source_map(text: str, layout: SourceMapLayout, name: str) -> dict[str, str | None]:
    """Source recording per trial from one file map."""

    recordings: dict[str, str | None] = {}
    for number, line in enumerate(text.splitlines(), start=1):
        if number <= layout.header_rows or not line.strip():
            continue
        fields = [field.strip() for field in line.split(layout.delimiter)]
        if len(fields) != layout.n_fields:
            raise DfManifestRefused(
                "source_map_layout",
                file=name,
                line=number,
                expected_fields=layout.n_fields,
                got=len(fields),
            )
        clip_id = fields[layout.trial_field]
        if clip_id in recordings:
            raise DfManifestRefused("duplicate_map_entry", file=name, line=number, trial=clip_id)
        try:
            named = [normalize_recording(fields[c]) for c in layout.recording_fields]
            found = [recording for recording in named if recording is not None]
            if len(found) > 1:
                raise ValueError(f"more than one recording: {found}")
            recordings[clip_id] = found[0] if found else None
        except ValueError as error:
            raise DfManifestRefused(
                "source_map_layout", file=name, line=number, detail=str(error)
            ) from error
    return recordings


def _parse_trials(
    text: str, recordings: Mapping[str, str | None], expected: DfExpectations
) -> tuple[list[DfTrial], int, Counter[str]]:
    """The ``eval``, ``notrim`` trials, the number of rows, and what was left out."""

    trials: list[DfTrial] = []
    seen: set[str] = set()
    left_out: Counter[str] = Counter()

    def allowed(field: str, value: str, values: Iterable[str]) -> None:
        if value not in values:
            raise DfManifestRefused(
                "unknown_value", line=number, field=field, value=value, allowed=sorted(values)
            )

    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != _METADATA_FIELDS:
            raise DfManifestRefused(
                "metadata_layout", line=number, expected_fields=_METADATA_FIELDS, got=len(fields)
            )
        speaker, clip_id, codec, source, attack, label, trim, subset, vocoder = fields[:9]
        if clip_id in seen:
            raise DfManifestRefused("duplicate_trial", line=number, trial=clip_id)
        seen.add(clip_id)
        allowed("subset", subset, SUBSETS)
        if subset != "eval" or trim != "notrim":
            left_out[f"{subset}/{trim}"] += 1
            continue

        allowed("source", source, SOURCES)
        allowed("label", label, VALID_LABELS)
        allowed("codec", codec, expected.codecs)
        bonafide = label == "bonafide"
        if bonafide != (attack == expected.bonafide_attack) or (
            not bonafide and attack == _MISSING
        ):
            raise DfManifestRefused(
                "attack_label_conflict", line=number, label=label, attack=attack
            )
        allowed("vocoder", vocoder, {expected.bonafide_vocoder} if bonafide else expected.vocoders)
        if speaker == _MISSING:
            raise DfManifestRefused("speaker_missing", line=number, trial=clip_id)
        trials.append(
            DfTrial(
                clip_id=clip_id,
                speaker_id=speaker,
                label=label,
                attack_id=None if bonafide else attack,
                source=source,
                codec=codec,
                vocoder=None if bonafide else vocoder,
                source_recording=recordings.get(clip_id),
            )
        )
    return trials, len(seen), left_out


def _by_source_and_label(trials: Iterable[DfTrial]) -> dict[tuple[str, str], int]:
    return dict(Counter((trial.source, trial.label) for trial in trials))


def _check_expected(
    trials: Sequence[DfTrial], n_rows: int, expected: DfExpectations
) -> dict[str, Any]:
    """Refuse any count that differs, all in one refusal; return the counts."""

    vcc = [t for t in trials if t.source in VCC_SOURCES]

    def recordings(source: str, *, bonafide_only: bool) -> int:
        return len(
            {
                t.source_recording
                for t in vcc
                if t.source == source and (t.label == "bonafide" or not bonafide_only)
            }
            - {None}
        )

    la_no_codec = [t for t in trials if t.source == LA_SOURCE and t.codec == NO_CODEC]
    actual: dict[str, Any] = {
        "metadata_rows": n_rows,
        "clips": _by_source_and_label(trials),
        "clips_without_recording": _by_source_and_label(
            t for t in trials if t.source_recording is None
        ),
        "speakers": len({t.speaker_id for t in trials}),
        "vcc_speakers": len({t.speaker_id for t in vcc}),
        "vcc_spoof_speakers": len({t.speaker_id for t in vcc if t.label == "spoof"}),
        "vcc_recordings": {s: recordings(s, bonafide_only=False) for s in VCC_SOURCES},
        "vcc_bonafide_recordings": {s: recordings(s, bonafide_only=True) for s in VCC_SOURCES},
        "la_no_codec_clips": dict(Counter(t.label for t in la_no_codec)),
        "codecs": sorted({t.codec for t in trials}),
        "vocoders": sorted({t.vocoder for t in trials if t.vocoder is not None}),
    }
    wanted: dict[str, Any] = {
        "metadata_rows": expected.metadata_rows,
        "clips": dict(expected.clips),
        "clips_without_recording": dict(expected.clips_without_recording),
        "speakers": expected.speakers,
        "vcc_speakers": expected.vcc_speakers,
        "vcc_spoof_speakers": expected.vcc_spoof_speakers,
        "vcc_recordings": dict(expected.vcc_recordings),
        "vcc_bonafide_recordings": dict(expected.vcc_recordings),
        "la_no_codec_clips": dict(expected.la_no_codec_clips),
        "codecs": sorted(expected.codecs),
        "vocoders": sorted(expected.vocoders),
    }

    def plain(value: Any) -> Any:
        """JSON has no tuple keys."""

        if not isinstance(value, dict):
            return value
        return {
            "/".join(key) if isinstance(key, tuple) else key: value[key] for key in sorted(value)
        }

    different = {
        name: {"expected": plain(wanted[name]), "got": plain(actual[name])}
        for name in wanted
        if actual[name] != wanted[name]
    }
    if different:
        raise DfManifestRefused("counts_mismatch", **different)
    return {name: plain(value) for name, value in actual.items()}


def load_df_trials(
    metadata_path: Path,
    source_maps: Sequence[tuple[Path, SourceMapLayout]],
    expected: DfExpectations,
) -> DfMetadata:
    """Read and check the trial metadata and the file maps. Reads no audio."""

    text, metadata_hash = _read_text(Path(metadata_path))
    map_texts = [(Path(path).name, layout, *_read_text(Path(path))) for path, layout in source_maps]
    maps = [{"file": name, "sha256": digest} for name, _, _, digest in map_texts]
    if expected.metadata_sha256 not in (None, metadata_hash):
        raise DfManifestRefused(
            "input_hash_mismatch",
            file=Path(metadata_path).name,
            expected=expected.metadata_sha256,
            got=metadata_hash,
        )
    if expected.source_map_sha256 not in (None, {m["sha256"] for m in maps}):
        raise DfManifestRefused(
            "input_hash_mismatch", expected=sorted(expected.source_map_sha256), source_maps=maps
        )

    recordings: dict[str, str | None] = {}
    for name, layout, map_text, _ in map_texts:
        entries = parse_source_map(map_text, layout, name)
        repeated = entries.keys() & recordings.keys()
        if repeated:
            raise DfManifestRefused("duplicate_map_entry", file=name, **_some(repeated))
        recordings.update(entries)

    trials, n_rows, left_out = _parse_trials(text, recordings, expected)
    counts = _check_expected(trials, n_rows, expected)

    # The three corpora are taken to share no recordings, so a shared ID would join
    # unrelated clips into one bootstrap group.
    sources: dict[str, set[str]] = defaultdict(set)
    for trial in trials:
        if trial.source_recording is not None:
            sources[trial.source_recording].add(trial.source)
    shared = [recording for recording, names in sources.items() if len(names) > 1]
    if shared:
        raise DfManifestRefused("recording_in_two_sources", **_some(shared))

    return DfMetadata(
        trials=tuple(sorted(trials, key=lambda trial: trial.clip_id)),
        counts={
            **counts,
            "rows_left_out": dict(sorted(left_out.items())),
            # Counted among the clips without a recording, like those the map marks "-".
            "clips_absent_from_map": sum(t.clip_id not in recordings for t in trials),
        },
        metadata_sha256=metadata_hash,
        source_maps=tuple(sorted(maps, key=lambda m: (m["file"], m["sha256"]))),
    )


# ---------------------------------------------------------------------------
# The LA rows
# ---------------------------------------------------------------------------


def _load_la_development(
    catalog: Path, expected_hash: str, trials: Sequence[DfTrial]
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """The development rows of the LA manifest with the given hash, and its metadata."""

    try:
        if not catalog.is_file():
            raise DfManifestRefused("la_catalog_not_found", catalog=str(catalog))
        rows, meta = read_manifest_sqlite(catalog)
        actual = compute_manifest_hash(rows)
    except (sqlite3.Error, KeyError, TypeError, OSError) as error:
        raise DfManifestRefused(
            "la_catalog_invalid", catalog=str(catalog), detail=f"{type(error).__name__}: {error}"
        ) from error
    if actual != expected_hash:
        raise DfManifestRefused("la_manifest_hash_mismatch", expected=expected_hash, got=actual)

    development = [row for row in rows if row["official_split"] == "development"]
    if not development:
        raise DfManifestRefused("la_development_empty", catalog=str(catalog))
    # The parity run and the freeze need these. The manifest hash covers the role only.
    for field in ("speaker_id", "development_role", "local_path"):
        without = [row["clip_id"] for row in development if not row.get(field)]
        if without:
            raise DfManifestRefused("la_rows_incomplete", field=field, **_some(without))

    try:
        validate_manifest(development)
    except ValueError as error:
        raise DfManifestRefused("la_rows_invalid", detail=str(error)) from error

    # Training speakers too: the models were fitted on them.
    df_speakers = {trial.speaker_id for trial in trials}
    speakers: dict[str, set[str | None]] = defaultdict(set)
    for row in rows:
        speakers[row["official_split"]].add(row.get("speaker_id"))
    for split in ("development", "train", "evaluation"):
        if not speakers[split] or None in speakers[split]:
            raise DfManifestRefused("la_speakers_unknown", split=split)
    # The 2019 part reuses LA evaluation recordings. A speaker missing there means that
    # the two releases spell speakers differently, and then no overlap could be seen.
    strangers = {t.speaker_id for t in trials if t.source == LA_SOURCE} - speakers["evaluation"]
    if strangers:
        raise DfManifestRefused("la_speaker_not_in_evaluation", **_some(strangers))
    for split in ("development", "train"):
        shared = df_speakers & speakers[split]
        if shared:
            raise DfManifestRefused("speaker_overlap", split=split, **_some(shared))
    clashing = {trial.clip_id for trial in trials} & {row["clip_id"] for row in development}
    if clashing:
        raise DfManifestRefused("clip_id_overlap", **_some(clashing))
    return development, meta


# ---------------------------------------------------------------------------
# The DF audio
# ---------------------------------------------------------------------------


def _find_audio(trials: Sequence[DfTrial], audio_dirs: Sequence[Path]) -> dict[str, Path]:
    """The one file of every trial. Files of other trials are ignored."""

    wanted = {f"{trial.clip_id}{AUDIO_SUFFIX}": trial.clip_id for trial in trials}
    found: dict[str, Path] = {}
    twice: set[str] = set()
    searched: set[Path] = set()
    for given in audio_dirs:
        try:
            directory = Path(given).resolve()
            if directory in searched:
                continue
            searched.add(directory)
            if not directory.is_dir():
                raise DfManifestRefused("audio_dir_not_found", path=str(directory))
            with os.scandir(directory) as entries:
                for entry in entries:
                    clip_id = wanted.get(entry.name)
                    if clip_id is None or not entry.is_file():
                        continue
                    if clip_id in found:
                        twice.add(clip_id)
                    found[clip_id] = directory / entry.name
        except (OSError, RuntimeError) as error:  # resolve() raises the latter on a link loop
            raise DfManifestRefused(
                "audio_dir_unreadable", path=str(given), detail=str(error)
            ) from error
    if twice:
        raise DfManifestRefused("audio_found_twice", **_some(twice))
    missing = set(wanted.values()) - found.keys()
    if missing:
        raise DfManifestRefused("audio_missing", **_some(missing))
    return found


def _decode_fully(path: Path) -> tuple[float, str]:
    """Decode a whole file; return its duration and the SHA-256 of the decoded bytes.

    Scoring decodes with the same function, which would silently resample another rate
    and mix channels down, so the native format is checked first.
    """

    import numpy as np
    import soundfile as sf

    from voice_detector.preprocessing import AudioConfig, load_waveform

    data = path.read_bytes()
    info = sf.info(io.BytesIO(data))
    if (info.samplerate, info.channels) != (EXPECTED_SAMPLE_RATE_HZ, EXPECTED_CHANNELS):
        raise ValueError(f"{info.samplerate} Hz with {info.channels} channel(s)")
    waveform = load_waveform(
        io.BytesIO(data), AudioConfig(sample_rate_hz=EXPECTED_SAMPLE_RATE_HZ)
    )
    if waveform.size == 0 or waveform.size != info.frames:
        raise ValueError(f"decoded {waveform.size} of {info.frames} samples")
    if not np.isfinite(waveform).all():
        raise ValueError("a sample is not a finite number")
    return waveform.size / EXPECTED_SAMPLE_RATE_HZ, hashlib.sha256(data).hexdigest()


def _df_rows(
    trials: Sequence[DfTrial],
    audio: Mapping[str, Path],
    progress: Callable[[str], None] | None = None,
) -> list[dict[str, Any]]:
    """One evaluation row per trial. All bad files are named in one refusal.

    An error while reading, such as a lost disk, says nothing about the file and is raised.
    """

    rows: list[dict[str, Any]] = []
    bad: list[str] = []
    for done, trial in enumerate(trials):
        if progress is not None and done % _PROGRESS_EVERY == 0:
            progress(f"decoded {done:,} of {len(trials):,} files, {len(bad):,} unusable")
        path = audio[trial.clip_id]
        try:
            duration, checksum = _decode_fully(path)
        except (ValueError, RuntimeError) as error:  # soundfile's is a RuntimeError
            bad.append(f"{trial.clip_id}: {type(error).__name__}: {error}")
            continue
        rows.append(
            {
                "clip_id": trial.clip_id,
                "speaker_id": trial.speaker_id,
                "source_id": trial.source_recording,
                "attack_id": trial.attack_id,
                "label": trial.label,
                "official_split": "evaluation",
                "development_role": None,
                "duration_seconds": duration,
                "sample_rate_hz": EXPECTED_SAMPLE_RATE_HZ,
                "channels": EXPECTED_CHANNELS,
                "checksum_sha256": checksum,
                "provenance": (
                    f"ASVspoof 2021 DF; subset=eval; trim=notrim; source={trial.source}; "
                    + (
                        "source_id from the ASVspoof file map"
                        if trial.source_recording is not None
                        else "source_id unavailable (no recording in the ASVspoof file map)"
                    )
                ),
                # Absolute: a relative path would be read under the LA audio root.
                "local_path": str(path),
            }
        )
    if bad:
        raise DfManifestRefused("audio_unreadable", n=len(bad), files=bad)
    return rows


def _tags(trials: Iterable[DfTrial]) -> dict[str, ClipTags]:
    return {
        trial.clip_id: ClipTags(
            speaker_id=trial.speaker_id,
            attack_id=trial.attack_id,
            source=trial.source,
            codec=trial.codec,
            vocoder=trial.vocoder,
            source_recording=trial.source_recording,
        )
        for trial in trials
    }


# ---------------------------------------------------------------------------
# The build
# ---------------------------------------------------------------------------


def _check_out_dir(out_dir: Path) -> None:
    if out_dir.exists() and (not out_dir.is_dir() or any(out_dir.iterdir())):
        raise DfManifestRefused("output_exists", path=str(out_dir))


def build_df_manifest(
    *,
    metadata_path: Path,
    source_maps: Sequence[tuple[Path, SourceMapLayout]],
    audio_dirs: Sequence[Path],
    la_catalog: Path,
    la_manifest_hash: str,
    out_dir: Path,
    expected: DfExpectations,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Build the combined manifest in ``out_dir``, which must be new or empty.

    Writes ``manifest.sqlite`` with the ``clip_tags`` table, ``manifest.csv`` and
    ``manifest_summary.json``, and returns the two hashes, the DF counts and the paths.
    ``progress`` is told now and then how many audio files are done.
    """

    from voice_detector.eval_preflight import check_tags
    from voice_detector.evaluation import FreezeMismatchError

    try:
        out_dir = Path(out_dir).resolve()
        _check_out_dir(out_dir)
    except (OSError, RuntimeError) as error:
        raise DfManifestRefused(
            "out_dir_unusable", path=str(out_dir), detail=str(error)
        ) from error
    metadata = load_df_trials(metadata_path, source_maps, expected)
    trials = metadata.trials
    la_rows, la_meta = _load_la_development(Path(la_catalog), la_manifest_hash, trials)
    tags = _tags(trials)
    tags_hash = clip_tags_sha256(tags)
    audio = _find_audio(trials, audio_dirs)

    # Everything is written beside the output folder and moved there in one step.
    staging = out_dir.with_name(f".{out_dir.name}.partial-{os.getpid()}")
    try:
        out_dir.parent.mkdir(parents=True, exist_ok=True)
        staging.mkdir()
    except OSError as error:
        raise DfManifestRefused(
            "out_dir_unusable", path=str(out_dir), detail=str(error)
        ) from error
    try:
        df_rows = _df_rows(trials, audio, progress)
        rows = sorted([*la_rows, *df_rows], key=lambda row: row["clip_id"])
        validate_manifest(rows)
        manifest_hash = compute_manifest_hash(rows)
        summary = {
            **manifest_summary(rows, manifest_hash=manifest_hash, expected_counts_enforced=True),
            "clip_tags_sha256": tags_hash,
            "analysis_fields_sha256": compute_analysis_fields_hash(rows),
            "la_manifest_hash": la_manifest_hash,
            "la_development_analysis_fields_sha256": compute_analysis_fields_hash(la_rows),
            "df_metadata_sha256": metadata.metadata_sha256,
            "df_source_maps": list(metadata.source_maps),
            "df_counts": dict(metadata.counts),
            # Clips whose file is byte-identical to an earlier clip's: reported, not refused.
            "df_repeated_audio": len(df_rows) - len({r["checksum_sha256"] for r in df_rows}),
        }
        summary_json = json.dumps(summary, indent=2, sort_keys=True)
        meta = {
            # The roles were copied with the rows, so their origin comes along.
            **{key: value for key, value in la_meta.items() if key.startswith("reservation_")},
            **build_catalog_meta(summary, summary_json, with_checksum=True),
            "dataset": "ASVspoof 2019 LA development + ASVspoof 2021 DF eval",
            "license": "ODC-By 1.0 (2019 LA, 2021 file map); ODbL 1.0 (2021 DF audio)",
            "clip_tags_sha256": tags_hash,
            "la_manifest_hash": la_manifest_hash,
            "df_metadata_sha256": metadata.metadata_sha256,
        }

        catalog = write_manifest_sqlite(rows, staging / CATALOG_NAME, meta=meta)
        write_clip_tags(catalog, tags)
        write_manifest_csv(rows, staging / CSV_NAME)
        (staging / SUMMARY_NAME).write_text(summary_json, encoding="utf-8")

        # What was written, not what was meant, has to pass the freeze's own check.
        written, _ = read_manifest_sqlite(catalog)
        if compute_manifest_hash(written) != manifest_hash:
            raise DfManifestRefused("self_check_failed", detail="the written rows differ")
        try:
            check_tags(written, read_clip_tags(catalog), tags_hash)
        except FreezeMismatchError as error:
            raise DfManifestRefused("self_check_failed", detail=str(error)) from error

        _check_out_dir(out_dir)
        try:
            staging.replace(out_dir)
        except OSError as error:
            if error.errno not in (errno.ENOTEMPTY, errno.EEXIST, errno.ENOTDIR):
                raise
            raise DfManifestRefused("output_exists", path=str(out_dir)) from error
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    return {
        "manifest_hash": manifest_hash,
        "clip_tags_sha256": tags_hash,
        "total_clips": len(rows),
        "df_counts": dict(metadata.counts),
        "outputs": {
            "sqlite": str(out_dir / CATALOG_NAME),
            "csv": str(out_dir / CSV_NAME),
            "summary_json": str(out_dir / SUMMARY_NAME),
        },
    }
