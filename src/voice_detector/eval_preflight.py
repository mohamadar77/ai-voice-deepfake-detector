"""Checks that pass before an evaluation command changes or writes anything.

Freezing, scoring and reporting are one-way. An ``evaluation-v2`` record also depends
on the clip tags beside the manifest, so those tags and the record's slices are checked
against the manifest first: ``eval-score`` and ``eval-report`` get such a record only
from ``open_record``. All refusals raise ``FreezeMismatchError``; nothing here writes a
file.

The wiring check compares the EER of one slice, whose recordings were evaluated before,
with that known value. A large difference means the loader or the labels are wrong.
"""

from __future__ import annotations

import json
import sqlite3
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NoReturn

import numpy as np

from voice_detector.eval_report import _filter_by_slice
from voice_detector.eval_supplementary import resample_weights
from voice_detector.evaluation import (
    TAG_SLICE_SCHEMA_VERSION,
    BootstrapSpec,
    CandidateDeclaration,
    FreezeMismatchError,
    FreezeRecord,
    FreezeState,
    SliceDefinition,
    freeze_identity_hash,
    load_freeze_record,
)
from voice_detector.metrics import evaluate_clip_scores
from voice_detector.prediction_store import PredictionRow, read_predictions
from voice_detector.scoring import SCORE_DIRECTION
from voice_detector.tags import (
    FILTER_FIELDS,
    ClipTags,
    clip_tags_sha256,
    has_clip_tags,
    read_clip_tags,
)

_WIRING_KEYS = {"slice_id", "condition", "max_abs_eer_difference", "reference_eer"}


class WiringFailedError(ValueError):
    """The test set does not behave as the same recordings did before."""


@dataclass(frozen=True, slots=True)
class _Clip:
    """A manifest row with the attributes the report's slice filter reads."""

    clip_id: str
    label: str
    attack_id: str | None
    speaker_id: str
    official_split: str


def _some(items: Sequence[str], n: int = 5) -> str:
    """At most ``n`` examples and the count of the rest, for a refusal message."""

    return ", ".join(items[:n]) + (f", … (+{len(items) - n})" if len(items) > n else "")


def _evaluation_rows(rows: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [row for row in rows if row["official_split"] == "evaluation"]


def _clips(rows: Sequence[Mapping[str, Any]]) -> list[_Clip]:
    return [
        _Clip(
            str(row["clip_id"]),
            row["label"],
            row["attack_id"],
            row["speaker_id"],
            row["official_split"],
        )
        for row in _evaluation_rows(rows)
    ]


def check_tags_unused(catalog: Path) -> None:
    """An ``evaluation-v1`` record reads no tags, so its catalog must hold none.

    Without this, the default settings run a tagged test set to the end with no
    tag, slice or wiring check.
    """

    if has_clip_tags(catalog):
        raise FreezeMismatchError(
            f"{Path(catalog).name} holds clip tags, which an evaluation-v1 record ignores; "
            f"a tagged test set needs {TAG_SLICE_SCHEMA_VERSION} settings",
            "clip_tags_unused",
        )


def read_tags(catalog: Path) -> dict[str, ClipTags]:
    try:
        return read_clip_tags(catalog)
    except (ValueError, FileNotFoundError, sqlite3.Error) as exc:
        raise FreezeMismatchError(str(exc), "tags_not_found") from exc


def check_tags(
    rows: Sequence[Mapping[str, Any]], tags: Mapping[str, ClipTags], expected_sha256: str
) -> None:
    """The tags are the expected ones, one per evaluation clip, and fit the manifest."""

    actual = clip_tags_sha256(tags)
    if actual != expected_sha256:
        raise FreezeMismatchError(
            f"clip tags hash: expected {expected_sha256}, the catalog has {actual}",
            "clip_tags_mismatch",
        )
    clips = {str(row["clip_id"]): row for row in _evaluation_rows(rows)}
    untagged, unknown = sorted(set(clips) - set(tags)), sorted(set(tags) - set(clips))
    if untagged or unknown:
        raise FreezeMismatchError(
            "tags must cover exactly the evaluation clips: "
            f"{len(untagged)} clips without tags [{_some(untagged)}], "
            f"{len(unknown)} tags without an evaluation clip [{_some(unknown)}]",
            "clip_tags_incomplete",
        )
    differing = sorted(
        clip_id
        for clip_id, row in clips.items()
        if (tags[clip_id].speaker_id, tags[clip_id].attack_id, tags[clip_id].source_recording)
        != (row["speaker_id"], row["attack_id"], row["source_id"])
    )
    if differing:
        raise FreezeMismatchError(
            f"{len(differing)} tags disagree with the manifest on speaker, attack or source "
            f"recording: {_some(differing)}",
            "clip_tags_disagree",
        )


def check_declared_values(spec: Mapping[str, Any], tags: Mapping[str, ClipTags]) -> None:
    """The settings list every source, codec and vocoder that occurs, and no other."""

    declared = spec["clip_tags"]["values"]
    for field in FILTER_FIELDS:
        present = {getattr(tag, field) for tag in tags.values()} - {None}
        listed = set(declared.get(field, []))
        if listed != present:
            raise FreezeMismatchError(
                f"clip_tags.values.{field}: only in the settings {sorted(listed - present)}, "
                f"only in the tags {sorted(present - listed)}",
                "tag_values_undeclared",
            )


def _unmatched_values(
    clip_filter: Mapping[str, Any], chosen: Sequence[_Clip], tags: Mapping[str, ClipTags]
) -> list[str]:
    """Values a filter names that select no clip, such as a misspelt one."""

    spoof = [clip for clip in chosen if clip.label == "spoof"]
    unmatched: list[str] = []
    for key, clips in (("where", chosen), ("spoof_where", spoof)):
        for field, values in clip_filter.get(key, {}).items():
            present = {getattr(tags[clip.clip_id], field) for clip in clips}
            unmatched += [f"{field}={value}" for value in values if value not in present]
    attacks = {clip.attack_id for clip in spoof}
    unmatched += [f"attack={a}" for a in clip_filter.get("attack_ids", []) if a not in attacks]
    return unmatched


def _one_class_draws(
    is_spoof: np.ndarray, groups: Sequence[str], bootstrap: BootstrapSpec
) -> tuple[int, int | None]:
    """Number of groups, and how many of the frozen draws hold only one class.

    These are the draws of ``grouped_eer_bootstrap``: the same groups in the same order
    and the same generator. With fewer than two groups there are no draws.
    """

    names = sorted(set(groups))
    if len(names) < 2:
        return len(names), None
    index = {name: i for i, name in enumerate(names)}
    member = np.array([index[group] for group in groups], dtype=np.intp)
    weights = resample_weights(len(names), bootstrap.n_resamples, bootstrap.seed)
    bonafide = weights @ np.bincount(member[~is_spoof], minlength=len(names))
    spoof = weights @ np.bincount(member[is_spoof], minlength=len(names))
    return len(names), int(((bonafide == 0) | (spoof == 0)).sum())


def check_slices(
    slices: Sequence[SliceDefinition],
    primary_slice: str | None,
    bootstrap: BootstrapSpec,
    rows: Sequence[Mapping[str, Any]],
    tags: Mapping[str, ClipTags],
) -> dict[str, dict[str, int | None]]:
    """Every slice selects what it names; return its counts, for the owner to compare.

    The primary slice must also give complete intervals: no draw with one class only,
    by speaker and, when its clips link to source recordings, by recording.
    """

    clips = _clips(rows)
    summary: dict[str, dict[str, int | None]] = {}
    for definition in slices:
        name = definition.slice_id
        # The report selects with the same function, so both mean the same clips.
        chosen = _filter_by_slice(clips, definition.clip_filter, definition.partition, tags)
        unmatched = _unmatched_values(definition.clip_filter, chosen, tags)
        if unmatched:
            raise FreezeMismatchError(
                f"slice {name!r} names {len(unmatched)} value(s) that select no clip: "
                f"{_some(unmatched)}",
                "slice_value_unmatched",
            )
        is_spoof = np.array([clip.label == "spoof" for clip in chosen], dtype=bool)
        n_spoof = int(is_spoof.sum())
        if n_spoof in (0, len(chosen)):
            raise FreezeMismatchError(
                f"slice {name!r} has {len(chosen) - n_spoof} bona fide and {n_spoof} spoof clips",
                "slice_one_class",
            )
        n_speakers, speaker_draws = _one_class_draws(
            is_spoof, [clip.speaker_id for clip in chosen], bootstrap
        )
        recordings = [tags[clip.clip_id].source_recording for clip in chosen]
        unlinked = recordings.count(None)
        # The report resamples recordings only when every clip of a slice has one.
        if unlinked:
            n_recordings, recording_draws = len(set(recordings) - {None}), None
        else:
            n_recordings, recording_draws = _one_class_draws(is_spoof, recordings, bootstrap)
        summary[name] = {
            "n_bonafide": len(chosen) - n_spoof,
            "n_spoof": n_spoof,
            "n_speakers": n_speakers,
            "one_class_speaker_draws": speaker_draws,
            "n_source_recordings": n_recordings,
            "one_class_recording_draws": recording_draws,
            "n_clips_without_source_recording": unlinked,
        }
        if name == primary_slice and (
            speaker_draws != 0
            or (not unlinked and recording_draws != 0)
            or 0 < unlinked < len(chosen)
        ):
            raise FreezeMismatchError(
                f"the primary slice {name!r} cannot give complete intervals: {summary[name]}",
                "primary_slice_degenerate",
            )
    return summary


def open_record(
    path: Path,
    rows: Sequence[Mapping[str, Any]] | None = None,
    catalog: Path | None = None,
) -> tuple[FreezeRecord, dict[str, ClipTags] | None]:
    """Load a freeze record, and for a tag-slice record check its tags and slices.

    The tags hash and the slices are inside the record, so it has to be read first. This
    is the only caller that loads a tag-slice record, and it never returns one unchecked.
    Any other record is refused a catalog that holds tags.
    """

    record = load_freeze_record(path, allow_tag_slices=True)
    if record.schema_version != TAG_SLICE_SCHEMA_VERSION:
        if catalog is not None:
            check_tags_unused(catalog)
        return record, None
    if rows is None or catalog is None:
        raise FreezeMismatchError(
            f"an {TAG_SLICE_SCHEMA_VERSION} record needs --manifest-dir and --evaluation-config",
            "tag_inputs_required",
        )
    tags = read_tags(catalog)
    check_tags(rows, tags, str(record.clip_tags_sha256))
    check_slices(record.slices, record.primary_slice, record.bootstrap, rows, tags)
    return record, tags


def check_expected_candidates(
    candidates: Sequence[CandidateDeclaration], expected: Sequence[CandidateDeclaration]
) -> None:
    """The candidates are exactly the expected ones, in every declared field."""

    got, want = ({c.candidate_id: c for c in group} for group in (candidates, expected))
    missing, extra = sorted(set(want) - set(got)), sorted(set(got) - set(want))
    changed = sorted(name for name in set(got) & set(want) if got[name] != want[name])
    if missing or extra or changed:
        raise FreezeMismatchError(
            f"candidates differ from the expected record: missing {missing}, "
            f"not expected {extra}, changed {changed}",
            "candidates_mismatch",
        )


def check_store_clips(
    predictions: Sequence[PredictionRow], labels: Mapping[str, str], record: FreezeRecord
) -> None:
    """The store holds every evaluation clip, with its label, for every pair.

    ``labels`` are the manifest's, by clip. A store has one row per clip, candidate and
    condition, so as many rows as there are combinations, each of them one of those,
    means that none is missing.
    """

    candidates = {c.candidate_id for c in record.candidates}
    conditions = set(record.conditions)
    wrong = [
        p.clip_id
        for p in predictions
        if p.official_split != "evaluation"
        or labels.get(p.clip_id) != p.label
        or p.candidate_id not in candidates
        or p.condition not in conditions
    ]
    expected = len(labels) * len(candidates) * len(conditions)
    if wrong or len(predictions) != expected:
        raise FreezeMismatchError(
            f"the store must hold {expected} predictions, one per evaluation clip, candidate "
            f"and condition; it holds {len(predictions)}, of which {len(wrong)} are of another "
            f"clip, label or pair [{_some(sorted(set(wrong)))}]",
            "store_clips_mismatch",
        )


def check_out_dir(out_dir: Path) -> None:
    """The report can be written, so that no record is saved as SCORED without one."""

    try:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=out_dir):
            pass
        for name in ("evaluation_report.json", "evaluation_report.tmp"):
            if (Path(out_dir) / name).is_dir():
                raise IsADirectoryError(f"{name} is a folder")
    except OSError as exc:
        raise FreezeMismatchError(
            f"cannot write a report in {out_dir}: {type(exc).__name__}: {exc}",
            "out_dir_unwritable",
        ) from exc


def check_report_target(
    out_dir: Path, record: FreezeRecord, *, rehearsal: bool, resumable: bool = False
) -> None:
    """Refuse to replace another record's report, or this record's final one.

    A rehearsal report of the same record may be replaced. So may its final report
    while the record is still SCORED, or while the ledger says this run's report was
    started here and not finished (``resumable``): the re-runs after a crash.
    """

    path = Path(out_dir) / "evaluation_report.json"
    if not path.exists():
        return
    try:
        provenance = json.loads(path.read_text(encoding="utf-8"))["provenance"]
        identity, was_rehearsal = provenance["freeze_identity"], provenance["rehearsal"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise FreezeMismatchError(
            f"{path} cannot be read as a report ({type(exc).__name__}); move it aside",
            "report_unreadable",
        ) from exc
    if identity != freeze_identity_hash(record):
        raise FreezeMismatchError(
            f"{path} belongs to another freeze record; use another --out-dir", "report_exists"
        )
    if was_rehearsal or (
        not rehearsal and (record.state == FreezeState.SCORED.value or resumable)
    ):
        return
    # Only a rehearsal may go elsewhere: another folder never justifies a second
    # locked report of one record.
    if rehearsal:
        advice = "use another --out-dir"
    elif record.state == FreezeState.FROZEN.value:
        advice = (
            "the record says FROZEN, so it was reset, for example by Git; restore its "
            "REPORTED copy. Only a run made with --second-run-reason has a further locked "
            "report, in a folder of its own"
        )
    else:
        advice = "this record's run is finished"
    raise FreezeMismatchError(f"{path} is this record's final report; {advice}", "report_exists")


@dataclass(frozen=True)
class WiringCheck:
    """A slice whose EER is known from before, checked ahead of the report."""

    slice_id: str
    condition: str
    max_abs_eer_difference: float
    reference_eer: Mapping[str, float]


def load_wiring_check(
    spec: Mapping[str, Any],
    record: FreezeRecord,
    rows: Sequence[Mapping[str, Any]],
    tags: Mapping[str, ClipTags],
) -> WiringCheck | None:
    """The settings' ``wiring_check`` block, or None when they have no such key.

    Its slice may share no clip with the primary slice: the check shows an EER before
    the locked report does.
    """

    if "wiring_check" not in spec:
        return None
    block = spec["wiring_check"]

    def refuse(detail: str) -> NoReturn:
        raise FreezeMismatchError(f"wiring_check: {detail}", "wiring_check_invalid")

    def rate(value: Any) -> bool:
        # A float: YAML reads 1e-2 as text, and 1 or True are not rates.
        return isinstance(value, float) and 0 < value < 0.5

    if not isinstance(block, Mapping) or set(block) != _WIRING_KEYS:
        refuse(f"needs exactly the keys {sorted(_WIRING_KEYS)}")
    slices = {s.slice_id: s for s in record.slices}
    if block["slice_id"] not in list(slices):  # a list: the value may not be hashable
        refuse(f"unknown slice {block['slice_id']!r}")
    if block["condition"] != record.conditions[0]:
        refuse(f"the condition must be the first one scored, {record.conditions[0]!r}")
    reference = block["reference_eer"]
    candidate_ids = {c.candidate_id for c in record.candidates}
    if not isinstance(reference, Mapping) or set(reference) != candidate_ids:
        refuse(f"reference_eer must name exactly the frozen candidates {sorted(candidate_ids)}")
    if not all(rate(v) for v in (block["max_abs_eer_difference"], *reference.values())):
        refuse("the tolerance and every reference EER are fractions between 0 and 0.5")
    clips = _clips(rows)
    checked, primary = (
        {c.clip_id for c in _filter_by_slice(clips, s.clip_filter, s.partition, tags)}
        for s in (slices[block["slice_id"]], slices[str(record.primary_slice)])
    )
    if checked & primary:
        refuse(
            f"slice {block['slice_id']!r} shares {len(checked & primary)} clips with the "
            f"primary slice {record.primary_slice!r}, whose EER the report shows first"
        )
    return WiringCheck(**block)


def run_wiring_check(
    store_path: Path, record: FreezeRecord, tags: Mapping[str, ClipTags], check: WiringCheck
) -> dict[str, dict[str, Any]]:
    """EER of the check's slice per candidate, next to the known value.

    Nothing else is computed: this runs before the locked report.
    """

    definition = next(s for s in record.slices if s.slice_id == check.slice_id)
    result: dict[str, dict[str, Any]] = {}
    for candidate in record.candidates:
        predictions = read_predictions(
            store_path,
            candidate_id=candidate.candidate_id,
            condition=check.condition,
            official_split="evaluation",
        )
        chosen = _filter_by_slice(predictions, definition.clip_filter, definition.partition, tags)
        eer = evaluate_clip_scores(
            [p.clip_id for p in chosen],
            [p.label for p in chosen],
            np.array([p.clip_score for p in chosen], dtype=np.float64),
            threshold=None,
            score_direction=SCORE_DIRECTION,
        ).eer
        reference = check.reference_eer[candidate.candidate_id]
        difference = None if eer is None else abs(eer - reference)
        result[candidate.candidate_id] = {
            "eer": eer,
            "reference_eer": reference,
            "abs_difference": difference,
            "within_tolerance": difference is not None
            and difference <= check.max_abs_eer_difference,
        }
    return result
