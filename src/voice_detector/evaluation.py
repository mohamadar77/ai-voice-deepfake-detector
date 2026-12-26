"""Freeze record lifecycle for locked evaluation (issue #35).

The evaluation protocol follows a strict lifecycle:

    DRAFT  →  FROZEN  →  SCORED  →  REPORTED

Each transition is guarded: the record can only move forward and never back.
Every transition validates that the record's declared conventions (metrics
version, score direction, decision rule) agree with the code that will compute
them, so a stale record cannot silently produce numbers under different rules.

The freeze record pins what the evaluation reads, and ``eval-score`` refuses a
difference: the model bundles, the manifest (identity fields, checksums, attack,
speaker, source recording and duration), the settings files beside the evaluation
protocol, and the audio and preprocessing settings. The hash of the reservation
record that ``eval-freeze`` ran with is kept for audit; a bundle accepted through
``--expect-candidates`` names no training data and was not checked against it, and
the record does not say which those are. ``eval-score`` does not reread that file,
and the development roles are covered by the manifest hash. Audio files are checked
against their manifest checksum as they are decoded. The code commit and library
versions are pinned by the prediction stores, not by the record. ``local_path`` is
not pinned.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml

from voice_detector.hashing import hash_directory  # noqa: F401 - re-exported for callers
from voice_detector.manifest import (
    compute_analysis_fields_hash,
    compute_manifest_hash,
    git_commit,
    package_version,
)
from voice_detector.metrics import METRICS_VERSION
from voice_detector.scoring import DECISION_RULE, SCORE_DIRECTION
from voice_detector.tags import FILTER_FIELDS

EVALUATION_SCHEMA_VERSION = "evaluation-v1"
# A record whose slices select on clip tags. Code that only knows v1 refuses it,
# instead of ignoring the filters and reporting pooled numbers under a slice name.
TAG_SLICE_SCHEMA_VERSION = "evaluation-v2"
_SUPPORTED_SCHEMA_VERSIONS = (EVALUATION_SCHEMA_VERSION, TAG_SLICE_SCHEMA_VERSION)

# What a record pins beyond the manifest hash, the settings files and the bundles.
# All three or none: records made before them have none.
_PIN_FIELDS = ("analysis_fields_sha256", "preprocessing_fingerprint", "reservation_record_sha256")
# Left out of a record when unset, so that older records keep content and identity.
_OPTIONAL_FIELDS = ("clip_tags_sha256", "primary_slice", *_PIN_FIELDS)
# Settings files that scoring reads by name, so a record has to pin them.
REQUIRED_SETTINGS_FILES = ("evaluation_protocol.yaml", "robustness_spec.yaml")

_TAG_FILTER_KEYS = ("where", "spoof_where")
# ``where`` restricts both classes and ``spoof_where`` only spoof clips. A field
# under the wrong one would silently keep bona fide clips from every dataset.
_FIELDS_BY_FILTER_KEY = {"where": ("source", "codec"), "spoof_where": ("vocoder",)}
# Every key a slice filter may hold. An unknown one is refused: skipping it would
# report the pooled numbers under the slice's name. ``partition`` is informational;
# the slice definition carries the partition that is applied.
SLICE_FILTER_KEYS = frozenset({
    "partition",
    "attack_id",
    "attack_ids",
    "duration_lower",
    "duration_upper",
    "duration_upper_inclusive",
    *_TAG_FILTER_KEYS,
})
_TAG_SLICE_KEYS = {"slice_id", "description", "where", "spoof_where", "attack_ids"}
# Every top-level key of a tag-slice spec, so that a misspelt one is not skipped.
_TAG_SPEC_KEYS = {
    "version",
    "declared_on",
    "metrics_version",
    "score_direction",
    "decision_rule",
    "clip_tags",
    "primary_slice",
    "tag_slices",
    "bootstrap",
    "conditions",
    "dev_parity",
    "candidates",
    "wiring_check",
}


class FreezeState(StrEnum):
    DRAFT = "DRAFT"
    FROZEN = "FROZEN"
    SCORED = "SCORED"
    REPORTED = "REPORTED"


_VALID_TRANSITIONS = {
    FreezeState.DRAFT: FreezeState.FROZEN,
    FreezeState.FROZEN: FreezeState.SCORED,
    FreezeState.SCORED: FreezeState.REPORTED,
}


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
class CandidateDeclaration:
    candidate_id: str
    model_family: str
    bundle_hash: str
    threshold: float
    seed: int
    run_label: str
    aggregation_rule: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SliceDefinition:
    slice_id: str
    description: str
    clip_filter: dict[str, Any]
    bonafide_pool: str
    partition: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FreezeRecord:
    schema_version: str
    state: str
    created_utc: str
    frozen_utc: str | None
    scored_utc: str | None
    reported_utc: str | None
    candidates: list[CandidateDeclaration]
    slices: list[SliceDefinition]
    conditions: list[str]
    manifest_hash: str
    config_hashes: dict[str, str]
    bootstrap: BootstrapSpec
    metrics_version: str
    score_direction: str
    decision_rule: str
    git_commit: str
    package_version: str
    predictions_hash: str | None = None
    report_hash: str | None = None
    # ``evaluation-v2`` only. Left out of the record when unset, so that a v1
    # record keeps its content and identity.
    clip_tags_sha256: str | None = None
    primary_slice: str | None = None
    # See ``_PIN_FIELDS``; ``eval-freeze`` sets all three.
    analysis_fields_sha256: str | None = None
    preprocessing_fingerprint: str | None = None
    reservation_record_sha256: str | None = None

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for name in _OPTIONAL_FIELDS:
            if d[name] is None:
                del d[name]
        d["candidates"] = [c.as_dict() for c in self.candidates]
        d["slices"] = [s.as_dict() for s in self.slices]
        d["bootstrap"] = self.bootstrap.as_dict()
        return d


_MUTABLE_FIELDS = (
    "state",
    "created_utc",
    "frozen_utc",
    "scored_utc",
    "reported_utc",
    "predictions_hash",
    "report_hash",
)


def freeze_identity_hash(record: FreezeRecord) -> str:
    """Hash of the immutable protocol content, stable across state transitions.

    Excludes the lifecycle state, timestamps and result hashes, so the value
    computed at scoring time can be recomputed from the SCORED or REPORTED record.
    """

    content = {k: v for k, v in record.as_dict().items() if k not in _MUTABLE_FIELDS}
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode("utf-8")).hexdigest()


def _now_utc() -> str:
    return datetime.now(UTC).isoformat()


def _validate_conventions(record: FreezeRecord) -> None:
    if record.metrics_version != METRICS_VERSION:
        raise ValueError(
            f"metrics_version mismatch: record says {record.metrics_version!r}, "
            f"code says {METRICS_VERSION!r}"
        )
    if record.score_direction != SCORE_DIRECTION:
        raise ValueError(
            f"score_direction mismatch: record says {record.score_direction!r}, "
            f"code says {SCORE_DIRECTION!r}"
        )
    if record.decision_rule != DECISION_RULE:
        raise ValueError(
            f"decision_rule mismatch: record says {record.decision_rule!r}, "
            f"code says {DECISION_RULE!r}"
        )


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _build_slices_from_config(config: dict[str, Any]) -> list[SliceDefinition]:
    slices: list[SliceDefinition] = []

    for group_id, group in config.get("attack_groups", {}).items():
        partition = group["partition"]
        bonafide_pool = group["bonafide_pool"]
        for attack in group["attacks"]:
            slices.append(SliceDefinition(
                slice_id=f"attack_{attack}",
                description=f"{attack} ({group.get('description', group_id)})",
                clip_filter={"attack_id": attack, "partition": partition},
                bonafide_pool=bonafide_pool,
                partition=partition,
            ))
        slices.append(SliceDefinition(
            slice_id=f"group_{group_id}",
            description=group.get("description", group_id),
            clip_filter={"attack_ids": group["attacks"], "partition": partition},
            bonafide_pool=bonafide_pool,
            partition=partition,
        ))

    for bin_def in config.get("duration_bins", []):
        slices.append(SliceDefinition(
            slice_id=f"duration_{bin_def['bin_id']}",
            description=f"Duration bin {bin_def['bin_id']}",
            clip_filter={
                "duration_lower": bin_def["lower"],
                "duration_upper": bin_def["upper"],
                "duration_upper_inclusive": bin_def["upper_inclusive"],
            },
            bonafide_pool="same_partition",
            partition="all",
        ))

    return slices


def _is_text(value: Any) -> bool:
    return isinstance(value, str) and value.strip() != ""


def _is_text_list(value: Any) -> bool:
    return isinstance(value, list) and bool(value) and all(_is_text(v) for v in value)


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and not set(value) - set("0123456789abcdef")


def _names_dataset(clip_filter: Mapping[str, Any]) -> bool:
    """Whether a tag filter limits both classes to named datasets."""

    return "source" in clip_filter.get("where", {})


def _filter_identity(clip_filter: Mapping[str, Any]) -> str:
    """The clips a tag filter selects, written the same way for any value order."""

    return json.dumps(
        {
            key: {field: sorted(set(v)) for field, v in value.items()}
            if isinstance(value, Mapping)
            else sorted(set(value))
            for key, value in clip_filter.items()
        },
        sort_keys=True,
    )


def _check_tag_slice_set(
    slices: Sequence[SliceDefinition], primary_slice: Any
) -> None:
    """Refuse a set of tag slices where one name could stand for another's clips."""

    if not slices:
        raise ValueError("a tag-slice record needs at least one tag slice")
    by_id: dict[str, str] = {}
    by_filter: dict[str, str] = {}
    for s in slices:
        if not _is_text(s.slice_id):
            raise ValueError(f"slice_id must be a non-empty string, got {s.slice_id!r}")
        if s.slice_id in by_id:
            raise ValueError(f"duplicate slice_id: {s.slice_id!r}")
        identity = _filter_identity(s.clip_filter)
        if identity in by_filter:
            raise ValueError(
                f"slices {by_filter[identity]!r} and {s.slice_id!r} have the same filter"
            )
        by_id[s.slice_id] = identity
        by_filter[identity] = s.slice_id
    if primary_slice not in by_id:
        raise ValueError(f"primary_slice must name one of the tag slices, got {primary_slice!r}")
    primary = next(s for s in slices if s.slice_id == primary_slice)
    if not _names_dataset(primary.clip_filter):
        # Otherwise a forgotten filter reports pooled numbers as the main result.
        raise ValueError(
            f"primary_slice {primary_slice!r} needs a where that names the dataset"
        )


def _check_tag_record(record: FreezeRecord) -> None:
    """Check a loaded ``evaluation-v2`` record as strictly as one being built."""

    if not _is_sha256(record.clip_tags_sha256):
        raise ValueError("an evaluation-v2 record needs the 64-character clip_tags_sha256")
    for s in record.slices:
        where = f"slice {s.slice_id!r}"
        if s.partition != "evaluation" or s.bonafide_pool != "same_partition":
            raise ValueError(f"{where}: tag slices read the evaluation partition with no pool")
        unknown = sorted(set(s.clip_filter) - {*_TAG_FILTER_KEYS, "attack_ids"})
        if unknown:
            raise ValueError(f"{where}: unknown filter key(s) {unknown}")
        for key, value in s.clip_filter.items():
            if key == "attack_ids":
                valid = _is_text_list(value)
            else:
                valid = (
                    isinstance(value, dict)
                    and bool(value)
                    and not set(value) - set(_FIELDS_BY_FILTER_KEY[key])
                    and all(_is_text_list(v) for v in value.values())
                )
            if not valid:
                raise ValueError(f"{where}: {key} is empty or malformed")
        if "attack_ids" in s.clip_filter and not _names_dataset(s.clip_filter):
            raise ValueError(f"{where}: attack_ids needs a where that names the dataset")
    _check_tag_slice_set(record.slices, record.primary_slice)


def _build_tag_slices(config: dict[str, Any]) -> list[SliceDefinition]:
    """Slices that select on clip tags, checked against the declared values.

    ``where`` restricts both classes; ``spoof_where`` and ``attack_ids`` restrict
    spoof clips only. Every slice is read on the evaluation partition with no added
    bona fide pool, which would ignore ``where``.
    """

    mixed = [key for key in ("attack_groups", "duration_bins") if config.get(key)]
    if mixed:
        raise ValueError(
            f"a tag-slice spec declares its slices in tag_slices only, not {mixed}: "
            "other slices would pool the datasets of a combined manifest"
        )
    unknown = sorted(set(config) - _TAG_SPEC_KEYS)
    if unknown:
        raise ValueError(f"unknown setting(s) in a tag-slice spec: {unknown}")
    if config.get("version") != TAG_SLICE_SCHEMA_VERSION:
        raise ValueError(f"a tag-slice spec must say version: {TAG_SLICE_SCHEMA_VERSION}")
    if not _is_text_list(config.get("conditions")):
        raise ValueError("a tag-slice spec must list its conditions, such as [clean]")

    clip_tags = config.get("clip_tags")
    if not isinstance(clip_tags, dict) or not _is_sha256(clip_tags.get("sha256")):
        raise ValueError("clip_tags.sha256 must be the 64-character hash of the clip tags")
    allowed = clip_tags.get("values")
    if not isinstance(allowed, dict):
        raise ValueError("clip_tags.values must map each field to its values")
    unknown = sorted(set(allowed) - {*FILTER_FIELDS, "attack_id"})
    if unknown:
        raise ValueError(f"unknown clip_tags.values field(s): {unknown}")
    for field, values in allowed.items():
        if not _is_text_list(values):
            raise ValueError(
                f"clip_tags.values.{field} must be a list of non-empty strings; "
                "quote values such as no, null or 07"
            )
    if not isinstance(config["tag_slices"], list) or not config["tag_slices"]:
        raise ValueError("tag_slices must be a non-empty list")

    def check_values(slice_id: str, field: str, values: Any) -> list[str]:
        if not isinstance(values, list) or not values:
            raise ValueError(f"slice {slice_id!r}: {field} needs a non-empty list")
        undeclared = [v for v in values if v not in allowed.get(field, [])]
        if undeclared:
            raise ValueError(
                f"slice {slice_id!r}: {field} value(s) {undeclared} are not in clip_tags.values"
            )
        return list(values)

    slices: list[SliceDefinition] = []
    for entry in config["tag_slices"]:
        slice_id = entry["slice_id"]
        unknown = sorted(set(entry) - _TAG_SLICE_KEYS)
        if unknown:
            raise ValueError(f"slice {slice_id!r}: unknown key(s) {unknown}")

        clip_filter: dict[str, Any] = {}
        for key in _TAG_FILTER_KEYS:
            if key not in entry:
                continue
            wanted = entry[key]
            if not isinstance(wanted, dict) or not wanted:
                raise ValueError(f"slice {slice_id!r}: {key} needs a field-to-values mapping")
            unknown = sorted(set(wanted) - set(_FIELDS_BY_FILTER_KEY[key]))
            if unknown:
                raise ValueError(
                    f"slice {slice_id!r}: {key} takes only the fields "
                    f"{_FIELDS_BY_FILTER_KEY[key]}, not {unknown}"
                )
            clip_filter[key] = {
                field: check_values(slice_id, field, values) for field, values in wanted.items()
            }
        if "attack_ids" in entry:
            if not _names_dataset(clip_filter):
                raise ValueError(
                    f"slice {slice_id!r}: attack_ids needs a where that names the dataset"
                )
            clip_filter["attack_ids"] = check_values(slice_id, "attack_id", entry["attack_ids"])

        slices.append(SliceDefinition(
            slice_id=slice_id,
            description=entry.get("description", slice_id),
            clip_filter=clip_filter,
            bonafide_pool="same_partition",
            partition="evaluation",
        ))

    _check_tag_slice_set(slices, config.get("primary_slice"))
    return slices


class _UniqueKeyLoader(yaml.SafeLoader):
    """``safe_load`` keeps the last of two equal keys; this refuses them."""

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
        seen: set[Any] = set()
        for key_node, _value in node.value:
            if key_node.tag == "tag:yaml.org,2002:merge":
                continue
            key = self.construct_object(key_node, deep=True)
            if key in seen:
                raise ValueError(
                    f"duplicate key {key!r} at line {key_node.start_mark.line + 1}"
                )
            seen.add(key)
        return super().construct_mapping(node, deep=deep)


def load_evaluation_spec(path: Path) -> dict[str, Any]:
    with open(path) as fh:
        return yaml.load(fh, Loader=_UniqueKeyLoader)


def compute_config_hashes(config_dir: Path) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for config_file in sorted(config_dir.glob("*.yaml")):
        hashes[config_file.name] = _hash_file(config_file)
    return hashes


def _check_pins(record: FreezeRecord) -> None:
    values = [getattr(record, name) for name in _PIN_FIELDS]
    if all(value is None for value in values):
        if record.schema_version == TAG_SLICE_SCHEMA_VERSION:
            raise ValueError(f"an {TAG_SLICE_SCHEMA_VERSION} record needs {list(_PIN_FIELDS)}")
        return
    analysis, preprocessing, reservation = values
    if not (_is_sha256(analysis) and _is_text(preprocessing) and _is_sha256(reservation)):
        raise ValueError(f"a record holds all of {list(_PIN_FIELDS)} or none of them")


def check_bootstrap_settings(spec: BootstrapSpec) -> None:
    """Refuse settings under which a report would be written without intervals."""

    level, resamples, seed = spec.confidence_level, spec.n_resamples, spec.seed
    if isinstance(level, bool) or not isinstance(level, int | float) or not 0 < level < 1:
        raise ValueError(f"bootstrap confidence_level must be between 0 and 1, got {level!r}")
    if isinstance(resamples, bool) or not isinstance(resamples, int) or resamples < 1:
        raise ValueError(f"bootstrap n_resamples must be a positive integer, got {resamples!r}")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"bootstrap seed must be a non-negative integer, got {seed!r}")
    if (spec.resampling_unit, spec.method) != ("speaker_id", "percentile"):
        raise ValueError(
            "the report computes percentile intervals by speaker_id, not "
            f"{spec.method!r} by {spec.resampling_unit!r}"
        )


def create_draft(
    candidates: list[CandidateDeclaration],
    manifest_rows: Sequence[Mapping[str, Any]],
    config_dir: Path,
    *,
    preprocessing_fingerprint: str,
    reservation_record_sha256: str,
    evaluation_spec: dict[str, Any] | None = None,
    evaluation_spec_path: Path | None = None,
) -> FreezeRecord:
    if evaluation_spec is None:
        if evaluation_spec_path is None:
            evaluation_spec_path = config_dir / "evaluation_protocol.yaml"
        evaluation_spec = load_evaluation_spec(evaluation_spec_path)

    bootstrap_raw = evaluation_spec["bootstrap"]
    bootstrap = BootstrapSpec(
        confidence_level=bootstrap_raw["confidence_level"],
        n_resamples=bootstrap_raw["n_resamples"],
        seed=bootstrap_raw["seed"],
        resampling_unit=bootstrap_raw["resampling_unit"],
        method=bootstrap_raw["method"],
    )

    tag_only = [
        key for key in ("clip_tags", "primary_slice", "wiring_check") if key in evaluation_spec
    ]
    clip_tags_sha256 = primary_slice = None
    if "tag_slices" in evaluation_spec:
        schema_version = TAG_SLICE_SCHEMA_VERSION
        slices = _build_tag_slices(evaluation_spec)
        clip_tags_sha256 = evaluation_spec["clip_tags"]["sha256"]
        primary_slice = evaluation_spec["primary_slice"]
    elif tag_only or evaluation_spec.get("version") == TAG_SLICE_SCHEMA_VERSION:
        raise ValueError("this spec is for tag slices but has no tag_slices list")
    else:
        schema_version = EVALUATION_SCHEMA_VERSION
        slices = _build_slices_from_config(evaluation_spec)
        if not slices:
            raise ValueError("the spec declares no slices")
    conditions = list(evaluation_spec.get("conditions", ["clean"]))

    record = FreezeRecord(
        schema_version=schema_version,
        state=FreezeState.DRAFT.value,
        created_utc=_now_utc(),
        frozen_utc=None,
        scored_utc=None,
        reported_utc=None,
        candidates=candidates,
        slices=slices,
        conditions=conditions,
        manifest_hash=compute_manifest_hash(manifest_rows),
        config_hashes=compute_config_hashes(config_dir),
        bootstrap=bootstrap,
        metrics_version=METRICS_VERSION,
        score_direction=SCORE_DIRECTION,
        decision_rule=DECISION_RULE,
        git_commit=git_commit(),
        package_version=package_version(),
        clip_tags_sha256=clip_tags_sha256,
        primary_slice=primary_slice,
        analysis_fields_sha256=compute_analysis_fields_hash(manifest_rows),
        preprocessing_fingerprint=preprocessing_fingerprint,
        reservation_record_sha256=reservation_record_sha256,
    )

    check_bootstrap_settings(record.bootstrap)
    _validate_conventions(record)
    return record


def freeze_record(draft: FreezeRecord) -> FreezeRecord:
    if draft.state != FreezeState.DRAFT.value:
        raise ValueError(
            f"can only freeze a DRAFT record, got state={draft.state!r}"
        )
    _validate_conventions(draft)
    _check_pins(draft)
    if not draft.candidates:
        raise ValueError("cannot freeze a record with no candidates")

    return FreezeRecord(
        **{
            **asdict(draft),
            "state": FreezeState.FROZEN.value,
            "frozen_utc": _now_utc(),
            "candidates": draft.candidates,
            "slices": draft.slices,
            "bootstrap": draft.bootstrap,
        }
    )


def mark_scored(record: FreezeRecord, predictions_hash: str) -> FreezeRecord:
    if record.state != FreezeState.FROZEN.value:
        raise ValueError(
            f"can only mark a FROZEN record as scored, got state={record.state!r}"
        )
    _validate_conventions(record)
    return FreezeRecord(
        **{
            **asdict(record),
            "state": FreezeState.SCORED.value,
            "scored_utc": _now_utc(),
            "predictions_hash": predictions_hash,
            "candidates": record.candidates,
            "slices": record.slices,
            "bootstrap": record.bootstrap,
        }
    )


def mark_reported(record: FreezeRecord, report_hash: str) -> FreezeRecord:
    if record.state != FreezeState.SCORED.value:
        raise ValueError(
            f"can only mark a SCORED record as reported, got state={record.state!r}"
        )
    _validate_conventions(record)
    return FreezeRecord(
        **{
            **asdict(record),
            "state": FreezeState.REPORTED.value,
            "reported_utc": _now_utc(),
            "report_hash": report_hash,
            "candidates": record.candidates,
            "slices": record.slices,
            "bootstrap": record.bootstrap,
        }
    )


def validate_freeze_record(
    raw: Mapping[str, Any], *, allow_tag_slices: bool = False
) -> FreezeRecord:
    """Rebuild a record, refusing one this code or this caller cannot handle.

    An ``evaluation-v2`` record is loaded only with ``allow_tag_slices``, which a
    caller passes once it reads and checks the clip tags. Without that, a command
    would change the record's state and only then fail.
    """

    if raw.get("schema_version") not in _SUPPORTED_SCHEMA_VERSIONS:
        raise ValueError(
            f"unsupported schema_version: {raw.get('schema_version')!r}, "
            f"expected one of {_SUPPORTED_SCHEMA_VERSIONS}"
        )
    if raw["schema_version"] == TAG_SLICE_SCHEMA_VERSION and not allow_tag_slices:
        raise ValueError(
            f"this command cannot handle {TAG_SLICE_SCHEMA_VERSION} records yet: "
            "their report needs the clip tags"
        )
    # An unknown field would be dropped here and then lost when the record is saved.
    unknown = sorted(set(raw) - {field.name for field in fields(FreezeRecord)})
    if unknown:
        raise ValueError(f"unknown field(s) in the freeze record: {unknown}")
    try:
        state = FreezeState(raw["state"])
    except (KeyError, ValueError) as exc:
        raise ValueError(f"invalid state: {raw.get('state')!r}") from exc

    if raw["schema_version"] == TAG_SLICE_SCHEMA_VERSION and not _is_text_list(
        raw.get("conditions")
    ):
        raise ValueError("an evaluation-v2 record needs a list of conditions")

    candidates = [
        CandidateDeclaration(**c) for c in raw.get("candidates", [])
    ]
    slices = [
        SliceDefinition(**s) for s in raw.get("slices", [])
    ]
    bootstrap = BootstrapSpec(**raw["bootstrap"])
    if raw["schema_version"] == EVALUATION_SCHEMA_VERSION:
        tagged = [s.slice_id for s in slices if set(_TAG_FILTER_KEYS) & set(s.clip_filter)]
        if tagged or "clip_tags_sha256" in raw or "primary_slice" in raw:
            raise ValueError(
                "tag slices and tag fields need schema_version "
                f"{TAG_SLICE_SCHEMA_VERSION!r} (slices selecting on tags: {tagged})"
            )
        unknown = sorted({key for s in slices for key in s.clip_filter} - SLICE_FILTER_KEYS)
        if unknown:
            raise ValueError(f"unknown slice filter key(s): {unknown}")

    record = FreezeRecord(
        schema_version=raw["schema_version"],
        state=state.value,
        created_utc=raw["created_utc"],
        frozen_utc=raw.get("frozen_utc"),
        scored_utc=raw.get("scored_utc"),
        reported_utc=raw.get("reported_utc"),
        candidates=candidates,
        slices=slices,
        conditions=list(raw.get("conditions", [])),
        manifest_hash=raw["manifest_hash"],
        config_hashes=dict(raw.get("config_hashes", {})),
        bootstrap=bootstrap,
        metrics_version=raw["metrics_version"],
        score_direction=raw["score_direction"],
        decision_rule=raw["decision_rule"],
        git_commit=raw.get("git_commit", "unknown"),
        package_version=raw.get("package_version", "unknown"),
        predictions_hash=raw.get("predictions_hash"),
        report_hash=raw.get("report_hash"),
        clip_tags_sha256=raw.get("clip_tags_sha256"),
        primary_slice=raw.get("primary_slice"),
        analysis_fields_sha256=raw.get("analysis_fields_sha256"),
        preprocessing_fingerprint=raw.get("preprocessing_fingerprint"),
        reservation_record_sha256=raw.get("reservation_record_sha256"),
    )
    _check_pins(record)
    if record.schema_version == TAG_SLICE_SCHEMA_VERSION:
        _check_tag_record(record)
    _validate_conventions(record)
    return record


class FreezeMismatchError(ValueError):
    """What is about to be scored differs from what the record pinned."""

    def __init__(self, message: str, reason: str) -> None:
        super().__init__(message)
        self.reason = reason


def verify_manifest(record: FreezeRecord, manifest_rows: Sequence[Mapping[str, Any]]) -> None:
    """The manifest holds the frozen clips, and their frozen analysis fields."""

    current = compute_manifest_hash(manifest_rows)
    if current != record.manifest_hash:
        raise FreezeMismatchError(
            f"manifest hash mismatch: record={record.manifest_hash[:16]}…, "
            f"current={current[:16]}…",
            "manifest_hash_mismatch",
        )
    if record.analysis_fields_sha256 is None:
        return
    current = compute_analysis_fields_hash(manifest_rows)
    if current != record.analysis_fields_sha256:
        raise FreezeMismatchError(
            "attack, speaker, source or duration fields differ from the frozen manifest: "
            f"record={record.analysis_fields_sha256[:16]}…, current={current[:16]}…",
            "analysis_fields_mismatch",
        )


def verify_settings(record: FreezeRecord, config_dir: Path) -> None:
    """Every frozen settings file is present and unchanged."""

    unpinned = [name for name in REQUIRED_SETTINGS_FILES if name not in record.config_hashes]
    if unpinned:
        raise FreezeMismatchError(
            f"the record does not pin {unpinned}, which scoring reads", "settings_not_pinned"
        )
    current = compute_config_hashes(config_dir)
    for name, expected in record.config_hashes.items():
        actual = current.get(name)
        if actual is None:
            raise FreezeMismatchError(
                f"config file {name!r} missing from {config_dir}", "config_missing"
            )
        if actual != expected:
            raise FreezeMismatchError(
                f"config {name!r} hash mismatch: record={expected[:16]}…, "
                f"current={actual[:16]}…",
                "config_hash_mismatch",
            )


def verify_bundles(record: FreezeRecord, bundle_dir: Path) -> None:
    for candidate in record.candidates:
        candidate_dir = bundle_dir / candidate.candidate_id
        if not candidate_dir.is_dir():
            raise FreezeMismatchError(
                f"candidate bundle directory not found: {candidate_dir}", "bundle_not_found"
            )
        actual_hash = hash_directory(candidate_dir)
        if actual_hash != candidate.bundle_hash:
            raise FreezeMismatchError(
                f"bundle hash mismatch for {candidate.candidate_id!r}: "
                f"record={candidate.bundle_hash[:16]}…, "
                f"current={actual_hash[:16]}…",
                "bundle_hash_mismatch",
            )


def verify_freeze_against_artifacts(
    record: FreezeRecord,
    manifest_rows: Sequence[Mapping[str, Any]],
    config_dir: Path,
    bundle_dir: Path,
) -> None:
    verify_manifest(record, manifest_rows)
    verify_settings(record, config_dir)
    verify_bundles(record, bundle_dir)


def _content_hash(record_dict: dict) -> str:
    stable = {k: v for k, v in record_dict.items()
              if k not in ("created_utc", "frozen_utc", "scored_utc", "reported_utc")}
    return hashlib.sha256(
        json.dumps(stable, sort_keys=True).encode()
    ).hexdigest()


def save_freeze_record(record: FreezeRecord, path: Path) -> Path:
    data = record.as_dict()
    text = json.dumps(data, indent=2, sort_keys=True) + "\n"

    if path.exists():
        with open(path) as fh:
            existing = json.load(fh)
        existing_state = existing.get("state", "")
        new_state = record.state
        forward = list(_VALID_TRANSITIONS.items())
        is_forward = any(
            old.value == existing_state and new.value == new_state
            for old, new in forward
        )
        if existing_state == new_state:
            if _content_hash(existing) != _content_hash(data):
                raise ValueError(
                    f"refusing to overwrite {path.name} (state={existing_state!r}) "
                    "with different content; a frozen record is immutable"
                )
        elif not is_forward:
            raise ValueError(
                f"refusing to overwrite {path.name} (state={existing_state!r}) "
                f"with a record in state={new_state!r}; "
                "only idempotent rewrites or forward transitions are allowed"
            )

    path.parent.mkdir(parents=True, exist_ok=True)

    tmp = path.with_suffix(".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
    return path


def load_freeze_record(path: Path, *, allow_tag_slices: bool = False) -> FreezeRecord:
    with open(path) as fh:
        raw = json.load(fh)
    return validate_freeze_record(raw, allow_tag_slices=allow_tag_slices)
