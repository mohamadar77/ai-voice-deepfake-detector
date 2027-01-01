"""Command-line utilities for repository and environment validation."""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import functools
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
import platform
import re
import sqlite3
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from voice_detector import __version__
from voice_detector.config import load_config
from voice_detector.hashing import is_occupied, make_staging_dir
from voice_detector.manifest import (
    VALID_SPLITS,
    build_catalog_meta,
    build_la_manifest,
    compute_manifest_hash,
    git_commit,
    manifest_summary,
    package_version,
    read_manifest_sqlite,
    write_manifest_csv,
    write_manifest_sqlite,
)
from voice_detector.manifest import tracked_files_clean as _tracked_files_clean
from voice_detector.protocol import parse_protocol_file, summarize_protocol

if TYPE_CHECKING:
    # Annotations only. The reservation code is imported inside the commands that use
    # it, so `voice-detector serve` never loads it (#147, tests/test_serving_boundary.py).
    from voice_detector.reservation import ReservationPlan, ReservationSpec

_REQUIRED_IMPORTS = {
    "fastapi": "fastapi",
    "librosa": "librosa",
    "numpy": "numpy",
    "pandas": "pandas",
    "scikit-learn": "sklearn",
    "soundfile": "soundfile",
    "streamlit": "streamlit",
    "torch": "torch",
    "torchaudio": "torchaudio",
}


class _RequiredImportFailed(Exception):
    """A package that ``smoke`` requires is missing or fails to import."""

    def __init__(self, distribution: str, error_type: str) -> None:
        super().__init__(distribution)
        self.distribution = distribution
        self.error_type = error_type


def _required_import_versions() -> dict[str, str]:
    """Import every required package and return its installed version.

    Only ``smoke`` uses this. Run records use ``_dependency_versions``, which reads
    package metadata without importing anything (#152).
    """

    versions: dict[str, str] = {}
    for distribution, module in _REQUIRED_IMPORTS.items():
        try:
            importlib.import_module(module)
            versions[distribution] = importlib.metadata.version(distribution)
        except Exception as error:  # noqa: BLE001 - a broken native library is not an ImportError
            raise _RequiredImportFailed(distribution, type(error).__name__) from None
    return versions


def _smoke(config_path: Path) -> int:
    config = load_config(config_path)
    try:
        dependencies = _required_import_versions()
    except _RequiredImportFailed as failed:
        return _refuse(
            "required_import_failed",
            package=failed.distribution,
            error_type=failed.error_type,
        )
    payload = {
        "status": "ok",
        "package": "voice_detector",
        "package_version": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "project": config.name,
        "seed": config.seed,
        "paths": {
            "data_root": str(config.paths.data_root),
            "artifacts_root": str(config.paths.artifacts_root),
        },
        "dependencies": dependencies,
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def _protocol_audit(protocol_path: Path, official_split: str) -> int:
    entries = parse_protocol_file(protocol_path, official_split)
    summary = summarize_protocol(entries)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _build_manifest(
    la_root: Path,
    config_path: Path,
    out_dir: Path | None,
    *,
    dry_run: bool,
    allow_missing: bool,
    enforce_counts: bool,
) -> int:
    rows, summary = build_la_manifest(
        la_root,
        with_checksum=not dry_run,
        allow_missing=allow_missing,
        enforce_expected_counts=enforce_counts,
    )
    summary_json = json.dumps(summary, indent=2, sort_keys=True)
    if dry_run:
        print(summary_json)
        return 0

    if out_dir is None:
        out_dir = load_config(config_path).paths.artifacts_root / "manifest"
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = write_manifest_csv(rows, out_dir / "manifest.csv")
    meta = build_catalog_meta(summary, summary_json, with_checksum=True)
    db_path = write_manifest_sqlite(rows, out_dir / "manifest.sqlite", meta=meta)
    sidecar = out_dir / "manifest_summary.json"
    sidecar.write_text(summary_json, encoding="utf-8")

    print(
        json.dumps(
            {
                "manifest_hash": summary["manifest_hash"],
                "total_clips": summary["total_clips"],
                "outputs": {
                    "csv": str(csv_path),
                    "sqlite": str(db_path),
                    "summary_json": str(sidecar),
                },
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0



def _atomic_write_text(path: Path, text: str) -> Path:
    """Write ``text`` to ``path`` via a temporary file and one rename.

    The manifest costs hours to rebuild (121k SHA-256 hashes), so a failed
    rewrite must never leave a truncated catalog behind.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f"{path.name}.tmp")
    temp.write_text(text, encoding="utf-8")
    os.replace(temp, path)
    return path


def _refuse(reason: str, **fields: Any) -> int:
    """Print a refusal as JSON on stdout and return a non-zero exit code.

    Refusing is a normal outcome for a freeze, not a crash: the operator needs
    the reason and its evidence as data they can read and record, so every
    guard reports this way rather than raising.
    """

    payload = {"status": "refused", "reason": reason, **fields}
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 1


def _reservation_meta(
    record: Mapping[str, Any], record_sha256: str, *, forced: bool
) -> dict[str, str]:
    """The catalog's own description of the reservation record it satisfies.

    Always read from the record that is in force and from the hash of that
    record's exact bytes, so the catalog never cites a record that exists
    nowhere on disk.
    """

    spec = record["spec"]
    return {
        "reservation_schema_version": str(record["schema_version"]),
        "reservation_method": str(spec["method"]),
        "reservation_seed": str(spec["seed"]),
        "reservation_frozen_utc": str(record["frozen_utc"]),
        "reservation_manifest_hash_before": str(record["manifest_hash_before"]),
        "reservation_record_sha256": record_sha256,
        "reservation_forced": str(forced).lower(),
    }


# Provenance the catalog cites from the record in force. ``validate_frozen_record``
# checks the membership, schema version and rule but not these, so a record that
# lacks them has to be caught here rather than failing with a ``KeyError``.
_RECORD_PROVENANCE_KEYS = ("frozen_utc", "manifest_hash_before")
_INSPECT_HINT = "To inspect without touching the committed record, write to a scratch --record-out."


def _restore_blocker(
    record: Mapping[str, Any],
    plan: ReservationPlan,
    spec: ReservationSpec,
    record_out: Path,
) -> tuple[str, dict[str, Any]] | None:
    """Why a committed record that agrees on membership still cannot be kept as it is.

    A restore keeps the record byte-for-byte, so the record has to describe what
    this run would freeze: the same manifest, the same reservation rule and the
    provenance fields the catalog will cite. Returns the refusal reason and its
    evidence, or ``None`` when the record can be kept.
    """

    recorded_after = record.get("manifest_hash_after")
    if recorded_after != plan.manifest_hash_after:
        return "record_manifest_mismatch", {
            "record": str(record_out),
            "committed_manifest_hash_after": recorded_after,
            "derived_manifest_hash_after": plan.manifest_hash_after,
            "hint": (
                "the committed record freezes this membership against a different manifest "
                "than the one in this catalog, so the catalog is not the one it was frozen "
                "against. Rebuild the manifest from the same inputs, or pass --force with a "
                "recorded decision to rewrite the committed record with this manifest's "
                f"hashes. {_INSPECT_HINT}"
            ),
        }
    current_spec = json.loads(json.dumps(spec.as_dict()))
    if record.get("spec") != current_spec:
        return "record_spec_mismatch", {
            "record": str(record_out),
            "committed_spec": record.get("spec"),
            "current_spec": current_spec,
            "hint": (
                "the committed record was frozen under a different reservation "
                "specification than the one in the config, although both derive the same "
                "membership. Restore the config from Git or, if the specification really "
                "changed, pass --force with a recorded decision to rewrite the committed "
                f"record. {_INSPECT_HINT}"
            ),
        }
    missing = [
        key
        for key in _RECORD_PROVENANCE_KEYS
        if not isinstance(record.get(key), str) or not record[key]
    ]
    if missing:
        return "record_provenance_incomplete", {
            "record": str(record_out),
            "missing": missing,
            "hint": (
                "the committed record lacks provenance fields the catalog would cite, so it "
                "cannot be kept as it is. Restore it from Git; --force rewrites it with this "
                f"run's provenance. {_INSPECT_HINT}"
            ),
        }
    return None


def _reserve_development(
    manifest_dir: Path | None,
    config_path: Path,
    reservation_config: Path,
    record_out: Path,
    *,
    note: str | None,
    dry_run: bool,
    force: bool,
) -> int:
    """Freeze the speaker-grouped development reservation (#31).

    Reads the built manifest catalog, derives the deterministic membership,
    refuses to write unless coverage holds, then rewrites the manifest with the
    ``development_role`` column and writes the committed frozen record.

    Two independent guards must agree before an existing membership can move:
    the committed record at ``record_out``, which is authoritative and is the
    only one that survives a manifest rebuild, and the manifest's own role
    column. Either disagreement refuses without ``--force``, because moving a
    protocol boundary that tuning may already depend on cannot be undone.

    A committed record that already freezes exactly this membership against
    exactly this manifest (same ``manifest_hash_after``) and under exactly this
    reservation rule is a *restore*: the record is kept byte-for-byte, because
    its freeze time, commit and hashes are provenance that a routine re-run must
    not replace (#56). The catalog is still re-stamped with the roles, and the
    catalog's own reservation metadata cites that record. A record that agrees
    on membership but names a different manifest or rule, or lacks the
    provenance the catalog would cite, is refused, and only ``--force`` rewrites
    a committed record.
    """

    from voice_detector.reservation import (
        build_reservation_record,
        load_reservation_spec,
        parse_frozen_record,
        plan_reservation,
        verify_frozen_reservation,
    )

    spec = load_reservation_spec(reservation_config)
    if manifest_dir is None:
        manifest_dir = load_config(config_path).paths.artifacts_root / "manifest"
    catalog_path = manifest_dir / "manifest.sqlite"

    rows, meta = read_manifest_sqlite(catalog_path)
    if not rows:
        return _refuse(
            "empty_catalog",
            catalog=str(catalog_path),
            hint="this catalog holds no clips; rebuild it with build-manifest",
        )

    recorded_hash = meta.get("manifest_hash")
    actual_hash = compute_manifest_hash(rows)
    if not recorded_hash:
        # An absent catalog_meta means the drift check has nothing to compare
        # against, so proceeding would freeze against an unverifiable catalog.
        if not force:
            return _refuse(
                "catalog_provenance_missing",
                catalog=str(catalog_path),
                recomputed_manifest_hash=actual_hash,
                hint=(
                    "this catalog carries no recorded manifest_hash, so neither its build "
                    "commit nor its checksum coverage can be verified. Rebuild it with "
                    "build-manifest, or pass --force to freeze against an unverified catalog"
                ),
            )
    elif recorded_hash != actual_hash:
        return _refuse(
            "catalog_hash_mismatch",
            catalog=str(catalog_path),
            recorded_manifest_hash=recorded_hash,
            recomputed_manifest_hash=actual_hash,
            hint="rebuild the manifest; this catalog's rows no longer match its meta",
        )

    # A role column that cannot be read back as a speaker-grouped reservation
    # (half-written, or holding a value outside the contract) is a refusal with
    # evidence rather than a traceback; --force plans over it to repair it.
    overrode_inconsistent: str | None = None
    try:
        plan = plan_reservation(rows, spec)
    except ValueError as error:
        if not force:
            return _refuse(
                "inconsistent_existing_reservation",
                error=str(error),
                hint=(
                    "the manifest's development_role column is not a readable "
                    "speaker-grouped reservation; pass --force to overwrite it with a "
                    "recorded decision, or rebuild the manifest"
                ),
            )
        overrode_inconsistent = str(error)
        try:
            plan = plan_reservation(rows, spec, ignore_existing=True)
        except ValueError as fatal:
            return _refuse(
                "unusable_manifest",
                error=str(fatal),
                hint="this manifest cannot carry a speaker-grouped reservation at all",
            )

    record = build_reservation_record(plan, note=note)

    if not plan.coverage.ok:
        return _refuse(
            "coverage_failed",
            failures=list(plan.coverage.failures),
            hint=(
                "adjust threshold_fraction in the reservation config -- never the "
                "rule -- and record why"
            ),
            record=record,
        )

    # The committed record outranks the manifest. The manifest is rebuildable
    # and Git-ignored, so after a rebuild it carries no roles to disagree with:
    # without this check a re-run could not tell a first freeze from a silent
    # re-freeze under an edited fraction.
    committed: dict[str, str] | None = None
    committed_record: dict[str, Any] | None = None
    committed_bytes: bytes | None = None
    if record_out.is_file():
        try:
            committed_bytes = record_out.read_bytes()
            committed_record, committed = parse_frozen_record(
                committed_bytes.decode("utf-8"), source=str(record_out)
            )
        except (OSError, ValueError) as error:
            return _refuse(
                "unreadable_frozen_record",
                record=str(record_out),
                error=str(error),
                hint=(
                    "this file is the authoritative membership and it does not validate; "
                    "restore it from Git rather than overwriting it"
                ),
            )
        if committed != plan.assignment and not force:
            return _refuse(
                "record_disagrees",
                record=str(record_out),
                committed_assignment=committed,
                proposed_assignment=plan.assignment,
                hint=(
                    "a membership is already frozen and committed, and this run derives a "
                    "different one -- check whether the reservation config changed. "
                    "Re-freezing moves a protocol boundary any completed tuning rests on; "
                    "pass --force only with a recorded decision"
                ),
            )

    # A committed record that already freezes exactly this membership against
    # exactly this manifest, under exactly this rule, stays authoritative and is
    # not rewritten (#56). The membership alone is not enough: a record that
    # names a different manifest or rule no longer describes what is being
    # stamped, and replacing it quietly would replace its provenance, so that
    # needs the same explicit override.
    restored: tuple[dict[str, Any], bytes] | None = None
    if (
        committed_record is not None
        and committed_bytes is not None
        and committed == plan.assignment
    ):
        blocker = _restore_blocker(committed_record, plan, spec, record_out)
        if blocker is None:
            restored = (committed_record, committed_bytes)
        elif not force:
            reason, evidence = blocker
            return _refuse(reason, **evidence)

    if plan.conflicts_with_existing and not force:
        return _refuse(
            "already_frozen_differently",
            existing_assignment=plan.previous_assignment,
            proposed_assignment=plan.assignment,
            hint=(
                "this manifest already carries a different reservation; re-freezing "
                "moves a protocol boundary. Pass --force only with a recorded decision"
            ),
        )

    summary = manifest_summary(
        plan.rows, manifest_hash=plan.manifest_hash_after, missing=[],
        expected_counts_enforced=meta.get("expected_counts_enforced") == "true",
    )
    summary_json = json.dumps(summary, indent=2, sort_keys=True)
    # The record in force: the committed one, byte-for-byte, on a restore; the
    # freshly built one on a first freeze or a forced re-freeze.
    if restored is None:
        record_in_force = record
        record_bytes = json.dumps(record, indent=2, sort_keys=True).encode("utf-8")
    else:
        record_in_force, record_bytes = restored
    record_text = record_bytes.decode("utf-8")
    record_sha256 = hashlib.sha256(record_bytes).hexdigest()

    if dry_run:
        print(record_text)
        return 0

    # Keep the original build provenance. When the catalog carried none, record
    # that it is unknown rather than asserting a checksum coverage, build time
    # and commit this run cannot vouch for.
    if meta:
        new_meta = dict(meta)
    else:
        new_meta = {
            "with_checksum": "unknown",
            "build_provenance": "unknown",
            "build_provenance_note": (
                "this catalog carried no catalog_meta when the reservation was frozen; its "
                "build commit, build time and checksum coverage are unknown"
            ),
        }
    # A restore never clears an override the catalog already records.
    forced = force or (restored is not None and meta.get("reservation_forced") == "true")
    new_meta.update(
        {
            "manifest_hash": plan.manifest_hash_after,
            "summary_json": summary_json,
            **_reservation_meta(record_in_force, record_sha256, forced=forced),
        }
    )
    if overrode_inconsistent:
        new_meta["reservation_overrode_inconsistent_column"] = overrode_inconsistent

    # ``local_path`` follows the catalog that was read, so a freeze never adds
    # an all-null column to a catalog that was built without one.
    include_local_path = "local_path" in rows[0]
    csv_temp = manifest_dir / "manifest.csv.tmp"
    db_temp = manifest_dir / "manifest.sqlite.tmp"
    write_manifest_csv(plan.rows, csv_temp)
    write_manifest_sqlite(
        plan.rows, db_temp, meta=new_meta, include_local_path=include_local_path
    )

    # Self-check the staged catalog *before* the point of no return, so a
    # failure leaves every committed artifact untouched.
    staged_rows, _ = read_manifest_sqlite(db_temp)
    try:
        verify_frozen_reservation(staged_rows, record_in_force)
    except ValueError as error:
        csv_temp.unlink(missing_ok=True)
        db_temp.unlink(missing_ok=True)
        return _refuse(
            "self_check_failed",
            error=str(error),
            hint="nothing was written; the staged catalog did not satisfy its own record",
        )

    # SQLite is the authoritative input for later slices, so it moves first: an
    # interruption leaves the CSV stale rather than ahead of the catalog.
    os.replace(db_temp, catalog_path)
    os.replace(csv_temp, manifest_dir / "manifest.csv")
    _atomic_write_text(manifest_dir / "manifest_summary.json", summary_json)
    _atomic_write_text(manifest_dir / "dev_reservation_frozen.json", record_text)
    if restored is None:
        _atomic_write_text(record_out, record_text)

    matched_record = None if committed is None else committed == plan.assignment
    payload: dict[str, Any] = {
        "status": "frozen",
        "changed": not plan.already_frozen,
        "matched_committed_record": matched_record,
        "record_preserved": restored is not None,
        "forced": force,
        "manifest_hash_before": plan.manifest_hash_before,
        "manifest_hash_after": plan.manifest_hash_after,
        "n_speakers": record["n_speakers"],
        "speakers": record["speakers"],
        "outputs": {
            "csv": str(manifest_dir / "manifest.csv"),
            "sqlite": str(catalog_path),
            "summary_json": str(manifest_dir / "manifest_summary.json"),
            "frozen_record": str(record_out),
        },
        # Nothing to commit when the committed record was kept as it was.
        "commit_this": None if restored is not None else str(record_out),
    }
    if restored is not None and note:
        payload["note_ignored"] = (
            "the committed record was kept byte-for-byte, so --note was not stored"
        )
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def _extract_features(
    manifest_dir: Path | None,
    config_path: Path,
    splits: Sequence[str],
    out_dir: Path | None,
    *,
    force: bool,
    dry_run: bool,
) -> int:
    """Extract and cache pooled MFCC features for the requested splits (#7).

    Features come from the one shared preprocessing path, so offline and served
    features cannot diverge. The cache is role-independent (see features.py), so
    the #31 reservation freeze does not invalidate it. The evaluation split is
    refused here: extracting its features belongs to the locked #35 flow, never
    an ad-hoc run.
    """

    # Imported lazily: features -> preprocessing -> librosa, which the host and
    # CI have but the dataset-free laptop runs do not. Keeping the import here
    # lets smoke/build-manifest/reserve-development stay importable without it.
    import time

    from voice_detector.features import (
        FEATURE_SCHEMA_VERSION,
        cache_path,
        extract_split_features,
        feature_cache_key,
        load_cached_if_fresh,
        write_split_features,
    )
    from voice_detector.preprocessing import PreprocessingConfig

    requested = list(dict.fromkeys(splits))  # de-duplicate, keep order
    if "evaluation" in requested:
        return _refuse(
            "evaluation_is_locked",
            hint=(
                "the evaluation partition is locked; its features are extracted only inside "
                "the frozen #35 evaluation flow, never by extract-features. Request "
                "train/development only"
            ),
        )
    unknown = [split for split in requested if split not in VALID_SPLITS]
    if unknown:
        return _refuse(
            "unknown_split",
            unknown=unknown,
            valid=sorted(VALID_SPLITS - {"evaluation"}),
            hint="request one or more of train, development",
        )

    config = load_config(config_path)
    pre_config = PreprocessingConfig.from_mapping(config.raw)
    if manifest_dir is None:
        manifest_dir = config.paths.artifacts_root / "manifest"
    if out_dir is None:
        out_dir = config.paths.artifacts_root / "features"
    catalog_path = manifest_dir / "manifest.sqlite"

    rows, meta = read_manifest_sqlite(catalog_path)
    if not rows:
        return _refuse(
            "empty_catalog",
            catalog=str(catalog_path),
            hint="this catalog holds no clips; rebuild it with build-manifest",
        )
    manifest_hash = meta.get("manifest_hash") or compute_manifest_hash(rows)

    by_split: dict[str, list[dict[str, Any]]] = {split: [] for split in requested}
    for row in rows:
        split = str(row["official_split"])
        if split in by_split:
            by_split[split].append(row)

    results: list[dict[str, Any]] = []
    for split in requested:
        split_rows = by_split[split]
        if not split_rows:
            return _refuse(
                "split_absent_from_manifest",
                split=split,
                catalog=str(catalog_path),
                hint="the manifest has no clips for this split; rebuild it",
            )
        destination = cache_path(out_dir, split)
        key = feature_cache_key(split_rows, pre_config)
        if dry_run:
            fresh = load_cached_if_fresh(split_rows, pre_config, destination) is not None
            results.append(
                {
                    "split": split,
                    "n_clips": len(split_rows),
                    "cache_key": key,
                    "output": str(destination),
                    "cache_fresh": fresh,
                    "would_reuse": fresh and not force,
                }
            )
            continue

        reused = None if force else load_cached_if_fresh(split_rows, pre_config, destination)
        if reused is not None:
            results.append(
                {
                    "split": split,
                    "reused_cache": True,
                    "n_clips": reused.n_clips,
                    "n_windows": reused.n_windows,
                    "feature_dim": reused.feature_dim,
                    "cache_key": reused.cache_key,
                    "output": str(destination),
                    "cache_bytes": destination.stat().st_size,
                }
            )
            continue

        started = time.perf_counter()
        extracted = extract_split_features(split_rows, pre_config, manifest_hash=manifest_hash)
        elapsed = time.perf_counter() - started
        write_split_features(extracted, destination)
        results.append(
            {
                "split": split,
                "reused_cache": False,
                "n_clips": extracted.n_clips,
                "n_windows": extracted.n_windows,
                "feature_dim": extracted.feature_dim,
                "cache_key": extracted.cache_key,
                "output": str(destination),
                "cache_bytes": destination.stat().st_size,
                "elapsed_seconds": round(elapsed, 3),
            }
        )

    payload = {
        "status": "planned" if dry_run else "extracted",
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "preprocessing_version": pre_config.version,
        "manifest_hash": manifest_hash,
        "git_commit": git_commit(),
        "package_version": package_version(),
        "splits": results,
    }
    payload_json = json.dumps(payload, indent=2, sort_keys=True)
    if not dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write_text(out_dir / "features_summary.json", payload_json)
    print(payload_json)
    return 0


def _eval_freeze(
    manifest_dir: Path | None,
    config_path: Path,
    evaluation_config_path: Path,
    bundle_dirs: list[Path],
    out_path: Path,
    *,
    dry_run: bool,
    reservation_record_path: Path,
    expect_candidates_path: Path | None = None,
) -> int:
    """Create and freeze an evaluation protocol record (#35).

    Lazy imports keep cli.py importable without yaml on dataset-free runs.
    """

    import yaml

    from voice_detector.evaluation import (
        CandidateDeclaration,
        create_draft,
        freeze_record,
        hash_directory,
        save_freeze_record,
    )
    from voice_detector.reservation import parse_frozen_record

    config = load_config(config_path)
    if manifest_dir is None:
        manifest_dir = config.paths.artifacts_root / "manifest"
    catalog_path = manifest_dir / "manifest.sqlite"

    rows, meta = read_manifest_sqlite(catalog_path)
    if not rows:
        return _refuse(
            "empty_catalog",
            catalog=str(catalog_path),
            hint="rebuild the manifest with build-manifest",
        )

    from voice_detector.eval_preflight import (
        check_declared_values,
        check_expected_candidates,
        check_slices,
        check_tags,
        check_tags_unused,
        load_wiring_check,
        read_tags,
    )
    from voice_detector.eval_scoring import (
        BundleProvenanceError,
        ScoringPreflightError,
        UnsupportedModelFamily,
        check_bundle_files,
        check_bundle_provenance,
        check_mel_matches_study,
        check_reservation_coverage,
        check_scoring_settings,
        describe_bundle,
    )
    from voice_detector.evaluation import (
        REQUIRED_SETTINGS_FILES,
        TAG_SLICE_SCHEMA_VERSION,
        FreezeMismatchError,
        load_evaluation_spec,
        load_freeze_record,
    )
    from voice_detector.features import preprocessing_fingerprint
    from voice_detector.preprocessing import PREPROCESSING_VERSION, PreprocessingConfig
    from voice_detector.reservation import extract_role_assignment

    expected = expected_sha256 = None
    if expect_candidates_path is not None:
        try:
            expected = load_freeze_record(expect_candidates_path)
            expected_sha256 = hashlib.sha256(Path(expect_candidates_path).read_bytes()).hexdigest()
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            return _refuse(
                "expected_record_invalid",
                record=str(expect_candidates_path),
                detail=f"{type(exc).__name__}: {exc}",
            )
    # A bundle that names no training data is accepted only as one of these.
    accepted_hashes = [] if expected is None else [c.bundle_hash for c in expected.candidates]

    config_dir = Path(evaluation_config_path).parent
    missing = [name for name in REQUIRED_SETTINGS_FILES if not (config_dir / name).is_file()]
    if missing or Path(evaluation_config_path).name != "evaluation_protocol.yaml":
        return _refuse(
            "settings_not_pinned",
            missing=missing,
            evaluation_config=str(evaluation_config_path),
            hint="--evaluation-config must be the evaluation_protocol.yaml that scoring reads, "
            "beside its robustness_spec.yaml",
        )

    if not Path(reservation_record_path).is_file():
        return _refuse("reservation_record_not_found", record=str(reservation_record_path))
    reservation_bytes = Path(reservation_record_path).read_bytes()
    reservation_sha256 = hashlib.sha256(reservation_bytes).hexdigest()
    try:
        reservation, assignment = parse_frozen_record(
            reservation_bytes.decode("utf-8"), source=str(reservation_record_path)
        )
        check_reservation_coverage(reservation)
        catalog_roles = extract_role_assignment(rows)
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        return _refuse("reservation_invalid", detail=f"{type(exc).__name__}: {exc}")
    if catalog_roles != assignment:
        return _refuse(
            "reservation_mismatch",
            speakers=sorted(
                speaker
                for speaker in set(assignment) | set(catalog_roles)
                if assignment.get(speaker) != catalog_roles.get(speaker)
            ),
            hint="the catalog's development roles must be the frozen record's",
        )

    study_config: dict[str, Any] = {}
    study_path = Path(evaluation_config_path).parent / "cnn_study.yaml"
    if study_path.is_file():
        study_config = yaml.safe_load(study_path.read_text(encoding="utf-8")) or {}

    candidates: list[CandidateDeclaration] = []
    for bundle_dir in bundle_dirs:
        if not bundle_dir.is_dir():
            return _refuse(
                "bundle_not_found",
                bundle=str(bundle_dir),
                hint="each --bundle must be a directory containing a run record and model",
            )
        try:
            descriptor = describe_bundle(bundle_dir)
            check_mel_matches_study(descriptor, study_config)
            check_bundle_files(descriptor, bundle_dir)
        except (ScoringPreflightError, UnsupportedModelFamily) as exc:
            return _refuse("bundle_invalid", bundle=str(bundle_dir), detail=str(exc))
        expected_dir = Path(config.paths.artifacts_root) / descriptor.candidate_id
        if bundle_dir.resolve() != expected_dir.resolve():
            return _refuse(
                "bundle_outside_artifacts_root",
                bundle=str(bundle_dir),
                expected=str(expected_dir),
                hint="eval-score resolves bundles as <artifacts_root>/<candidate_id>; "
                "copy the bundle there before freezing",
            )
        if any(c.candidate_id == descriptor.candidate_id for c in candidates):
            return _refuse("duplicate_candidate", candidate=descriptor.candidate_id)
        try:
            check_bundle_provenance(
                descriptor,
                reservation,
                reservation_sha256,
                preprocessing_version=PREPROCESSING_VERSION,
                bundle_hash=hash_directory(bundle_dir),
                accepted_hashes=accepted_hashes,
            )
        except BundleProvenanceError as exc:
            return _refuse(exc.reason, bundle=str(bundle_dir), detail=str(exc))
        candidates.append(CandidateDeclaration(
            candidate_id=descriptor.candidate_id,
            model_family=descriptor.model_family,
            bundle_hash=hash_directory(bundle_dir),
            threshold=descriptor.threshold,
            seed=descriptor.seed,
            run_label=descriptor.run_label,
            aggregation_rule=descriptor.aggregation_rule,
        ))

    if not candidates:
        return _refuse(
            "no_candidates",
            hint="provide at least one --bundle directory",
        )

    preflight: dict[str, Any] | None = None
    try:
        if expected is not None:
            check_expected_candidates(candidates, expected.candidates)
        evaluation_spec = load_evaluation_spec(Path(evaluation_config_path))
        if not isinstance(evaluation_spec, dict):
            raise ValueError(f"{evaluation_config_path} must hold a mapping of settings")
        check_scoring_settings(
            evaluation_spec, config_dir, evaluation_spec.get("conditions", ["clean"])
        )
        draft = create_draft(
            candidates,
            rows,
            config_dir,
            preprocessing_fingerprint=preprocessing_fingerprint(
                PreprocessingConfig.from_mapping(config.raw)
            ),
            reservation_record_sha256=reservation_sha256,
            evaluation_spec=evaluation_spec,
        )
        if draft.schema_version == TAG_SLICE_SCHEMA_VERSION:
            tags = read_tags(catalog_path)
            check_tags(rows, tags, str(draft.clip_tags_sha256))
            check_declared_values(evaluation_spec, tags)
            slices = check_slices(
                draft.slices, draft.primary_slice, draft.bootstrap, rows, tags
            )
            wiring = load_wiring_check(evaluation_spec, draft, rows, tags)
            preflight = {
                "slices": slices,
                "wiring_check": None if wiring is None else dataclasses.asdict(wiring),
            }
        else:
            check_tags_unused(catalog_path)
    except FreezeMismatchError as exc:  # before ValueError, its parent class
        return _refuse(exc.reason, detail=str(exc))
    except ScoringPreflightError as exc:  # its ``reason`` is a refusal code
        return _refuse(exc.reason or "settings_invalid", detail=str(exc))
    except (ValueError, yaml.YAMLError) as exc:  # theirs, if any, is not one
        return _refuse("settings_invalid", detail=str(exc))

    # For the owner to compare before the record is committed.
    checked: dict[str, Any] = {} if preflight is None else {"preflight": preflight}
    if expected is not None:
        checked["expected_candidates"] = {
            "record": str(expect_candidates_path),
            "sha256": expected_sha256,
        }
    if dry_run:
        print(json.dumps({**draft.as_dict(), **checked}, indent=2, sort_keys=True))
        return 0

    frozen = freeze_record(draft)
    save_freeze_record(frozen, out_path)

    print(
        json.dumps(
            {
                "status": "frozen",
                "state": frozen.state,
                "n_candidates": len(frozen.candidates),
                "n_slices": len(frozen.slices),
                "n_conditions": len(frozen.conditions),
                "manifest_hash": frozen.manifest_hash,
                "output": str(out_path),
                **checked,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def _eval_score(*args: Any, **kwargs: Any) -> int:
    """``eval-score``; the ledger's lock is held until it returns."""

    with contextlib.ExitStack() as guard:
        return _run_eval_score(guard, *args, **kwargs)


def _run_eval_score(
    guard: contextlib.ExitStack,
    manifest_dir: Path | None,
    config_path: Path,
    freeze_record_path: Path,
    store_path: Path,
    partition: str,
    *,
    resume: bool = False,
    max_clips: int | None = None,
    torch_threads: int = 4,
    dev_store: Path | None = None,
    workers: int = 1,
    second_run_reason: str | None = None,
) -> int:
    """Score clips under all frozen conditions for every frozen candidate (#35).

    Refuses instead of skipping: an unsupported candidate, missing audio, an
    unknown condition or a non-empty store stops the run before any compute.
    Exits 0 only when the full candidate x condition x clip matrix is stored.
    A full development run must pass the dev parity gate after the clean
    condition; an evaluation run needs a development store with a passed parity
    under the same freeze record.

    Every evaluation run is claimed in the local ledger first (``eval_ledger``): a
    test set that was evaluated before is scored again only with
    ``second_run_reason``, and an interrupted run continues only into its own store.
    """

    from voice_detector.eval_ledger import (
        COMMIT_STARTED,
        COMPLETED,
        CONDITION_COMMITTED,
        RUN_ID_KEY,
        WIRING_FAILED,
        LedgerError,
        check_new_run,
        evaluation_checksums,
        find_resumed_run,
        open_ledger,
    )
    from voice_detector.eval_preflight import (
        WiringFailedError,
        load_wiring_check,
        open_record,
        run_wiring_check,
    )
    from voice_detector.eval_scoring import (
        ParallelConfig,
        ParityFailedError,
        ScoringPreflightError,
        StoreStateError,
        UnsupportedModelFamily,
        check_scoring_settings,
        check_store_for_report,
        check_store_provenance,
        decode_verified,
        describe_differences,
        dev_parity,
        load_scorers,
        parity_passed,
        production_worker_context,
        score_partition,
    )
    from voice_detector.evaluation import (
        FreezeMismatchError,
        freeze_identity_hash,
        load_evaluation_spec,
        verify_freeze_against_artifacts,
    )
    from voice_detector.features import preprocessing_fingerprint
    from voice_detector.manifest import code_state, resolve_local_path
    from voice_detector.prediction_store import (
        completed_pairs,
        get_metadata,
        set_metadata_once,
    )
    from voice_detector.preprocessing import PreprocessingConfig

    if second_run_reason is not None:
        from voice_detector.exploration import find_private_content

        private = find_private_content(second_run_reason)
        if partition != "evaluation" or resume or not second_run_reason.strip() or private:
            return _refuse(
                "second_run_reason_invalid",
                private_content=private,
                hint="a non-blank reason without IDs, paths or host names, for a new "
                "evaluation run, not with --resume",
            )
    if torch_threads < 1:
        return _refuse("invalid_torch_threads", torch_threads=torch_threads)
    if workers < 1 or workers > (os.cpu_count() or 1):
        return _refuse("invalid_workers", workers=workers, cpu_count=os.cpu_count())

    config = load_config(config_path)
    if manifest_dir is None:
        manifest_dir = config.paths.artifacts_root / "manifest"
    catalog_path = manifest_dir / "manifest.sqlite"
    if not catalog_path.is_file():
        return _refuse(
            "catalog_not_found",
            catalog=str(catalog_path),
            hint="rebuild the manifest with build-manifest",
        )

    rows, _meta = read_manifest_sqlite(catalog_path)
    if not rows:
        return _refuse(
            "empty_catalog",
            catalog=str(catalog_path),
            hint="rebuild the manifest with build-manifest",
        )

    try:
        record, tags = open_record(freeze_record_path, rows, catalog_path)
    except FreezeMismatchError as exc:  # before ValueError, its parent class
        return _refuse(exc.reason, detail=str(exc))
    except ValueError as exc:  # other errors may have a ``reason`` of their own
        return _refuse("record_invalid", detail=str(exc))
    if record.state != "FROZEN":
        return _refuse(
            "not_frozen",
            state=record.state,
            hint="the evaluation record must be in FROZEN state to score",
        )

    config_dir = Path(config_path).parent
    bundle_root = Path(config.paths.artifacts_root)
    candidate_ids = [c.candidate_id for c in record.candidates]
    dev_gate = partition == "development" and max_clips is None
    parity_report: dict[str, Any] | None = None
    wiring_report: dict[str, Any] | None = None
    summary = None
    error: Exception | None = None
    provenance: dict[str, str] | None = None
    ledger = run_id = None
    run_info_out: dict[str, Any] | None = None

    if partition == "evaluation" and record.analysis_fields_sha256 is None:
        return _refuse(
            "record_predates_checks",
            hint="this record pins no analysis fields, settings or reservation; freeze a new "
            "one. To re-score the v0.1.0 record use commit c4445f50 "
            "(docs/reproduction.md section 7)",
        )

    try:
        verify_freeze_against_artifacts(record, rows, config_dir, bundle_root)
        pre_config = PreprocessingConfig.from_mapping(config.raw)
        if record.preprocessing_fingerprint not in (None, preprocessing_fingerprint(pre_config)):
            raise FreezeMismatchError(
                "the audio and preprocessing settings in --config differ from the frozen ones: "
                f"frozen {record.preprocessing_fingerprint!r}, "
                f"got {preprocessing_fingerprint(pre_config)!r}",
                "preprocessing_settings_mismatch",
            )
        dev_meta: dict[str, str] = {}
        if partition == "evaluation":
            if dev_store is None:
                raise StoreStateError(
                    "scoring the evaluation partition needs --dev-store: a complete "
                    "development store with a passed parity under this freeze record",
                    reason="dev_store_required",
                )
            dev_meta = check_store_for_report(
                dev_store, record, partition="development", require_parity=True
            )
        evaluation_spec = load_evaluation_spec(config_dir / "evaluation_protocol.yaml")
        spec, tolerances = check_scoring_settings(
            evaluation_spec, config_dir, list(record.conditions)
        )
        wiring = None
        if tags is not None:
            wiring = load_wiring_check(evaluation_spec, record, rows, tags)
        ffmpeg = None
        if any(spec.conditions[c].get("transform") == "codec" for c in record.conditions):
            ffmpeg = _check_codec_tooling()
        state = code_state()
        provenance = _scoring_provenance(torch_threads, workers, state=state, ffmpeg=ffmpeg)
        if partition == "evaluation":
            if state.changed is None or state.changed:
                raise StoreStateError(
                    "evaluation scoring needs unchanged tracked files; changed: "
                    f"{list(state.changed) if state.changed is not None else 'git cannot say'}",
                    reason="tracked_files_changed",
                )
            check_store_provenance(
                dev_meta,
                commit=provenance["git_commit"],
                dependency_versions=provenance["dependency_versions"],
                require_clean=True,
            )
        elif provenance["tracked_clean"] != "true":
            print(
                "warning: tracked files differ from the commit, so this development store "
                "cannot unlock evaluation scoring",
                file=sys.stderr,
            )

        def check_code_unchanged() -> None:
            # Worker processes import parts of the package only when first needed.
            current = code_state()
            now = _scoring_provenance(
                torch_threads,
                workers,
                state=current,
                ffmpeg=None if ffmpeg is None else _check_codec_tooling(),
            )
            differences = describe_differences(provenance, now)
            if current.changed != state.changed:
                differences.append(f"changed files: {list(current.changed or ())}")
            if differences:
                raise StoreStateError(
                    "something changed while scoring, so this condition is not saved: "
                    + "; ".join(differences),
                    reason="code_changed_during_run",
                )

        if partition == "evaluation":
            identity = freeze_identity_hash(record)
            checksums = evaluation_checksums(rows)
            store_file = str(Path(store_path).resolve())
            ledger = guard.enter_context(open_ledger(create=True))
            if ledger.created:
                print(
                    f"note: no evaluation ledger yet at {ledger.path}; runs recorded "
                    "elsewhere are unknown to it",
                    file=sys.stderr,
                )
            exists = Path(store_path).exists()
            earlier: list[str] = []
            if resume:
                pairs, held_run = {}, None
                if exists:
                    try:
                        pairs = completed_pairs(store_path)
                        held_run = get_metadata(store_path).get(RUN_ID_KEY)
                    except sqlite3.DatabaseError as exc:
                        raise StoreStateError(
                            f"{store_path} is not a readable prediction store ({exc}); move "
                            "it aside and pass --resume again",
                            reason="store_unreadable",
                        ) from exc
                run_id = find_resumed_run(
                    ledger,
                    freeze_identity=identity,
                    store_path=store_file,
                    store_run_id=held_run,
                    store_conditions=len({condition for _, condition in pairs}),
                    store_exists=exists,
                ).run_id
            else:
                earlier = check_new_run(
                    ledger,
                    checksums,
                    freeze_identity=identity,
                    reason=second_run_reason,
                    store_exists=exists,
                )
            run_info_out = {
                "ledger": str(ledger.path),
                "ledger_created": ledger.created,
                "earlier": earlier,
            }

        def before_start() -> dict[str, str]:
            nonlocal run_id
            if ledger is None:
                return {}
            _check_store_writable(Path(store_path))  # before the run is claimed
            if run_id is None:
                run_id = ledger.claim(
                    checksums,
                    freeze_identity=identity,
                    manifest_hash=record.manifest_hash,
                    store_path=store_file,
                    reason=second_run_reason,
                    git_commit=provenance["git_commit"],
                )
            return {RUN_ID_KEY: run_id}

        def before_commit() -> None:
            check_code_unchanged()
            if ledger is not None:
                ledger.record(run_id, COMMIT_STARTED, {"store": store_file})

        def record_commit(condition: str) -> None:
            if ledger is None:
                return
            recorded = {
                e.detail.get("condition")
                for e in ledger.run(run_id).events
                if e.event == CONDITION_COMMITTED
            }
            if condition not in recorded:
                ledger.record(run_id, CONDITION_COMMITTED, {"condition": condition})

        _configure_torch(1 if workers > 1 else torch_threads)
        scorers = load_scorers(record, bundle_root, pre_config=pre_config)

        parallel = None
        if workers > 1:
            parallel = ParallelConfig(
                workers=workers,
                factory=functools.partial(
                    production_worker_context, record, bundle_root, pre_config, spec
                ),
            )

        def parity_gate(condition: str) -> None:
            nonlocal parity_report
            if not dev_gate or condition != "clean":
                return
            parity_report = dev_parity(store_path, bundle_root, candidate_ids, tolerances)
            if not parity_passed(parity_report):
                raise ParityFailedError("dev parity failed after the clean condition")
            set_metadata_once(store_path, "dev_parity", "passed")

        def wiring_gate(condition: str) -> None:
            nonlocal wiring_report
            if partition != "evaluation" or wiring is None or condition != wiring.condition:
                return
            assert tags is not None  # a wiring check is only loaded with tags
            wiring_report = run_wiring_check(store_path, record, tags, wiring)
            failed = sorted(c for c, r in wiring_report.items() if not r["within_tolerance"])
            if failed:
                if ledger is not None:
                    ledger.record(run_id, WIRING_FAILED)
                raise WiringFailedError(
                    f"the EER of slice {wiring.slice_id!r} is not near its known value "
                    f"for {failed}"
                )
            set_metadata_once(store_path, "wiring_check", "passed")

        def after_condition(condition: str) -> None:
            record_commit(condition)
            parity_gate(condition)
            wiring_gate(condition)

        summary = score_partition(
            rows,
            candidate_ids,
            list(record.conditions),
            scorers,
            spec,
            partition=partition,
            store_path=store_path,
            freeze_identity=freeze_identity_hash(record),
            decode=decode_verified,
            path_exists=lambda p: resolve_local_path(p).is_file(),
            resume=resume,
            max_clips=max_clips,
            parallel=parallel,
            provenance=provenance,
            before_start=before_start,
            before_commit=before_commit,
            after_condition=after_condition,
            progress=lambda message: print(message, file=sys.stderr),
        )
        if ledger is not None and summary.complete:
            completed = ledger.run(run_id).last(COMPLETED)
            if completed is None:
                ledger.record(run_id, COMPLETED, {"predictions_hash": summary.predictions_hash})
            elif completed.detail.get("predictions_hash") != summary.predictions_hash:
                raise LedgerError(
                    "the store changed since the run completed", "store_hash_mismatch"
                )
    except ParityFailedError as exc:
        error = exc
    except (ScoringPreflightError, StoreStateError, UnsupportedModelFamily, ValueError) as exc:
        error = exc
    except Exception as exc:
        error = exc
        _record_attempt_end(ledger, run_id, exc)
        _write_scoring_sidecar(
            config_path, store_path, torch_threads, resume, max_clips, summary, parity_report, exc,
            workers, provenance, wiring_report,
        )
        raise

    if error is not None:
        _record_attempt_end(ledger, run_id, error)
    sidecar = None
    if not isinstance(error, LedgerError):  # a ledger refusal ran nothing
        sidecar = _write_scoring_sidecar(
            config_path, store_path, torch_threads, resume, max_clips, summary, parity_report,
            error, workers, provenance, wiring_report,
        )
    if isinstance(error, WiringFailedError):
        return _refuse(
            "wiring_check_failed",
            detail=str(error),
            wiring_check=wiring_report,
            run_info=str(sidecar) if sidecar else None,
        )
    if isinstance(error, ParityFailedError):
        return _refuse(
            "parity_failed",
            detail=str(error),
            dev_parity=parity_report,
            run_info=str(sidecar) if sidecar else None,
        )
    if error is not None:
        return _refuse(
            getattr(error, "reason", "scoring_refused"),
            detail=str(error),
            type=type(error).__name__,
        )

    assert summary is not None
    if run_info_out is not None:
        run_info_out["run_id"] = run_id
    print(
        json.dumps(
            {
                "evaluation_run": run_info_out,
                "status": "scored" if summary.complete else "incomplete",
                **summary.as_dict(),
                "store": str(store_path),
                "run_info": str(sidecar) if sidecar else None,
                "dev_parity": parity_report,
                "wiring_check": wiring_report,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if summary.complete else 1


def _check_store_writable(store_path: Path) -> None:
    from voice_detector.eval_scoring import StoreStateError

    try:
        store_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=store_path.parent):
            pass
        if store_path.exists():
            with open(store_path, "r+b"):
                pass
    except OSError as exc:
        raise StoreStateError(
            f"cannot write a store at {store_path}: {type(exc).__name__}: {exc}",
            reason="store_unwritable",
        ) from exc


def _record_attempt_end(ledger: Any, run_id: str | None, error: Exception) -> None:
    """Note in the ledger that a claimed run's attempt stopped; the type only."""

    if ledger is None or run_id is None:
        return
    from voice_detector.eval_ledger import ATTEMPT_ENDED

    try:
        ledger.record(run_id, ATTEMPT_ENDED, {"error": type(error).__name__})
    except Exception as exc:  # the attempt's own error is the one to report
        print(f"warning: the ledger could not note this attempt: {exc}", file=sys.stderr)


def _write_scoring_sidecar(
    config_path: Path,
    store_path: Path,
    torch_threads: int,
    resume: bool,
    max_clips: int | None,
    summary: Any,
    parity_report: dict[str, Any] | None,
    error: Exception | None,
    workers: int = 1,
    provenance: dict[str, str] | None = None,
    wiring_report: dict[str, Any] | None = None,
) -> Path | None:
    """Write the scoring run record next to the store, also after a failed run."""

    if not Path(store_path).exists():
        return None
    run_info = _scoring_run_info(config_path, torch_threads, resume, max_clips, summary, workers)
    if provenance is not None:  # the values the store pins
        run_info["git_commit"] = provenance["git_commit"]
        run_info["dependency_versions"] = json.loads(provenance["dependency_versions"])
        run_info["tracked_clean"] = provenance["tracked_clean"]
    run_info["dev_parity"] = parity_report
    run_info["wiring_check"] = wiring_report
    run_info["error"] = None if error is None else f"{type(error).__name__}: {error}"
    sidecar = Path(store_path).with_name(
        f"{Path(store_path).stem}.scoring-run-{run_info['finished_utc'].replace(':', '')}.json"
    )
    sidecar.write_text(json.dumps(run_info, indent=2, sort_keys=True), encoding="utf-8")
    return sidecar


def _dependency_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for distribution in ("numpy", "scikit-learn", "librosa", "soundfile", "torch", "torchaudio"):
        try:
            versions[distribution] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            versions[distribution] = "not installed"
    return versions


def _scoring_provenance(
    torch_threads: int,
    workers: int = 1,
    *,
    state: Any = None,
    ffmpeg: str | None = None,
) -> dict[str, str]:
    """Values pinned in the prediction store; a resumed run must match them.

    Scores are a function of the clip and the numeric settings, not of the worker
    count, so ``workers`` is not pinned. Worker processes always run torch on one
    thread with the BLAS/OpenMP pools pinned to one, so the effective settings are
    pinned instead.
    """

    from voice_detector.manifest import code_state
    from voice_detector.runtime import scoring_library_versions

    state = code_state() if state is None else state
    clean = "unknown" if state.changed is None else str(not state.changed).lower()
    parallel = workers > 1
    return {
        "git_commit": state.commit,
        "dependency_versions": json.dumps(
            scoring_library_versions(ffmpeg=ffmpeg), sort_keys=True
        ),
        "tracked_clean": clean,
        "torch_threads": "1" if parallel else str(torch_threads),
        "blas_threads": "1" if parallel else "default",
    }


def _configure_torch(threads: int) -> None:
    """Fix torch execution settings for scoring; no-op when torch is absent."""

    from voice_detector.eval_scoring import configure_torch

    configure_torch(threads)


def _check_codec_tooling() -> str:
    """Fail early when ffmpeg or the libopus encoder is unavailable; its version."""

    import subprocess

    from voice_detector.augmentation import check_ffmpeg
    from voice_detector.eval_scoring import ScoringPreflightError

    try:
        version = check_ffmpeg()
    except Exception as exc:  # noqa: BLE001
        raise ScoringPreflightError(f"codec conditions need ffmpeg: {exc}") from exc
    encoders = subprocess.run(
        ["ffmpeg", "-hide_banner", "-encoders"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=30,
    ).stdout
    if "libopus" not in encoders:
        raise ScoringPreflightError("ffmpeg has no libopus encoder")
    return version


def _scoring_run_info(
    config_path: Path,
    torch_threads: int,
    resume: bool,
    max_clips: int | None,
    summary: Any,
    workers: int = 1,
) -> dict[str, Any]:
    """Environment and timing record for one scoring run (reproducibility)."""

    from datetime import UTC, datetime

    from voice_detector.manifest import git_commit, package_version

    versions = _dependency_versions()
    return {
        "finished_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "package_version": package_version(),
        "dependency_versions": versions,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "torch_threads": 1 if workers > 1 else torch_threads,
        "workers": workers,
        "resume": resume,
        "max_clips": max_clips,
        "config": str(config_path),
        "condition_seconds": summary.condition_seconds if summary else None,
        "diagnostics": summary.diagnostics if summary else None,
        "predictions_hash": summary.predictions_hash if summary else None,
        "complete": summary.complete if summary else False,
    }


def _has_an_interval(
    report: Mapping[str, Any], slices: Sequence[Any], primary_slice: str | None = None
) -> bool:
    """Whether the report has the intervals a locked report needs.

    With ``primary_slice``, every result must hold that slice once, with two finite
    bounds. Without it, one evaluation slice of one result is enough; development
    slices do not count, as they would hide a locked result without any.
    """

    def finite(entry: Mapping[str, Any]) -> bool:
        interval = entry.get("bootstrap_ci")
        return interval is not None and all(
            math.isfinite(interval[bound]) for bound in ("ci_lower", "ci_upper")
        )

    if primary_slice is not None:
        primary = [
            [entry for entry in result["slices"] if entry["slice_id"] == primary_slice]
            for result in report["results"]
        ]
        return bool(primary) and all(len(found) == 1 and finite(found[0]) for found in primary)
    locked = {s.slice_id for s in slices if s.partition == "evaluation"} or {
        s.slice_id for s in slices
    }
    return any(
        finite(entry)
        for result in report["results"]
        for entry in result["slices"]
        if entry["slice_id"] in locked
    )


def _check_report_code(
    freeze_record_path: Path, record: Any, eval_meta: Mapping[str, str]
) -> dict[str, Any]:
    """Refuse a locked report from changed code; return what the report should name.

    The report may come from a later, reviewed commit than the scores. The freeze
    record itself is left out of the changes: it is already SCORED when a report
    is run again after a crash.
    """

    from voice_detector.eval_scoring import StoreStateError
    from voice_detector.manifest import code_state
    from voice_detector.runtime import scoring_library_versions

    state = code_state()
    changed = None
    if state.changed is not None:
        try:
            record_name = (
                Path(freeze_record_path).resolve().relative_to(Path(state.root).resolve())
            ).as_posix()
        except (TypeError, ValueError):
            record_name = None
        changed = [name for name in state.changed if name != record_name]
    if changed is None or changed:
        raise StoreStateError(
            "the locked report needs unchanged tracked files; changed: "
            f"{changed if changed is not None else 'git cannot say'}",
            reason="tracked_files_changed",
        )
    scoring_commit = eval_meta.get("provenance_git_commit", "unknown")
    return {
        "scoring_git_commit": scoring_commit,
        "scoring_dependency_versions": json.loads(
            eval_meta.get("provenance_dependency_versions", "{}")
        ),
        "freeze_git_commit": record.git_commit,
        # The record is committed after it is frozen, so the commits normally differ.
        "scoring_commit_differs_from_freeze": scoring_commit != record.git_commit,
        "report_git_commit": state.commit,
        "report_library_versions": scoring_library_versions(),
    }


def _eval_report(*args: Any, **kwargs: Any) -> int:
    """``eval-report``; the ledger's lock is held until it returns."""

    with contextlib.ExitStack() as guard:
        return _run_eval_report(guard, *args, **kwargs)


def _run_eval_report(
    guard: contextlib.ExitStack,
    freeze_record_path: Path,
    store_path: Path,
    out_dir: Path,
    *,
    with_bootstrap: bool,
    dev_store: Path | None = None,
    workers: int = 1,
    manifest_dir: Path | None = None,
    evaluation_config_path: Path | None = None,
) -> int:
    """Generate the evaluation report from scored predictions (#35).

    Only a complete evaluation-partition store (plus a complete development
    store with a passed parity, for the development slices) advances the freeze
    record to SCORED and REPORTED. A development store yields a labelled
    rehearsal report and leaves the record untouched.

    A locked report needs the ledger that scored its store. The ledger is written
    before the record at each step, so it is what a re-run after a crash goes by.
    """

    from voice_detector.bootstrap import BootstrapSpec as BootSpec
    from voice_detector.eval_ledger import (
        REPORT_STARTED,
        REPORTED,
        RUN_ID_KEY,
        LedgerError,
        check_report,
        open_ledger,
        report_provenance,
    )
    from voice_detector.eval_preflight import (
        check_out_dir,
        check_report_target,
        check_store_clips,
        load_wiring_check,
        open_record,
    )
    from voice_detector.eval_report import _check_tags, compute_report_hash, generate_report
    from voice_detector.eval_scoring import (
        StoreStateError,
        check_store_for_report,
        check_store_provenance,
    )
    from voice_detector.evaluation import (
        FreezeMismatchError,
        check_bootstrap_settings,
        freeze_identity_hash,
        load_evaluation_spec,
        mark_reported,
        mark_scored,
        save_freeze_record,
        verify_manifest,
        verify_settings,
    )
    from voice_detector.prediction_store import (
        compute_predictions_hash,
        get_metadata,
        read_predictions,
    )

    if workers < 1 or workers > (os.cpu_count() or 1):
        return _refuse("invalid_workers", workers=workers, cpu_count=os.cpu_count())
    rows = catalog_path = None
    if manifest_dir is not None:
        catalog_path = Path(manifest_dir) / "manifest.sqlite"
        if not catalog_path.is_file():
            return _refuse(
                "catalog_not_found",
                catalog=str(catalog_path),
                hint="pass the folder that holds the frozen manifest.sqlite",
            )
        rows, _meta = read_manifest_sqlite(catalog_path)
    wiring = labels = None
    try:
        # A tag-slice record needs both options, whichever one is missing: without the
        # rows it is refused. Any other record needs the catalog alone to show it has
        # no tags.
        both = rows is not None and evaluation_config_path is not None
        record, tags = open_record(freeze_record_path, rows if both else None, catalog_path)
        if rows is not None:
            verify_manifest(record, rows)
        if evaluation_config_path is not None:
            settings_path = Path(evaluation_config_path)
            if settings_path.name != "evaluation_protocol.yaml":
                raise FreezeMismatchError(
                    "--evaluation-config must be the frozen evaluation_protocol.yaml",
                    "settings_not_pinned",
                )
            verify_settings(record, settings_path.parent)
            if tags is not None:
                spec = load_evaluation_spec(settings_path)
                wiring = load_wiring_check(spec, record, rows, tags)
                labels = {
                    str(row["clip_id"]): row["label"]
                    for row in rows
                    if row["official_split"] == "evaluation"
                }
    except FreezeMismatchError as exc:  # before ValueError, its parent class
        return _refuse(exc.reason, detail=str(exc))
    except ValueError as exc:  # other errors may have a ``reason`` of their own
        return _refuse("record_invalid", detail=str(exc))
    rows = None  # large, not used below, and the report may start worker processes
    if not Path(store_path).is_file():
        return _refuse("store_not_found", store=str(store_path))

    partition = get_metadata(store_path).get("partition")
    rehearsal = partition == "development"
    if partition == "evaluation" and not with_bootstrap:
        # REPORTED is final, so a locked report may not be written without intervals.
        return _refuse("bootstrap_required", hint="pass --bootstrap")
    if with_bootstrap:
        try:
            check_bootstrap_settings(record.bootstrap)
        except ValueError as exc:
            return _refuse("bootstrap_invalid", detail=str(exc))
    scoring: dict[str, Any] = {}
    ledger = run_id = None
    resumable = False
    out_name = str(Path(out_dir).resolve())
    try:
        if partition == "evaluation":
            if record.analysis_fields_sha256 is None:
                raise StoreStateError(
                    "this record pins no analysis fields, settings or reservation, so no "
                    "new locked report is written from it. To reproduce the v0.1.0 report "
                    "use commit c4445f50 (docs/reproduction.md section 7)",
                    reason="record_predates_checks",
                )
            ledger = open_ledger(create=False)
            if ledger is not None:
                guard.enter_context(ledger)
            eval_meta = check_store_for_report(store_path, record, partition="evaluation")
            if dev_store is None:
                raise StoreStateError(
                    "the locked report needs --dev-store for the development slices",
                    reason="dev_store_required",
                )
            dev_meta = check_store_for_report(
                dev_store, record, partition="development", require_parity=True
            )
            check_store_provenance(
                dev_meta,
                commit=eval_meta.get("provenance_git_commit", ""),
                dependency_versions=eval_meta.get("provenance_dependency_versions", ""),
                require_clean=True,
            )
            if eval_meta.get("provenance_tracked_clean") != "true":
                raise StoreStateError(
                    "the evaluation store was not scored from unchanged tracked files",
                    reason="provenance_mismatch",
                )
            scoring = _check_report_code(freeze_record_path, record, eval_meta)
            if wiring is not None and eval_meta.get("wiring_check") != "passed":
                raise StoreStateError(
                    f"{store_path} has no passed wiring check, which the settings declare",
                    reason="wiring_check_not_passed",
                )
            run_id = eval_meta.get(RUN_ID_KEY)
            run = None if ledger is None or run_id is None else ledger.run(run_id)
            if run is not None and not run.has(REPORTED):
                started = run.last(REPORT_STARTED)
                resumable = started is not None and started.detail.get("out_dir") == out_name
        elif rehearsal:
            check_store_for_report(store_path, record, partition="development")
            if dev_store is not None:
                raise StoreStateError(
                    "--dev-store is only used with an evaluation store",
                    reason="dev_store_not_allowed",
                )
        else:
            raise StoreStateError(
                f"store partition {partition!r} is neither development nor evaluation",
                reason="store_partition_unknown",
            )
        check_report_target(out_dir, record, rehearsal=rehearsal, resumable=resumable)
    except (LedgerError, StoreStateError, FreezeMismatchError) as exc:
        return _refuse(exc.reason, detail=str(exc))

    # Whatever can refuse the input comes before the record is saved as SCORED.
    predictions_hash = compute_predictions_hash(store_path)
    predictions = read_predictions(store_path)
    if tags is not None:
        try:
            _check_tags(record, predictions, tags)
        except ValueError as exc:
            return _refuse("clip_tags_disagree", detail=str(exc))
    try:
        if labels is not None and not rehearsal:
            check_store_clips(predictions, labels, record)
        check_out_dir(out_dir)
    except FreezeMismatchError as exc:
        return _refuse(exc.reason, detail=str(exc))
    run_report: dict[str, Any] = {}
    if not rehearsal:
        if record.state == "SCORED" and record.predictions_hash != predictions_hash:
            return _refuse(
                "store_hash_mismatch",
                hint="the record was scored from a different prediction store",
            )
        try:
            plan = check_report(
                ledger,
                store_run_id=run_id,
                freeze_identity=freeze_identity_hash(record),
                predictions_hash=predictions_hash,
                out_dir=out_name,
                record_state=record.state,
            )
        except LedgerError as exc:
            return _refuse(exc.reason, detail=str(exc))
        if record.state not in ("FROZEN", "SCORED"):
            return _refuse(
                "not_scored",
                state=record.state,
                hint="the evaluation record must be SCORED before generating a report",
            )
        if plan.reported_hash is not None:
            return _finish_recorded_report(
                record, freeze_record_path, out_dir, plan.reported_hash
            )
        ledger.record(
            run_id, REPORT_STARTED, {"out_dir": out_name, "predictions_hash": predictions_hash}
        )
        run_report = {"evaluation_run": report_provenance(ledger, ledger.run(run_id))}
        if record.state == "FROZEN":
            record = mark_scored(record, predictions_hash)
            save_freeze_record(record, freeze_record_path)

    dev_hash = None
    if dev_store is not None:
        predictions += read_predictions(dev_store)
        dev_hash = compute_predictions_hash(dev_store)

    bootstrap_spec: BootSpec | None = None
    if with_bootstrap:
        bs = record.bootstrap
        bootstrap_spec = BootSpec(
            confidence_level=bs.confidence_level,
            n_resamples=bs.n_resamples,
            seed=bs.seed,
            resampling_unit=bs.resampling_unit,
            method=bs.method,
        )

    report = generate_report(
        record, predictions,
        output_dir=out_dir,
        bootstrap_spec=bootstrap_spec,
        primary_partition=partition,
        workers=workers,
        progress=lambda message: print(message, file=sys.stderr),
        provenance={
            "rehearsal": rehearsal,
            "freeze_identity": freeze_identity_hash(record),
            "predictions_hash": predictions_hash,
            "dev_predictions_hash": dev_hash,
            **scoring,
            **run_report,
        },
        tags=tags,
    )
    report_path = out_dir / "evaluation_report.json"
    report_hash = compute_report_hash(report_path)
    if not rehearsal and not _has_an_interval(report, record.slices, record.primary_slice):
        return _refuse(
            "no_usable_interval",
            report=str(report_path),
            hint="no finite bootstrap interval for the primary slice, or for any evaluation "
            "slice if the record names none, so the report is not final; the record stays "
            "SCORED",
        )
    if not rehearsal:
        ledger.record(run_id, REPORTED, {"out_dir": out_name, "report_hash": report_hash})
        record = mark_reported(record, report_hash)
        save_freeze_record(record, freeze_record_path)

    print(
        json.dumps(
            {
                "status": "rehearsal_report" if rehearsal else "reported",
                "state": record.state,
                "n_results": len(report.get("results", [])),
                "report_hash": report_hash,
                "output": str(report_path),
                "freeze_record": str(freeze_record_path),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def _finish_recorded_report(
    record: Any, freeze_record_path: Path, out_dir: Path, report_hash: str
) -> int:
    """Advance a record that a crash left SCORED after its report was recorded."""

    from voice_detector.eval_report import compute_report_hash
    from voice_detector.evaluation import mark_reported, save_freeze_record

    report_path = out_dir / "evaluation_report.json"
    try:
        found = compute_report_hash(report_path)
    except (OSError, ValueError):
        found = None
    if found != report_hash:
        return _refuse(
            "report_hash_mismatch",
            report=str(report_path),
            hint=f"restore the recorded report, hash {report_hash}; it is not written again",
        )
    record = mark_reported(record, report_hash)
    save_freeze_record(record, freeze_record_path)
    print(
        json.dumps(
            {
                "status": "reported",
                "state": record.state,
                "report_hash": report_hash,
                "output": str(report_path),
                "freeze_record": str(freeze_record_path),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def _eval_supplement(
    freeze_record_path: Path,
    store_path: Path,
    out_dir: Path,
    *,
    spec_path: Path,
    workers: int = 1,
    authorization: str | None = None,
) -> int:
    """Supplementary post-report analysis (#35), described in docs/evaluation-protocol.md.

    On an evaluation store it needs a REPORTED freeze record, a store whose hash is
    the one the record was scored from, and an explicit owner authorization that is
    recorded in the output. On a development store it is a rehearsal for building
    and testing the tooling. It never changes the freeze record.
    """

    from voice_detector.eval_scoring import StoreStateError, check_store_for_report
    from voice_detector.eval_supplementary import (
        compute_supplementary_hash,
        load_supplementary_spec,
        run_supplementary,
        write_supplementary_report,
    )
    from voice_detector.evaluation import freeze_identity_hash
    from voice_detector.evaluation import load_freeze_record as load_eval_record
    from voice_detector.prediction_store import (
        compute_predictions_hash,
        get_metadata,
        read_predictions,
    )

    if workers < 1 or workers > (os.cpu_count() or 1):
        return _refuse("invalid_workers", workers=workers, cpu_count=os.cpu_count())
    if not Path(store_path).is_file():
        return _refuse("store_not_found", store=str(store_path))
    try:
        record = load_eval_record(freeze_record_path)
    except ValueError as exc:
        return _refuse("record_invalid", detail=str(exc))
    spec = load_supplementary_spec(spec_path)

    partition = get_metadata(store_path).get("partition")
    predictions_hash = compute_predictions_hash(store_path)
    try:
        if partition == "evaluation":
            if record.state != "REPORTED":
                raise StoreStateError(
                    f"the freeze record is {record.state}; the supplementary analysis "
                    "of the evaluation partition runs only after REPORTED",
                    reason="record_not_reported",
                )
            if not (authorization and authorization.strip()):
                raise StoreStateError(
                    "analysing the evaluation partition after the report needs "
                    "--authorization with the owner's explicit approval",
                    reason="authorization_required",
                )
            check_store_for_report(store_path, record, partition="evaluation")
            if record.predictions_hash != predictions_hash:
                raise StoreStateError(
                    "the store is not the one the record was scored from",
                    reason="store_hash_mismatch",
                )
        elif partition == "development":
            check_store_for_report(
                store_path, record, partition="development", require_parity=True
            )
        else:
            raise StoreStateError(
                f"store partition {partition!r} is neither development nor evaluation",
                reason="store_partition_unknown",
            )
    except StoreStateError as exc:
        return _refuse(exc.reason, detail=str(exc))
    if (Path(out_dir) / "supplementary_report.json").exists():
        return _refuse("supplementary_exists", out_dir=str(out_dir))

    predictions = read_predictions(store_path)
    report = run_supplementary(
        record,
        predictions,
        spec,
        partition=partition,
        workers=workers,
        progress=lambda message: print(message, file=sys.stderr),
        provenance={
            "freeze_identity": freeze_identity_hash(record),
            "predictions_hash": predictions_hash,
            "authorization": authorization if partition == "evaluation" else None,
        },
    )
    report_path = write_supplementary_report(report, out_dir)
    print(
        json.dumps(
            {
                "status": report["label"],
                "partition": partition,
                "n_conditions": len(report["results"]),
                "report_hash": compute_supplementary_hash(report_path),
                "output": str(report_path),
                "freeze_record_state": record.state,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def _cpu_model() -> str:
    """CPU model name; Linux hides it from ``platform.processor``."""

    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            key, _, value = line.partition(":")
            if key.strip() == "model name":
                return value.strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _training_environment() -> dict[str, Any]:
    """What a training run ran on. Deliberately never the hostname."""

    return {
        "python": platform.python_version(),
        "dependency_versions": _dependency_versions(),
        "cpu_model": _cpu_model(),
        "cpu_count": os.cpu_count(),
        "tracked_files_clean": _tracked_files_clean(),
    }


def _train_cnn(
    manifest_dir: Path | None,
    config_path: Path,
    study_config_path: Path,
    frozen_record_path: Path,
    out_dir: Path | None,
    seed: int | None,
    run_label: str | None,
    robustness_config_path: Path | None = None,
    arm: str | None = None,
    edge_policy_path: Path | None = None,
    check_report_path: Path | None = None,
) -> int:
    """Train the compact log-Mel CNN (#33), or one E1 or E2 study run (#84).

    The study file's version says which. Lazy imports keep cli.py importable
    without torch.
    """

    import yaml

    from voice_detector.reservation import parse_frozen_record, verify_frozen_reservation
    from voice_detector.silence_store import ProbeRefused
    from voice_detector.training_study import STUDY_VERSION, study_version

    try:
        is_study = study_version(study_config_path) == STUDY_VERSION
    except ProbeRefused as refusal:
        return _refuse(refusal.reason, **refusal.details)
    study_flags = {"--arm": arm, "--edge-policy": edge_policy_path,
                   "--check-report": check_report_path}
    if is_study:
        needed = {"--arm": arm, "--seed": seed, "--out-dir": out_dir,
                  "--check-report": check_report_path}
        if missing := [flag for flag, value in needed.items() if value is None]:
            return _refuse("study_flags_missing", missing=missing)
        if run_label is not None:
            return _refuse("run_label_refused", hint="a study run names its own bundles")
    elif given := [flag for flag, value in study_flags.items() if value is not None]:
        return _refuse(
            "study_flags_refused",
            flags=given,
            hint="they belong to a cnn-study-v2 --study-config",
        )
    if run_label is None:
        run_label = "clean"

    config = load_config(config_path)
    if manifest_dir is None:
        manifest_dir = config.paths.artifacts_root / "manifest"
    if out_dir is None:
        out_dir = config.paths.artifacts_root / "cnn_study" / run_label
    if seed is None:
        seed = config.seed

    # First, because save_cnn_bundle would refuse the same folder only after
    # hours of training.
    if is_occupied(out_dir):
        return _refuse(
            "bundle_exists",
            out_dir=str(out_dir),
            hint="choose a new --out-dir or --run-label",
        )

    catalog_path = manifest_dir / "manifest.sqlite"
    rows, meta = read_manifest_sqlite(catalog_path)
    if not rows:
        return _refuse(
            "empty_catalog",
            catalog=str(catalog_path),
            hint="rebuild the manifest with build-manifest",
        )

    try:
        record_bytes = Path(frozen_record_path).read_bytes()
        frozen_record, _ = parse_frozen_record(
            record_bytes.decode("utf-8"), source=str(frozen_record_path)
        )
    except (OSError, ValueError) as error:
        return _refuse(
            "unreadable_frozen_record",
            record=str(frozen_record_path),
            error=str(error),
            hint="pass the committed reports/dev_reservation_frozen.json, unedited",
        )
    # All rows, before filtering: the recorded hash covers the whole catalog.
    try:
        verify_frozen_reservation(rows, frozen_record)
    except ValueError as error:
        return _refuse(
            "reservation_mismatch",
            catalog=str(catalog_path),
            record=str(frozen_record_path),
            error=str(error),
            hint="after rebuilding the manifest, run reserve-development to restore the roles",
        )

    # Create and remove the folder the save will stage in, so that a place it
    # cannot write to is found now and not after training.
    try:
        make_staging_dir(out_dir).rmdir()
    except OSError as error:
        return _refuse(
            "bundle_unwritable",
            out_dir=str(out_dir),
            error=str(error),
            hint="choose an --out-dir whose parent folder can be written to",
        )

    train_rows = [r for r in rows if r["official_split"] == "train"]
    dev_rows = [r for r in rows if r["official_split"] == "development"]

    if is_study:
        return _train_study_cnn(
            study_config_path,
            rows,
            train_rows,
            dev_rows,
            frozen_record,
            record_bytes,
            arm=arm,
            seed=seed,
            out_dir=out_dir,
            edge_policy_path=edge_policy_path,
            check_report_path=check_report_path,
            robustness_config_path=robustness_config_path,
        )

    # Imported only now so every refusal above works without torch.
    from voice_detector.cnn_train import train_and_save_cnn

    study_raw = yaml.safe_load(Path(study_config_path).read_text(encoding="utf-8"))

    robustness_raw = None
    if robustness_config_path is not None:
        robustness_raw = yaml.safe_load(
            Path(robustness_config_path).read_text(encoding="utf-8")
        )

    run_record, outputs = train_and_save_cnn(
        train_rows, dev_rows, frozen_record, study_raw,
        seed=seed, run_label=run_label, out_dir=out_dir,
        manifest_hash=compute_manifest_hash(rows),
        reservation_record_sha256=hashlib.sha256(record_bytes).hexdigest(),
        environment=_training_environment(),
        robustness_config=robustness_raw,
    )

    print(
        json.dumps(
            {
                "status": "trained",
                "run_label": run_label,
                "best_epoch": run_record["best_epoch"],
                "total_epochs": run_record["total_epochs"],
                "threshold": run_record["threshold"]["value"],
                "dev_full_metrics": {
                    k: run_record["dev_full_metrics"][k]
                    for k in (
                        "eer", "roc_auc", "macro_f1", "balanced_accuracy",
                        "human_false_positive_rate", "synthetic_detection_rate",
                    )
                },
                "outputs": {k: str(v) for k, v in outputs.items()},
                "total_seconds": run_record["total_seconds"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def _train_study_cnn(
    study_path: Path,
    rows: list[dict[str, Any]],
    train_rows: list[dict[str, Any]],
    dev_rows: list[dict[str, Any]],
    frozen_record: Mapping[str, Any],
    record_bytes: bytes,
    *,
    arm: str,
    seed: int,
    out_dir: Path,
    edge_policy_path: Path | None,
    check_report_path: Path,
    robustness_config_path: Path | None,
) -> int:
    """One E1 or E2 run: the gates, which need no torch, then the training."""

    import yaml

    from voice_detector.silence_store import ProbeRefused
    from voice_detector.training_study import check_rows_sha256, preflight, select_rows_of

    record_sha256 = hashlib.sha256(record_bytes).hexdigest()
    try:
        run = preflight(
            study_path,
            arm=arm,
            seed=seed,
            augmented=robustness_config_path is not None,
            edge_policy_path=edge_policy_path,
            robustness_path=robustness_config_path,
            check_report_path=check_report_path,
            out_dir=out_dir,
            select_rows=select_rows_of(dev_rows, frozen_record),
            reservation_sha256=record_sha256,
            catalog_rows_sha256=check_rows_sha256(rows),
        )
        from voice_detector.cnn_train import train_study_cnn

        robustness_raw = None
        if robustness_config_path is not None:
            robustness_raw = yaml.safe_load(robustness_config_path.read_text(encoding="utf-8"))
        study_run, outputs = train_study_cnn(
            run, train_rows, dev_rows, frozen_record,
            robustness_config=robustness_raw,
            manifest_hash=compute_manifest_hash(rows),
            reservation_record_sha256=record_sha256,
            environment=_training_environment(),
        )
    except ProbeRefused as refusal:
        return _refuse(refusal.reason, **refusal.details)

    print(
        json.dumps(
            {
                "status": "trained",
                "arm": run.arm,
                "family": run.family,
                "seed": run.seed,
                "selection": study_run["selection"],
                "bundles": study_run["bundles"],
                "outputs": {k: str(v) for k, v in outputs.items()},
                "total_seconds": study_run["total_seconds"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def _cnn_pilot(
    out_dir: Path | None,
    config_path: Path,
    batch_sizes: list[int],
    n_warmup: int,
    n_timed: int,
) -> int:
    """Run the CNN timing pilot on CPU (#10).

    Lazy import keeps cli.py importable without torch.
    """

    from voice_detector.cnn_pilot import run_timing_pilot

    config = load_config(config_path)
    if out_dir is None:
        out_dir = config.paths.artifacts_root / "cnn_pilot"

    record = run_timing_pilot(
        batch_sizes=batch_sizes,
        n_warmup=n_warmup,
        n_timed=n_timed,
        seed=config.seed,
    )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    record_path = out_dir / "cnn_pilot_record.json"
    payload = json.dumps(record, indent=2, sort_keys=True)
    _atomic_write_text(record_path, payload)
    print(payload)
    return 0


def _train_lr(
    manifest_dir: Path | None,
    features_dir: Path | None,
    config_path: Path,
    protocol_path: Path,
    frozen_record_path: Path,
    out_dir: Path | None,
) -> int:
    """Train the MFCC + Logistic Regression baseline and produce a dev report (#8).

    Lazy imports keep cli.py importable without sklearn/joblib on dataset-free
    environments (CI, laptop smoke tests).
    """

    from voice_detector.baseline import save_bundle, train_and_select
    from voice_detector.features import read_split_features
    from voice_detector.pretuning import load_pre_tuning_protocol

    config = load_config(config_path)
    if manifest_dir is None:
        manifest_dir = config.paths.artifacts_root / "manifest"
    if features_dir is None:
        features_dir = config.paths.artifacts_root / "features"
    if out_dir is None:
        out_dir = config.paths.artifacts_root / "lr_baseline"

    catalog_path = manifest_dir / "manifest.sqlite"
    rows, meta = read_manifest_sqlite(catalog_path)
    if not rows:
        return _refuse(
            "empty_catalog",
            catalog=str(catalog_path),
            hint="rebuild the manifest with build-manifest",
        )

    frozen_record_raw = json.loads(
        Path(frozen_record_path).read_text(encoding="utf-8")
    )

    train_features = read_split_features(features_dir / "features_train.npz")
    dev_features = read_split_features(features_dir / "features_development.npz")

    protocol = load_pre_tuning_protocol(protocol_path)
    dev_rows = [row for row in rows if row["official_split"] == "development"]

    run_record = train_and_select(
        train_features, dev_features, dev_rows, protocol, frozen_record_raw,
        seed=config.seed,
    )

    from voice_detector.baseline import train_candidate

    best_C = run_record["selected_C"]
    best_pipeline = train_candidate(
        train_features, best_C,
        class_weight=protocol.lr_budget.class_weight,
        seed=config.seed,
    )

    outputs = save_bundle(best_pipeline, run_record, out_dir)
    print(
        json.dumps(
            {
                "status": "trained",
                "selected_C": best_C,
                "threshold": run_record["threshold"]["value"],
                "dev_full_metrics": {
                    k: run_record["dev_full_metrics"][k]
                    for k in (
                        "eer", "roc_auc", "macro_f1", "balanced_accuracy",
                        "human_false_positive_rate", "synthetic_detection_rate",
                    )
                },
                "outputs": {k: str(v) for k, v in outputs.items()},
                "total_seconds": run_record["total_seconds"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def _explore_data(
    stage: str,
    manifest_dir: Path | None,
    config_path: Path,
    spec_path: Path,
    out_dir: Path | None,
    report_dir: Path,
    *,
    workers: int,
    rerun_reason: str | None,
) -> int:
    """Run one stage of the data exploration (#6); lazy imports, like the others."""

    from voice_detector.exploration import (
        ExplorationRefused,
        load_exploration_spec,
        run_measure_stage,
        run_report_stage,
    )

    if stage == "measure" and (workers < 1 or workers > (os.cpu_count() or 1)):
        return _refuse("invalid_workers", workers=workers, cpu_count=os.cpu_count())
    config = load_config(config_path)
    if manifest_dir is None:
        manifest_dir = config.paths.artifacts_root / "manifest"
    if out_dir is None:
        out_dir = config.paths.artifacts_root / "data_exploration"
    spec = load_exploration_spec(spec_path)
    try:
        if stage == "measure":
            result = run_measure_stage(
                spec=spec,
                manifest_dir=manifest_dir,
                out_dir=out_dir,
                workers=workers,
                progress=lambda message: print(message, file=sys.stderr),
            )
        else:
            result = run_report_stage(
                spec=spec,
                manifest_dir=manifest_dir,
                out_dir=out_dir,
                report_dir=report_dir,
                rerun_reason=rerun_reason,
            )
    except ExplorationRefused as refusal:
        return _refuse(refusal.reason, **refusal.details)
    print(json.dumps({"status": "ok", "stage": stage, **result}, indent=2))
    return 0


def _probe_dev(args: argparse.Namespace) -> int:
    """E0 of the silence probes (#84): development select only; the body is in silence_probes."""

    from voice_detector.silence_probes import (
        ProbeInputs,
        ProbeRefused,
        ReportInputs,
        check_probe_dev,
        rebuild_report,
        run_probe_dev,
    )

    scoring = {
        "--bundle": args.bundle,
        "--bundle-pins": args.bundle_pins,
        "--manifest-dir": args.manifest_dir,
        "--reservation": args.reservation,
    }
    progress = lambda message: print(message, file=sys.stderr)  # noqa: E731
    if args.stage == "report":
        extra = {
            **scoring,
            "--all-spoof": args.all_spoof,
            "--max-clips": args.max_clips is not None,
            "--check": args.check,
            "--compare-settings": args.compare_settings is not None,
        }
        if used := [flag for flag, value in extra.items() if value]:
            return _refuse(
                "arguments_not_used",
                arguments=used,
                hint="--stage report reads the settings and the store in --out-dir only",
            )
    elif missing := [flag for flag, value in scoring.items() if not value]:
        return _refuse("missing_arguments", missing=missing)
    try:
        if args.stage == "report":
            result = rebuild_report(
                ReportInputs(
                    probes_path=args.probes,
                    out_dir=args.out_dir,
                    report_path=args.report,
                    rerun_reason=args.rerun_reason,
                ),
                progress=progress,
            )
        else:
            inputs = ProbeInputs(
                probes_path=args.probes,
                bundle_dirs=tuple(args.bundle),
                pins_path=args.bundle_pins,
                manifest_dir=args.manifest_dir,
                reservation_path=args.reservation,
                out_dir=args.out_dir,
                report_path=args.report,
                rerun_reason=args.rerun_reason,
                all_spoof=args.all_spoof,
                max_clips=args.max_clips,
                compare_settings_path=args.compare_settings,
            )
            command = check_probe_dev if args.check else run_probe_dev
            result = command(inputs, progress=progress)
    except ProbeRefused as refusal:
        return _refuse(refusal.reason, **refusal.details)
    print(json.dumps(result, indent=2))
    return 0


def _compare_silence(args: argparse.Namespace) -> int:
    """E1 against E2 from probe-dev stores (#84, WP3c); the body is in silence_compare."""

    from voice_detector.silence_compare import CompareInputs, run_compare
    from voice_detector.silence_store import ProbeRefused

    inputs = CompareInputs(
        settings_path=args.settings,
        stage=args.stage,
        store_dirs=tuple(args.store),
        report_path=args.report,
    )
    try:
        result = run_compare(inputs)
    except ProbeRefused as refusal:
        return _refuse(refusal.reason, **refusal.details)
    print(json.dumps(result, indent=2))
    return 0


def _check_treatment(args: argparse.Namespace) -> int:
    """The design 6.1 check of the treated windows (#84); the body is in check_treatment."""

    from voice_detector.check_treatment import CheckInputs, check_only, run_check
    from voice_detector.silence_probes import ProbeRefused

    inputs = CheckInputs(
        settings_path=args.settings,
        edge_policy_path=args.edge_policy,
        manifest_dir=args.manifest_dir,
        reservation_path=args.reservation,
        report_path=args.report,
        rerun_reason=args.rerun_reason,
        max_clips=args.max_clips,
    )
    try:
        if args.check:
            result = check_only(inputs)
        else:
            result = run_check(inputs, progress=lambda line: print(line, file=sys.stderr))
    except ProbeRefused as refusal:
        return _refuse(refusal.reason, **refusal.details)
    print(json.dumps(result, indent=2))
    return 0


def _build_df_manifest(args: argparse.Namespace) -> int:
    """The ASVspoof 2021 DF transfer manifest; the checks and the build are in df_manifest."""

    from voice_detector.df_manifest import (
        DfManifestRefused,
        build_df_manifest,
        load_df_settings,
        load_df_trials,
    )
    from voice_detector.reservation import read_frozen_record
    from voice_detector.silence_probes import writes_into_repository

    always = {"--metadata": args.metadata, "--source-map": args.source_map}
    build_only = {
        "--audio-dir": args.audio_dir,
        "--la-manifest-dir": args.la_manifest_dir,
        "--reservation": args.reservation,
        "--out-dir": args.out_dir,
    }
    used = [flag for flag, value in build_only.items() if value]
    if args.metadata_only and used:
        return _refuse(
            "arguments_not_used",
            arguments=used,
            hint="--metadata-only reads the keys and the file maps only",
        )
    needed = always if args.metadata_only else {**always, **build_only}
    if missing := [flag for flag, value in needed.items() if not value]:
        return _refuse("missing_arguments", missing=missing)
    if not args.metadata_only:
        try:
            visible = writes_into_repository(args.out_dir, directory=True)
        except (OSError, RuntimeError) as error:  # a locked folder, a link loop, or no git
            return _refuse("out_dir_unusable", path=str(args.out_dir), detail=str(error))
        if visible:
            return _refuse(
                "out_dir_not_ignored",
                out_dir=str(args.out_dir),
                hint="a manifest is never committed: use a git-ignored folder or one outside "
                "the repository",
            )

    # Read before the build, which can take long enough for the checkout to change.
    code = {"git_commit": git_commit(), "tracked_files_clean": _tracked_files_clean()}
    try:
        expected, layout, settings_sha256 = load_df_settings(args.settings)
        source_maps = [(path, layout) for path in args.source_map]
        if args.metadata_only:
            metadata = load_df_trials(args.metadata, source_maps, expected)
            result = {
                "df_counts": dict(metadata.counts),
                "df_metadata_sha256": metadata.metadata_sha256,
                "df_source_maps": list(metadata.source_maps),
            }
        else:
            # The hash covers the development roles, so it has to come from the frozen
            # record: the catalog's own hash would prove nothing about them.
            try:
                if not args.reservation.is_file():
                    return _refuse("reservation_record_not_found", record=str(args.reservation))
                record, _ = read_frozen_record(args.reservation)
                la_manifest_hash = record["manifest_hash_after"]
                if not re.fullmatch("[0-9a-f]{64}", la_manifest_hash):
                    raise ValueError(f"manifest_hash_after is no SHA-256: {la_manifest_hash!r}")
            except (
                OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError,
            ) as error:
                return _refuse("reservation_invalid", detail=f"{type(error).__name__}: {error}")
            result = build_df_manifest(
                metadata_path=args.metadata,
                source_maps=source_maps,
                audio_dirs=args.audio_dir,
                la_catalog=args.la_manifest_dir / "manifest.sqlite",
                la_manifest_hash=la_manifest_hash,
                out_dir=args.out_dir,
                expected=expected,
                progress=lambda message: print(message, file=sys.stderr, flush=True),
            )
    except DfManifestRefused as refusal:
        return _refuse(refusal.reason, **refusal.details)
    mode = "metadata_only" if args.metadata_only else "build"
    payload = {"status": "ok", "mode": mode, **result, **code, "settings_sha256": settings_sha256}
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="voice-detector")
    parser.add_argument("--version", action="version", version=__version__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    smoke = subparsers.add_parser("smoke", help="validate the package and runtime")
    smoke.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="path to the project YAML configuration",
    )

    audit = subparsers.add_parser(
        "protocol-audit",
        help="summarise an official ASVspoof 2019 LA CM protocol file (reads no audio)",
    )
    audit.add_argument(
        "--protocol",
        type=Path,
        required=True,
        help="path to an official CM protocol file",
    )
    audit.add_argument(
        "--split",
        choices=sorted(VALID_SPLITS),
        required=True,
        help="official partition the protocol file belongs to",
    )

    build = subparsers.add_parser(
        "build-manifest",
        help="build the per-clip LA manifest by reading audio headers (run where the data lives)",
    )
    build.add_argument(
        "--la-root",
        type=Path,
        default=os.environ.get("VOICE_DETECTOR_LA_ROOT"),
        required="VOICE_DETECTOR_LA_ROOT" not in os.environ,
        help=(
            "extracted ASVspoof 2019 LA root (contains ASVspoof2019_LA_cm_protocols/ etc.); "
            "defaults to the VOICE_DETECTOR_LA_ROOT environment variable"
        ),
    )
    build.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="project YAML, used to resolve the default output directory",
    )
    build.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="output directory for the manifest (default: <artifacts_root>/manifest)",
    )
    build.add_argument(
        "--dry-run",
        action="store_true",
        help="validate structure without hashing or writing any catalog",
    )
    build.add_argument(
        "--allow-missing",
        action="store_true",
        help="continue when some referenced audio files are absent",
    )
    build.add_argument(
        "--no-expected-counts",
        action="store_true",
        help="skip the published ASVspoof 2019 LA count integrity guard",
    )

    reserve = subparsers.add_parser(
        "reserve-development",
        help=(
            "freeze the speaker-grouped development reservation into the built manifest "
            "(run where the manifest lives; changes the manifest hash)"
        ),
    )
    reserve.add_argument(
        "--manifest-dir",
        type=Path,
        default=None,
        help="directory holding manifest.sqlite (default: <artifacts_root>/manifest)",
    )
    reserve.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="project YAML, used to resolve the default manifest directory",
    )
    reserve.add_argument(
        "--reservation-config",
        type=Path,
        default=Path("configs/dev_reservation.yaml"),
        help="versioned reservation specification (fraction, seed, method, coverage)",
    )
    reserve.add_argument(
        "--record-out",
        type=Path,
        default=Path("reports/dev_reservation_frozen.json"),
        help=(
            "path for the committed frozen membership record (speaker IDs only); an existing "
            "record that already freezes this membership against this manifest is kept unchanged"
        ),
    )
    reserve.add_argument(
        "--note",
        default=None,
        help="note stored in the frozen record, e.g. why a fraction was adjusted",
    )
    reserve.add_argument(
        "--dry-run",
        action="store_true",
        help="derive and print the record without writing anything",
    )
    reserve.add_argument(
        "--force",
        action="store_true",
        help=(
            "allow replacing an existing, different frozen reservation, or a committed record "
            "frozen against a different manifest"
        ),
    )

    extract = subparsers.add_parser(
        "extract-features",
        help=(
            "extract and cache pooled MFCC features for train/development via the manifest "
            "(run where the audio lives; evaluation is locked)"
        ),
    )
    extract.add_argument(
        "--manifest-dir",
        type=Path,
        default=None,
        help="directory holding manifest.sqlite (default: <artifacts_root>/manifest)",
    )
    extract.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="project YAML (preprocessing settings + default artifact roots)",
    )
    extract.add_argument(
        "--splits",
        nargs="+",
        default=["train", "development"],
        help="official splits to extract (default: train development); evaluation is refused",
    )
    extract.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="output directory for the feature cache (default: <artifacts_root>/features)",
    )
    extract.add_argument(
        "--dry-run",
        action="store_true",
        help="report planned splits, clip counts and cache keys without extracting",
    )
    extract.add_argument(
        "--force",
        action="store_true",
        help="re-extract even when a matching cache already exists",
    )

    train_lr = subparsers.add_parser(
        "train-lr",
        help=(
            "train the MFCC + Logistic Regression baseline on training features, "
            "select the best C on dev_select, threshold on dev_threshold, and "
            "produce a versioned dev report (run where features are cached)"
        ),
    )
    train_lr.add_argument(
        "--manifest-dir",
        type=Path,
        default=None,
        help="directory holding manifest.sqlite (default: <artifacts_root>/manifest)",
    )
    train_lr.add_argument(
        "--features-dir",
        type=Path,
        default=None,
        help="directory holding features_train.npz and features_development.npz",
    )
    train_lr.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="project YAML (seed, artifact roots)",
    )
    train_lr.add_argument(
        "--protocol",
        type=Path,
        default=Path("configs/pre_tuning_protocol.yaml"),
        help="pre-tuning protocol record",
    )
    train_lr.add_argument(
        "--frozen-record",
        type=Path,
        default=Path("reports/dev_reservation_frozen.json"),
        help="committed frozen reservation record",
    )
    train_lr.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="output directory for the LR bundle (default: <artifacts_root>/lr_baseline)",
    )
    cnn_pilot = subparsers.add_parser(
        "cnn-pilot",
        help=(
            "run a forward/backward timing pilot for the compact log-Mel CNN "
            "on CPU with synthetic data; produces a timing record with "
            "extrapolated full-run estimates"
        ),
    )
    cnn_pilot.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="project YAML (seed)",
    )
    cnn_pilot.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="output directory (default: <artifacts_root>/cnn_pilot)",
    )
    cnn_pilot.add_argument(
        "--batch-sizes",
        type=int,
        nargs="+",
        default=[16, 32, 64],
        help="batch sizes to benchmark (default: 16 32 64)",
    )
    cnn_pilot.add_argument(
        "--n-warmup",
        type=int,
        default=2,
        help="warmup steps per batch size (default: 2)",
    )
    cnn_pilot.add_argument(
        "--n-timed",
        type=int,
        default=10,
        help="timed steps per batch size (default: 10)",
    )

    train_cnn = subparsers.add_parser(
        "train-cnn",
        help=(
            "train the compact log-Mel CNN on training audio, select the best "
            "epoch on dev_select by clip-level EER, threshold on dev_threshold, "
            "and produce a versioned run record (run where audio and manifest live)"
        ),
    )
    train_cnn.add_argument(
        "--manifest-dir",
        type=Path,
        default=None,
        help="directory holding manifest.sqlite (default: <artifacts_root>/manifest)",
    )
    train_cnn.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="project YAML (seed, artifact roots)",
    )
    train_cnn.add_argument(
        "--study-config",
        type=Path,
        default=Path("configs/cnn_study.yaml"),
        help="CNN study configuration (mel, architecture, training, budget)",
    )
    train_cnn.add_argument(
        "--frozen-record",
        type=Path,
        default=Path("reports/dev_reservation_frozen.json"),
        help="committed frozen reservation record",
    )
    train_cnn.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="output directory (default: <artifacts_root>/cnn_study/<run_label>)",
    )
    train_cnn.add_argument(
        "--seed",
        type=int,
        default=None,
        help="random seed (default: from study config seeds[0] or project config)",
    )
    train_cnn.add_argument(
        "--run-label",
        default=None,
        help="label for this run (default: clean); refused for a study run",
    )
    train_cnn.add_argument(
        "--arm",
        choices=("control", "treated"),
        default=None,
        help="study run only: E1 (control) or E2 (treated)",
    )
    train_cnn.add_argument(
        "--edge-policy",
        type=Path,
        default=None,
        help="study run, treated arm: the edge policy file the study declares",
    )
    train_cnn.add_argument(
        "--check-report",
        type=Path,
        default=None,
        help="study run: the passed check-treatment report for these settings",
    )
    train_cnn.add_argument(
        "--augmented",
        action="store_true",
        help="enable training augmentation from the robustness spec",
    )
    train_cnn.add_argument(
        "--robustness-config",
        type=Path,
        default=Path("configs/robustness_spec.yaml"),
        help="robustness specification YAML (used with --augmented)",
    )

    eval_freeze = subparsers.add_parser(
        "eval-freeze",
        help=(
            "create and freeze an evaluation protocol record from declared "
            "candidate bundles (#35)"
        ),
    )
    eval_freeze.add_argument(
        "--manifest-dir",
        type=Path,
        default=None,
        help="directory holding manifest.sqlite (default: <artifacts_root>/manifest)",
    )
    eval_freeze.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="project YAML (artifact roots)",
    )
    eval_freeze.add_argument(
        "--evaluation-config",
        type=Path,
        default=Path("configs/evaluation_protocol.yaml"),
        help="evaluation protocol specification",
    )
    eval_freeze.add_argument(
        "--bundle",
        type=Path,
        action="append",
        dest="bundles",
        default=[],
        help="candidate bundle directory (repeat for multiple candidates)",
    )
    eval_freeze.add_argument(
        "--out",
        type=Path,
        default=Path("reports/evaluation_freeze.json"),
        help="output path for the frozen evaluation record",
    )
    eval_freeze.add_argument(
        "--reservation-record",
        type=Path,
        default=Path("reports/dev_reservation_frozen.json"),
        help="committed frozen reservation record the bundles must have been trained on",
    )
    eval_freeze.add_argument(
        "--expect-candidates",
        type=Path,
        default=None,
        help="freeze record whose candidates these must be, field by field; its bundles are "
        "accepted by hash even if their run records name no training data",
    )
    eval_freeze.add_argument(
        "--dry-run",
        action="store_true",
        help="print the draft record without freezing",
    )

    eval_score = subparsers.add_parser(
        "eval-score",
        help=(
            "score clips under all frozen conditions for every frozen candidate "
            "(LR and CNN) into a prediction store (#35)"
        ),
    )
    eval_score.add_argument(
        "--manifest-dir",
        type=Path,
        default=None,
        help="directory holding manifest.sqlite",
    )
    eval_score.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="project YAML",
    )
    eval_score.add_argument(
        "--freeze-record",
        type=Path,
        default=Path("reports/evaluation_freeze.json"),
        help="frozen evaluation record from eval-freeze",
    )
    eval_score.add_argument(
        "--store",
        type=Path,
        default=Path("artifacts/evaluation/predictions.db"),
        help="output path for the prediction store (SQLite)",
    )
    eval_score.add_argument(
        "--partition",
        default="development",
        choices=("development", "evaluation"),
        help="partition to score (default: development for rehearsal)",
    )
    eval_score.add_argument(
        "--resume",
        action="store_true",
        help="continue into a non-empty store, skipping conditions already complete",
    )
    eval_score.add_argument(
        "--second-run-reason",
        default=None,
        help="why a test set that was already evaluated is scored again; recorded in the "
        "evaluation ledger and named in the report",
    )
    eval_score.add_argument(
        "--max-clips",
        type=int,
        default=None,
        help="development smoke only: score the first N clips by clip_id",
    )
    eval_score.add_argument(
        "--workers",
        type=int,
        default=1,
        help="worker processes per condition (default 1 = serial). Each worker runs torch "
        "on one thread; --torch-threads then applies only to the serial path",
    )
    eval_score.add_argument(
        "--dev-store",
        type=Path,
        default=None,
        help="required for --partition evaluation: development store with a passed parity",
    )
    eval_score.add_argument(
        "--torch-threads",
        type=int,
        default=4,
        help="torch intra-op threads (recorded in the scoring run info)",
    )

    eval_report = subparsers.add_parser(
        "eval-report",
        help="generate the evaluation report from scored predictions (#35)",
    )
    eval_report.add_argument(
        "--freeze-record",
        type=Path,
        default=Path("reports/evaluation_freeze.json"),
        help="frozen evaluation record",
    )
    eval_report.add_argument(
        "--store",
        type=Path,
        default=Path("artifacts/evaluation/predictions.db"),
        help="prediction store from eval-score",
    )
    eval_report.add_argument(
        "--out-dir",
        type=Path,
        default=Path("artifacts/evaluation"),
        help="output directory for the report JSON",
    )
    eval_report.add_argument(
        "--workers",
        type=int,
        default=1,
        help="worker processes for the bootstrap (default 1); the report is identical "
        "for any value",
    )
    eval_report.add_argument(
        "--dev-store",
        type=Path,
        default=None,
        help="development store supplying the development slices of a locked report",
    )
    eval_report.add_argument(
        "--bootstrap",
        action="store_true",
        help="compute speaker-grouped bootstrap confidence intervals",
    )
    eval_report.add_argument(
        "--manifest-dir",
        type=Path,
        default=None,
        help="directory holding the frozen manifest.sqlite; needed for a record with tag "
        "slices, and checked against the record when given",
    )
    eval_report.add_argument(
        "--evaluation-config",
        type=Path,
        default=None,
        help="the frozen evaluation_protocol.yaml; needed for a record with tag slices, and "
        "checked against the record when given",
    )
    eval_supplement = subparsers.add_parser(
        "eval-supplement",
        help="supplementary post-report analysis of a scored store (#35)",
    )
    eval_supplement.add_argument(
        "--freeze-record",
        type=Path,
        default=Path("reports/evaluation_freeze.json"),
        help="frozen evaluation record (must be REPORTED for an evaluation store)",
    )
    eval_supplement.add_argument(
        "--store", type=Path, required=True, help="prediction store to analyse"
    )
    eval_supplement.add_argument(
        "--out-dir", type=Path, required=True, help="output directory (no overwrite)"
    )
    eval_supplement.add_argument(
        "--spec",
        type=Path,
        default=Path("configs/supplementary_analysis.yaml"),
        help="pre-declared analysis specification",
    )
    eval_supplement.add_argument(
        "--workers",
        type=int,
        default=1,
        help="worker processes, at most one per condition; the report is identical "
        "for any value",
    )
    eval_supplement.add_argument(
        "--authorization",
        default=None,
        help="the owner's explicit approval for analysing the evaluation partition "
        "after the report; recorded in the output",
    )
    explore = subparsers.add_parser(
        "explore-data",
        help="data exploration and shortcut-only baseline on train and development (#6)",
    )
    explore.add_argument(
        "--stage",
        choices=("measure", "report"),
        required=True,
        help=(
            "measure: decode train and development clips and write the per-clip table; "
            "report: verify that table, score the baseline once and write the reports"
        ),
    )
    explore.add_argument(
        "--manifest-dir",
        type=Path,
        default=None,
        help="directory holding manifest.sqlite (default: <artifacts_root>/manifest)",
    )
    explore.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="project YAML, used to resolve the default directories",
    )
    explore.add_argument(
        "--spec",
        type=Path,
        default=Path("configs/data_exploration.yaml"),
        help="declared measurement and baseline settings",
    )
    explore.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="ignored per-clip outputs and figures (default: <artifacts_root>/data_exploration)",
    )
    explore.add_argument(
        "--report-dir",
        type=Path,
        default=Path("reports"),
        help="directory for the small reports that can be committed",
    )
    explore.add_argument(
        "--workers",
        type=int,
        default=1,
        help="worker processes for --stage measure; the result is identical for any value",
    )
    explore.add_argument(
        "--rerun-reason",
        default=None,
        help="required to score the select role again when a report or scores file exists",
    )
    probe = subparsers.add_parser(
        "probe-dev",
        help="E0 silence probes of the Phase 1 CNNs on development select clips (#84)",
    )
    probe.add_argument("--probes", type=Path, required=True, help="configs/silence/probes.yaml")
    probe.add_argument(
        "--stage",
        choices=("score", "report"),
        default="score",
        help="report: build the report again from the store in --out-dir; scores nothing",
    )
    probe.add_argument(
        "--check",
        action="store_true",
        help="verify settings, bundles, rows and every checksum; score and write nothing",
    )
    probe.add_argument("--bundle", type=Path, action="append", help="a pinned CNN bundle; repeat")
    probe.add_argument("--bundle-pins", type=Path, help="configs/silence/bundle_pins.yaml")
    probe.add_argument("--manifest-dir", type=Path, help="holds manifest.sqlite")
    probe.add_argument("--reservation", type=Path, help="reports/dev_reservation_frozen.json")
    probe.add_argument(
        "--compare-settings",
        type=Path,
        default=None,
        help="configs/silence/compare_e1e2.yaml; required by silence-probes-v3 runs",
    )
    probe.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="per-clip store; must be git-ignored or outside the repository",
    )
    probe.add_argument(
        "--report",
        type=Path,
        required=True,
        help="aggregate report; must be git-ignored or outside the repository",
    )
    probe.add_argument(
        "--rerun-reason",
        default=None,
        help="required to score again, or to replace this run's report with --stage report",
    )
    probe.add_argument(
        "--all-spoof",
        action="store_true",
        help="every select spoof clip instead of the declared subset (design 5.1 rescoring)",
    )
    probe.add_argument(
        "--max-clips",
        type=int,
        default=None,
        help="smoke only: the first N clips of each group; the report is marked smoke",
    )
    compare = subparsers.add_parser(
        "compare-silence",
        help="E1 against E2 from probe-dev stores; aggregates only, torch-free (#84)",
    )
    compare.add_argument(
        "--settings", type=Path, required=True, help="configs/silence/compare_e1e2.yaml"
    )
    compare.add_argument(
        "--stage",
        type=int,
        choices=(1, 2, 3),
        required=True,
        help="1: E1 alone; 2: E2 against E1, clean; 3: the augmented pairs and third seed",
    )
    compare.add_argument(
        "--store", type=Path, action="append", required=True, help="a probe-dev store; repeat"
    )
    compare.add_argument(
        "--report",
        type=Path,
        required=True,
        help="aggregate report; must be git-ignored or outside the repository",
    )
    treatment = subparsers.add_parser(
        "check-treatment",
        help="check the treated training windows against design 6.1; one run counts (#84)",
    )
    treatment.add_argument(
        "--settings", type=Path, required=True, help="configs/silence/check_treatment.yaml"
    )
    treatment.add_argument(
        "--edge-policy", type=Path, required=True, help="configs/silence/edge_policy.yaml"
    )
    treatment.add_argument("--manifest-dir", type=Path, required=True, help="holds manifest.sqlite")
    treatment.add_argument(
        "--reservation", type=Path, required=True, help="reports/dev_reservation_frozen.json"
    )
    treatment.add_argument(
        "--report", type=Path, required=True, help="git-ignored or outside the repository"
    )
    treatment.add_argument(
        "--check",
        action="store_true",
        help="verify settings, rows and every checksum; read no samples and write nothing",
    )
    treatment.add_argument(
        "--rerun-reason",
        default=None,
        help="why a run starts again after one that stopped early, or after a counted run",
    )
    treatment.add_argument(
        "--max-clips",
        type=int,
        default=None,
        help="smoke only: the first N clips of each group; writes and shows no value",
    )
    df_build = subparsers.add_parser(
        "build-df-manifest",
        help="build the ASVspoof 2021 DF transfer manifest, or check its text files only",
    )
    df_build.add_argument(
        "--metadata-only",
        action="store_true",
        help="check the keys and the file maps; read no audio and write nothing",
    )
    df_build.add_argument("--settings", type=Path, default=Path("configs/df/manifest.yaml"))
    df_build.add_argument("--metadata", type=Path, help="trial_metadata.txt; always needed")
    df_build.add_argument(
        "--source-map",
        type=Path,
        action="append",
        help="a DF file map (VCTK and VCC); always needed; repeat",
    )
    df_build.add_argument(
        "--audio-dir",
        type=Path,
        action="append",
        help="a folder that holds DF .flac files itself, not in subfolders; repeat",
    )
    df_build.add_argument(
        "--la-manifest-dir", type=Path, help="holds the reserved LA manifest.sqlite"
    )
    df_build.add_argument("--reservation", type=Path, help="reports/dev_reservation_frozen.json")
    df_build.add_argument(
        "--out-dir",
        type=Path,
        help="new or empty; must be git-ignored or outside the repository",
    )
    serve = subparsers.add_parser(
        "serve",
        help="serve the deployed CNN scorer over HTTP (issue #9)",
    )
    serve.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    serve.add_argument("--serving-config", type=Path, default=Path("configs/serving.yaml"))
    serve.add_argument(
        "--check",
        action="store_true",
        help="verify the pinned bundle, warm up, print the model info and exit",
    )
    serve.add_argument(
        "--freeze-record",
        type=Path,
        default=None,
        help="cross-check the serving pins against this freeze record (JSON)",
    )
    serve.add_argument("--host", default=None, help="override server.host from the serving YAML")
    serve.add_argument(
        "--port", type=int, default=None, help="override server.port from the serving YAML"
    )
    return parser


def _dispatch(args: argparse.Namespace) -> int:
    if args.command == "smoke":
        return _smoke(args.config)
    if args.command == "protocol-audit":
        return _protocol_audit(args.protocol, args.split)
    if args.command == "build-manifest":
        return _build_manifest(
            args.la_root,
            args.config,
            args.out_dir,
            dry_run=args.dry_run,
            allow_missing=args.allow_missing,
            enforce_counts=not args.no_expected_counts,
        )
    if args.command == "reserve-development":
        return _reserve_development(
            args.manifest_dir,
            args.config,
            args.reservation_config,
            args.record_out,
            note=args.note,
            dry_run=args.dry_run,
            force=args.force,
        )
    if args.command == "extract-features":
        return _extract_features(
            args.manifest_dir,
            args.config,
            args.splits,
            args.out_dir,
            force=args.force,
            dry_run=args.dry_run,
        )
    if args.command == "train-lr":
        return _train_lr(
            args.manifest_dir,
            args.features_dir,
            args.config,
            args.protocol,
            args.frozen_record,
            args.out_dir,
        )
    if args.command == "cnn-pilot":
        return _cnn_pilot(
            args.out_dir,
            args.config,
            args.batch_sizes,
            args.n_warmup,
            args.n_timed,
        )
    if args.command == "train-cnn":
        return _train_cnn(
            args.manifest_dir,
            args.config,
            args.study_config,
            args.frozen_record,
            args.out_dir,
            args.seed,
            args.run_label,
            robustness_config_path=args.robustness_config if args.augmented else None,
            arm=args.arm,
            edge_policy_path=args.edge_policy,
            check_report_path=args.check_report,
        )
    if args.command == "eval-freeze":
        return _eval_freeze(
            args.manifest_dir,
            args.config,
            args.evaluation_config,
            args.bundles,
            args.out,
            dry_run=args.dry_run,
            reservation_record_path=args.reservation_record,
            expect_candidates_path=args.expect_candidates,
        )
    if args.command == "eval-score":
        return _eval_score(
            args.manifest_dir,
            args.config,
            args.freeze_record,
            args.store,
            args.partition,
            resume=args.resume,
            max_clips=args.max_clips,
            torch_threads=args.torch_threads,
            dev_store=args.dev_store,
            workers=args.workers,
            second_run_reason=args.second_run_reason,
        )
    if args.command == "eval-report":
        return _eval_report(
            args.freeze_record,
            args.store,
            args.out_dir,
            with_bootstrap=args.bootstrap,
            dev_store=args.dev_store,
            workers=args.workers,
            manifest_dir=args.manifest_dir,
            evaluation_config_path=args.evaluation_config,
        )
    if args.command == "eval-supplement":
        return _eval_supplement(
            args.freeze_record,
            args.store,
            args.out_dir,
            spec_path=args.spec,
            workers=args.workers,
            authorization=args.authorization,
        )
    if args.command == "explore-data":
        return _explore_data(
            args.stage,
            args.manifest_dir,
            args.config,
            args.spec,
            args.out_dir,
            args.report_dir,
            workers=args.workers,
            rerun_reason=args.rerun_reason,
        )
    if args.command == "probe-dev":
        return _probe_dev(args)
    if args.command == "compare-silence":
        return _compare_silence(args)
    if args.command == "check-treatment":
        return _check_treatment(args)
    if args.command == "build-df-manifest":
        return _build_df_manifest(args)
    if args.command == "serve":
        from voice_detector.serving.cli import run_serve

        return run_serve(
            config_path=args.config,
            serving_config_path=args.serving_config,
            check=args.check,
            freeze_record=args.freeze_record,
            host=args.host,
            port=args.port,
        )
    return 2


def main(argv: Sequence[str] | None = None) -> int:
    try:
        return _dispatch(build_parser().parse_args(argv))
    except ValueError as error:
        # Imported in the handler, not at entry: this module keeps numpy and librosa out
        # of a command that does not need them (see ``_extract_features``).
        from voice_detector.preprocessing import PreprocessingConfigError

        if not isinstance(error, PreprocessingConfigError):
            raise
        # Every command loads its configuration through ``load_config``, which refuses an
        # audio section no path can honour (#137). None of those call sites is inside a
        # ``try``, so the refusal arrives here; keep it that way. The error subclasses
        # ValueError, so a future ``try`` around a ``load_config`` call would relabel it
        # as that command's own reason and lose R1's message.
        return _refuse("config_invalid", detail=str(error))


if __name__ == "__main__":
    sys.exit(main())
