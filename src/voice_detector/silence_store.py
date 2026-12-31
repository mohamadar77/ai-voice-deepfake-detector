"""probe-dev's store: everything its report reads, in a folder git ignores (#84).

The per-clip files hold clip and speaker IDs, so they are never committed.
``store.json`` is written last and names every file with its SHA-256: a report
is built only from a store that has it, whose files still match and whose files
agree with each other. That is what lets a report be rebuilt without scoring
anything again.

``attempts/`` holds one record per scoring attempt, written before anything is
scored and never moved aside: the history of runs is read from there.

No audio and no torch here.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import re
import uuid
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# v2 adds column_means.csv, natural_select.csv and run.json; the condition files
# and facts.csv keep their v1 columns. v1 never held a real run.
STORE_VERSION = "silence-probe-store-v2"
STORE_DIR_NAME = "store"
STORE_META_NAME = "store.json"
PARITY_NAME = "parity.json"
FACTS_NAME = "facts"
COLUMN_MEANS_NAME = "column_means"
NATURAL_SELECT_NAME = "natural_select"
RUN_NAME = "run"
ATTEMPTS_DIR_NAME = "attempts"
ATTEMPT_VERSION = "silence-probe-attempt-v1"
_ATTEMPT_FILE = re.compile(r"[0-9a-f]{32}\.json")

# E0's conditions, in the order they run.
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
# Added by silence-probes-v3, for the models trained after E0 (revision 2, rule C).
TREATED_CONDITIONS = ("treated", "treated-no-fill")
EDITED = "edited"
SKIP_REASONS = ("short_core", "no_edges", "kept_original")

# Read by WP3c: keep these columns stable.
STORE_COLUMNS = (
    "condition",
    "clip_id",
    "group",
    "speaker_id",
    "model",
    "score",
    "edges_left_out_score",
    "edit",
    "silent_last_window",
)
FACT_COLUMNS = (
    "clip_id",
    "group",
    "speaker_id",
    "n_samples",
    "core_start",
    "core_stop",
    "kept_whole",
    "n_windows",
    "edge_columns",
    "silent_last_window",
    "short_core",
)
COLUMN_MEAN_COLUMNS = ("clip_id", "model", "edge_column_mean", "speech_column_mean")
NATURAL_SELECT_COLUMNS = ("clip_id", "model", "score")


class ProbeRefused(ValueError):
    """A guard stopped the run. ``reason`` and ``details`` explain it as data."""

    def __init__(self, reason: str, **details: Any) -> None:
        super().__init__(f"{reason}: {details}")
        self.reason = reason
        self.details = details


def canonical_json(value: Any) -> str:
    return json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f"{path.name}.tmp")
    temp.write_text(text, encoding="utf-8")
    os.replace(temp, path)


def _store_file(out_dir: Path, name: str) -> Path:
    suffix = "json" if name == RUN_NAME else "csv"
    return Path(out_dir) / STORE_DIR_NAME / f"{name}.{suffix}"


def _write(out_dir: Path, name: str, text: str) -> str:
    atomic_write(_store_file(out_dir, name), text)
    return hashlib.sha256(text.encode()).hexdigest()


def _csv_text(columns: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(columns)
    writer.writerows(rows)
    return buffer.getvalue()


def _number(value: float | None) -> str:
    """A float that reads back exactly; empty for a missing value."""

    return "" if value is None else repr(float(value))


def _optional(text: str) -> float | None:
    return float(text) if text else None


def write_facts(out_dir: Path, facts: Mapping[str, Any]) -> str:
    """One row per ``select`` clip, sorted by ID; ``edge_columns`` is per window, ``;``-joined."""

    rows = []
    for clip_id in sorted(facts):
        fact = facts[clip_id]
        rows.append(
            [
                clip_id,
                fact.group,
                fact.speaker_id,
                fact.n_samples,
                *fact.core,
                int(fact.kept_whole),
                fact.n_windows,
                ";".join(str(n) for n in fact.edge_columns),
                int(fact.silent_last_window),
                int(fact.short_core),
            ]
        )
    return _write(out_dir, FACTS_NAME, _csv_text(FACT_COLUMNS, rows))


def write_condition(out_dir: Path, condition: str, records: Sequence[Mapping[str, Any]]) -> str:
    """Write one condition's rows in one step; return the file's hash."""

    rows = [
        [record[key] for key in STORE_COLUMNS]
        for record in sorted(records, key=lambda r: (r["clip_id"], r["model"]))
    ]
    return _write(out_dir, condition, _csv_text(STORE_COLUMNS, rows))


def write_column_means(
    out_dir: Path,
    means: Mapping[str, Mapping[str, tuple[float | None, float | None]]],
) -> str:
    """Each model's mean edge-column and speech-column score per subset clip."""

    rows = [
        [clip_id, model, _number(means[model][clip_id][0]), _number(means[model][clip_id][1])]
        for model in sorted(means)
        for clip_id in sorted(means[model])
    ]
    return _write(out_dir, COLUMN_MEANS_NAME, _csv_text(COLUMN_MEAN_COLUMNS, rows))


def write_natural_select(out_dir: Path, natural: Mapping[str, Mapping[str, float]]) -> str:
    """Each model's natural score of every ``select`` clip the gate reads."""

    rows = [
        [clip_id, model, _number(natural[model][clip_id])]
        for model in sorted(natural)
        for clip_id in sorted(natural[model])
    ]
    return _write(out_dir, NATURAL_SELECT_NAME, _csv_text(NATURAL_SELECT_COLUMNS, rows))


def write_run(out_dir: Path, run: Mapping[str, Any]) -> str:
    """What the report needs that is not per clip: provenance, gate, pools, history."""

    return _write(out_dir, RUN_NAME, canonical_json(run))


def write_meta(out_dir: Path, meta: Mapping[str, Any]) -> str:
    """``store.json``, the last file of a run; return its hash."""

    text = canonical_json(meta)
    atomic_write(Path(out_dir) / STORE_META_NAME, text)
    return hashlib.sha256(text.encode()).hexdigest()


def _read_meta(out_dir: Path) -> tuple[dict[str, Any], str]:
    path = Path(out_dir) / STORE_META_NAME
    if not path.is_file():
        raise ProbeRefused(
            "store_incomplete",
            file=STORE_META_NAME,
            hint="no finished run is stored here: a run that failed the gate or stopped "
            "while scoring cannot give a report",
        )
    data = path.read_bytes()
    try:
        meta = json.loads(data.decode("utf-8"))
        version = meta["schema_version"]
    except (ValueError, KeyError, TypeError) as error:
        raise ProbeRefused("store_mismatch", file=STORE_META_NAME) from error
    if version != STORE_VERSION:
        raise ProbeRefused("store_version", found=version, expected=STORE_VERSION)
    return meta, hashlib.sha256(data).hexdigest()


def _verified(out_dir: Path, name: str, meta: Mapping[str, Any]) -> str:
    path = _store_file(out_dir, name)
    if not path.is_file():
        raise ProbeRefused("store_mismatch", file=path.name, detail="missing")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != meta["files_sha256"].get(name):
        raise ProbeRefused("store_mismatch", file=path.name)
    return data.decode("utf-8")


def _rows(text: str) -> list[dict[str, str]]:
    return list(csv.DictReader(text.splitlines()))


def read_run(out_dir: Path) -> tuple[dict[str, Any], str]:
    """``run.json`` of the finished run in ``out_dir``, checked, and the store's hash."""

    meta, sha256 = _read_meta(out_dir)
    return json.loads(_verified(out_dir, RUN_NAME, meta)), sha256


def read_condition(out_dir: Path, condition: str) -> list[dict[str, str]]:
    """One CSV file of the store, only if it is the one ``store.json`` names."""

    meta, _ = _read_meta(out_dir)
    return _rows(_verified(out_dir, condition, meta))


def subset_digest(pairs: Iterable[tuple[str, str]]) -> str:
    """The hash of a probe subset, from its ``(clip_id, group)`` pairs."""

    digest = hashlib.sha256()
    for clip_id, group in sorted(pairs):
        digest.update(f"{clip_id}|{group}\n".encode())
    return digest.hexdigest()


@dataclass(frozen=True)
class StoredRun:
    """A finished run read back from its store: all a report is built from.

    The clips are the probe subset, sorted by ID; ``groups``, ``speakers`` and
    ``silent_last_window`` follow that order.
    """

    run: Mapping[str, Any]  # run.json
    sha256: str  # of store.json
    ids: tuple[str, ...]
    groups: tuple[str, ...]
    speakers: tuple[str, ...]
    silent_last_window: tuple[bool, ...]
    scores: Mapping[str, Mapping[str, Mapping[str, float]]]  # condition, model, clip
    left_out: Mapping[str, Mapping[str, float | None]]  # model, clip
    column_means: Mapping[str, Mapping[str, tuple[float | None, float | None]]]
    edits: Mapping[str, Mapping[str, str]]  # condition, clip
    # The whole select role (WP3c): facts.csv by clip ID, and natural_select.csv.
    select: Mapping[str, Mapping[str, str]] = field(default_factory=dict)
    natural_select: Mapping[str, Mapping[str, float]] = field(default_factory=dict)  # model, clip


def _require(condition: bool, file: str, detail: str) -> None:
    if not condition:
        raise ProbeRefused("store_mismatch", file=file, detail=detail)


def _finite(text: str, file: str) -> float:
    try:
        value = float(text)
    except ValueError:
        value = math.nan  # an empty or malformed value is refused like a non-finite one
    _require(math.isfinite(value), file, "a value is not finite")
    return value


def _keyed(
    rows: Sequence[Mapping[str, str]], file: str
) -> dict[tuple[str, str], Mapping[str, str]]:
    """Rows by ``(clip_id, model)``; a repeated pair is refused."""

    keyed = {(row["clip_id"], row["model"]): row for row in rows}
    _require(len(keyed) == len(rows), file, "a clip and model appear twice")
    return keyed


def load_store(out_dir: Path) -> StoredRun:
    """Every file of a finished run, checked against ``store.json`` and each other.

    Each condition must hold exactly one row per subset clip and model, agreeing
    with ``facts.csv`` on the clip; natural scores must be the ones the gate
    read; and the subset must hash to what the run recorded. Donor hashes can
    only be compared between ``run.json`` and ``store.json``: donors are not stored.
    """

    meta, sha256 = _read_meta(out_dir)
    try:
        return _load(out_dir, meta, sha256)
    except ProbeRefused:
        raise
    except (KeyError, ValueError, TypeError, AttributeError) as error:
        raise ProbeRefused(
            "store_mismatch",
            file=STORE_META_NAME,
            detail=f"the store cannot be parsed: {type(error).__name__}",
        ) from error


def _load(out_dir: Path, meta: Mapping[str, Any], sha256: str) -> StoredRun:
    conditions = list(meta["conditions"])
    _require(
        sorted(conditions)
        in (sorted(CONDITIONS), sorted(CONDITIONS + TREATED_CONDITIONS)),
        STORE_META_NAME,
        "conditions are not a declared set",
    )
    texts = {
        name: _verified(out_dir, name, meta)
        for name in (*conditions, FACTS_NAME, COLUMN_MEANS_NAME, NATURAL_SELECT_NAME, RUN_NAME)
    }
    run = json.loads(texts[RUN_NAME])
    models = list(run["models"])
    for key in ("models", "smoke", "subset_sha256", "donor_sha256"):
        _require(run[key] == meta[key], RUN_NAME, f"{key} differs from store.json")
    pools = {label: entry["sha256"] for label, entry in run["room_tone"].items()}
    _require(pools == meta["room_tone_sha256"], RUN_NAME, "room tone differs from store.json")

    rows = _rows(texts[FACTS_NAME])
    facts = {
        row["clip_id"]: (row["group"], row["speaker_id"], row["silent_last_window"]) for row in rows
    }
    _require(len(facts) == len(rows), FACTS_NAME, "a clip appears twice")

    gate_rows = _keyed(_rows(texts[NATURAL_SELECT_NAME]), NATURAL_SELECT_NAME)
    _require(
        set(gate_rows) == {(c, m) for c in facts for m in models},
        NATURAL_SELECT_NAME,
        "not one score per select clip and model",
    )
    natural_select: dict[str, dict[str, float]] = {model: {} for model in models}
    for (clip_id, model), row in gate_rows.items():
        natural_select[model][clip_id] = _finite(row["score"], NATURAL_SELECT_NAME)

    natural = _keyed(_rows(texts["natural"]), "natural")
    ids = tuple(sorted({clip_id for clip_id, _ in natural}))
    _require(set(ids) <= set(facts), "natural", "a clip is not in facts.csv")
    if run["all_spoof"]:
        _require(len(ids) == len(facts), "natural", "all spoof clips were drawn, some are missing")
    pairs = {(c, m) for c in ids for m in models}

    scores: dict[str, dict[str, dict[str, float]]] = {}
    edits: dict[str, dict[str, str]] = {}
    left_out: dict[str, dict[str, float | None]] = {model: {} for model in models}
    for condition in ("natural", *(c for c in conditions if c != "natural")):
        keyed = natural if condition == "natural" else _keyed(_rows(texts[condition]), condition)
        _require(set(keyed) == pairs, condition, "not one row per subset clip and model")
        scores[condition] = {model: {} for model in models}
        edits[condition] = {}
        for (clip_id, model), row in keyed.items():
            _require(row["condition"] == condition, condition, "a row of another condition")
            clip = (row["group"], row["speaker_id"], row["silent_last_window"])
            _require(clip == facts[clip_id], condition, "a clip differs from facts.csv")
            score = _finite(row["score"], condition)
            how = row["edit"]
            known = ("natural",) if condition == "natural" else (EDITED, *SKIP_REASONS)
            _require(how in known, condition, "an unknown edit label")
            _require(
                edits[condition].setdefault(clip_id, how) == how,
                condition,
                "the models of a clip differ in its edit",
            )
            if how in SKIP_REASONS:
                _require(
                    score == scores["natural"][model][clip_id],
                    condition,
                    "a skipped clip does not keep its natural score",
                )
            scores[condition][model][clip_id] = score
            if condition == "natural":
                _require(
                    score == float(gate_rows[clip_id, model]["score"]),
                    condition,
                    "a score differs from natural_select.csv",
                )
                text = row["edges_left_out_score"]
                left_out[model][clip_id] = _finite(text, condition) if text else None
            else:
                _require(not row["edges_left_out_score"], condition, "an unexpected left-out score")

    means = _keyed(_rows(texts[COLUMN_MEANS_NAME]), COLUMN_MEANS_NAME)
    _require(set(means) == pairs, COLUMN_MEANS_NAME, "not one row per subset clip and model")
    column_means: dict[str, dict[str, tuple[float | None, float | None]]] = {
        model: {} for model in models
    }
    for (clip_id, model), row in means.items():
        edge, speech = (
            _finite(row[name], COLUMN_MEANS_NAME) if row[name] else None
            for name in ("edge_column_mean", "speech_column_mean")
        )
        column_means[model][clip_id] = (edge, speech)

    groups = tuple(facts[c][0] for c in ids)
    _require(
        subset_digest(zip(ids, groups, strict=True)) == run["subset_sha256"],
        RUN_NAME,
        "the rows do not hash to the recorded subset",
    )
    return StoredRun(
        run=run,
        sha256=sha256,
        ids=ids,
        groups=groups,
        speakers=tuple(facts[c][1] for c in ids),
        silent_last_window=tuple(facts[c][2] == "1" for c in ids),
        scores=scores,
        left_out=left_out,
        column_means=column_means,
        edits=edits,
        select={row["clip_id"]: dict(row) for row in sorted(rows, key=lambda r: r["clip_id"])},
        natural_select=natural_select,
    )


# -- the attempt records ------------------------------------------------------


def write_attempt(out_dir: Path, record: Mapping[str, Any]) -> None:
    """Write one attempt's record in one step, as ``attempts/<run_id>.json``."""

    path = Path(out_dir) / ATTEMPTS_DIR_NAME / f"{record['run_id']}.json"
    atomic_write(path, canonical_json(record))


def read_attempts(out_dir: Path) -> list[dict[str, Any]]:
    """Every attempt recorded in ``out_dir``, oldest name first.

    A record that cannot be read is still an attempt: it comes back with its run
    ID from the file name and the file's hash, so that it is never left out.
    """

    folder = Path(out_dir) / ATTEMPTS_DIR_NAME
    if not folder.is_dir():
        return []
    records = []
    for path in sorted(folder.iterdir()):
        if not _ATTEMPT_FILE.fullmatch(path.name):
            continue
        data = path.read_bytes()
        try:
            record = json.loads(data.decode("utf-8"))
            whole = record["run_id"] == path.stem and all(
                isinstance(entry, dict) for entry in record["earlier"]
            )
        except (ValueError, KeyError, TypeError):
            whole = False
        if not whole:
            digest = hashlib.sha256(data).hexdigest()
            record = {"run_id": path.stem, "unreadable": True, "sha256": digest}
        records.append(record)
    return records


def set_store_aside(out_dir: Path) -> None:
    """Move an earlier run's files out of the way, so two runs' files never mix."""

    old = [Path(out_dir) / name for name in (STORE_DIR_NAME, STORE_META_NAME, PARITY_NAME)]
    old = [path for path in old if path.exists()]
    if not old:
        return
    aside = Path(out_dir) / f"previous-{uuid.uuid4().hex[:8]}"
    aside.mkdir()
    for path in old:
        path.rename(aside / path.name)
