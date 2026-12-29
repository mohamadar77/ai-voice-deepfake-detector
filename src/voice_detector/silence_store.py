"""probe-dev's store: everything its report reads, in a folder git ignores (#84).

The per-clip files hold clip and speaker IDs, so they are never committed.
``store.json`` is written last and names every file with its SHA-256: a report
is built only from a store that has it and whose files still match. That is what
lets a report be rebuilt without scoring anything again.

No audio and no torch here.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# v2 adds column_means.csv, natural_select.csv and run.json; the condition files
# and facts.csv keep their v1 columns. v1 never held a real run.
STORE_VERSION = "silence-probe-store-v2"
STORE_DIR_NAME = "store"
STORE_META_NAME = "store.json"
PARITY_NAME = "parity.json"
UNFINISHED_NAME = "unfinished_run.json"
FACTS_NAME = "facts"
COLUMN_MEANS_NAME = "column_means"
NATURAL_SELECT_NAME = "natural_select"
RUN_NAME = "run"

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


def load_store(out_dir: Path) -> StoredRun:
    """Every file of a finished run, each checked against ``store.json``."""

    meta, sha256 = _read_meta(out_dir)
    conditions = list(meta["conditions"])
    texts = {
        name: _verified(out_dir, name, meta)
        for name in (*conditions, FACTS_NAME, COLUMN_MEANS_NAME, NATURAL_SELECT_NAME, RUN_NAME)
    }
    run = json.loads(texts[RUN_NAME])
    models = run["models"]
    scores: dict[str, dict[str, dict[str, float]]] = {}
    edits: dict[str, dict[str, str]] = {}
    left_out: dict[str, dict[str, float | None]] = {model: {} for model in models}
    facts: dict[str, tuple[str, str, bool]] = {}
    for condition in conditions:
        scores[condition] = {model: {} for model in models}
        edits[condition] = {}
        for row in _rows(texts[condition]):
            clip_id, model = row["clip_id"], row["model"]
            scores[condition][model][clip_id] = float(row["score"])
            edits[condition][clip_id] = row["edit"]
            if condition == "natural":
                left_out[model][clip_id] = _optional(row["edges_left_out_score"])
                facts[clip_id] = (
                    row["group"],
                    row["speaker_id"],
                    row["silent_last_window"] == "1",
                )
    column_means: dict[str, dict[str, tuple[float | None, float | None]]] = {
        model: {} for model in models
    }
    for row in _rows(texts[COLUMN_MEANS_NAME]):
        column_means[row["model"]][row["clip_id"]] = (
            _optional(row["edge_column_mean"]),
            _optional(row["speech_column_mean"]),
        )
    ids = tuple(sorted(facts))
    return StoredRun(
        run=run,
        sha256=sha256,
        ids=ids,
        groups=tuple(facts[c][0] for c in ids),
        speakers=tuple(facts[c][1] for c in ids),
        silent_last_window=tuple(facts[c][2] for c in ids),
        scores=scores,
        left_out=left_out,
        column_means=column_means,
        edits=edits,
    )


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
