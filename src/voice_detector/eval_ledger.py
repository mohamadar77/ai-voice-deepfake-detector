"""Local record of every evaluation-partition run (#163).

A freeze record is a tracked file, so ``git checkout`` can return it to FROZEN. This
ledger is kept outside the repository and the artifacts folder. It stops the commands
from scoring an already evaluated test set again without a recorded reason, and from
writing a second final report for a run.

It guards against accidental repeats by one user on one host. Another host, user or
ledger folder, a deleted or restored ledger, older code and re-encoded audio are not
covered.

Rows are only ever added. A run's state is derived from its events. Runs are related
when their test sets share a clip. When a run writes a progress event, every related
run that was already claimed and is not reported is closed (superseded), so that two
runs' results cannot be compared before one is chosen.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import sqlite3
import uuid
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from voice_detector.eval_ledger_sentinels import LA_2019_PREFIX_LENGTH, LA_2019_SENTINELS

LEDGER_DIR_ENV = "VOICE_DETECTOR_LEDGER_DIR"
LEDGER_VERSION = 1
# The key under which a run's ID is pinned in its prediction store.
RUN_ID_KEY = "evaluation_run_id"

CLAIMED = "claimed"
COMMIT_STARTED = "commit_started"
CONDITION_COMMITTED = "condition_committed"
WIRING_FAILED = "wiring_failed"
COMPLETED = "completed"
ATTEMPT_ENDED = "attempt_ended"
REPORT_STARTED = "report_started"
REPORTED = "reported"
_PROGRESS_EVENTS = (COMMIT_STARTED, REPORT_STARTED)


@dataclass(frozen=True)
class KnownRun:
    """An evaluation that was run before this ledger existed.

    ``sentinels`` are prefixes of the smallest audio checksums of its test set. A set
    that shares a large part of it holds some of them, so it is recognised as a repeat.
    A small part can be missed.
    """

    name: str
    test_set: str
    sentinels: frozenset[str]


# ASVspoof 2019 LA evaluation, scored and reported for v0.1.0: 71,237 clips.
KNOWN_RUNS: tuple[KnownRun, ...] = (
    KnownRun(
        name="v0.1.0 (2019 LA evaluation, REPORTED)",
        test_set="d552642f4987cbd37eb504051a76ac24dc0bf0a3db09e7ddafc467f793d31ae1",
        sentinels=frozenset(
            LA_2019_SENTINELS[i : i + LA_2019_PREFIX_LENGTH]
            for i in range(0, len(LA_2019_SENTINELS), LA_2019_PREFIX_LENGTH)
        ),
    ),
)


class LedgerError(ValueError):
    """The ledger refuses a run, or cannot be read."""

    def __init__(self, message: str, reason: str) -> None:
        super().__init__(message)
        self.reason = reason


def ledger_dir() -> Path:
    """The ledger's folder: the environment override, else the user's state folder."""

    override = os.environ.get(LEDGER_DIR_ENV)
    if override:
        folder = Path(override).expanduser()
        if not folder.is_absolute():  # it would differ from one working folder to the next
            raise LedgerError(
                f"{LEDGER_DIR_ENV} must be an absolute path, not {override!r}",
                "ledger_dir_invalid",
            )
        return folder.resolve()
    state = Path(os.environ.get("XDG_STATE_HOME") or "~/.local/state").expanduser()
    if not state.is_absolute():  # the XDG rule: a relative value is ignored
        state = Path("~/.local/state").expanduser()
    return state.resolve() / "voice-detector"


def evaluation_checksums(rows: Iterable[Mapping[str, Any]]) -> frozenset[str]:
    """The audio checksums of the evaluation partition: the identity of a test set.

    Clip IDs and labels are left out: the same audio renamed or relabelled is still
    the same test set.
    """

    return frozenset(
        str(row["checksum_sha256"]) for row in rows if row.get("official_split") == "evaluation"
    )


def test_set_key(checksums: Iterable[str]) -> str:
    return hashlib.sha256("\n".join(sorted(set(checksums))).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Event:
    number: int
    run_id: str
    utc: str
    event: str
    detail: dict[str, Any]


@dataclass(frozen=True)
class Run:
    run_id: str
    test_set: str
    freeze_identity: str
    manifest_hash: str
    store_path: str
    claimed_utc: str
    reason: str | None
    git_commit: str
    events: tuple[Event, ...]

    def has(self, event: str) -> bool:
        return any(e.event == event for e in self.events)

    def last(self, event: str) -> Event | None:
        return next((e for e in reversed(self.events) if e.event == event), None)

    @property
    def store(self) -> str:
        """Where the run's store is: the one it last wrote to, else the claimed one."""

        written = self.last(COMMIT_STARTED)
        return str(written.detail.get("store", self.store_path) if written else self.store_path)


_SCHEMA = """
CREATE TABLE runs (
    run_id TEXT PRIMARY KEY, test_set TEXT NOT NULL, freeze_identity TEXT NOT NULL,
    manifest_hash TEXT NOT NULL, store_path TEXT NOT NULL, claimed_utc TEXT NOT NULL,
    reason TEXT, git_commit TEXT NOT NULL
);
CREATE TABLE events (
    number INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL REFERENCES runs(run_id),
    utc TEXT NOT NULL, event TEXT NOT NULL, detail TEXT NOT NULL
);
CREATE TABLE test_set_clips (
    test_set TEXT NOT NULL, checksum TEXT NOT NULL, PRIMARY KEY (test_set, checksum)
);
CREATE INDEX idx_test_set_clips_checksum ON test_set_clips(checksum);
"""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class Ledger:
    """The open ledger. It holds the folder's lock until :meth:`close`.

    A ledger that does not exist yet is held in memory; the first claim writes it,
    so a command that is refused leaves none behind.
    """

    def __init__(self, path: Path, conn: sqlite3.Connection, lock: int, created: bool) -> None:
        self.path = path
        # There was no ledger file when this one was opened.
        self.created = created
        self._pending = created
        self._conn = conn
        self._lock = lock
        # The test sets related to each set; a large set is slow to look up again.
        self._related: dict[str, set[str]] = {}

    def close(self) -> None:
        self._conn.close()
        os.close(self._lock)

    def __enter__(self) -> Ledger:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def runs(self) -> list[Run]:
        events: dict[str, list[Event]] = {}
        for number, run_id, utc, event, detail in self._conn.execute(
            "SELECT number, run_id, utc, event, detail FROM events ORDER BY number"
        ):
            events.setdefault(run_id, []).append(
                Event(number, run_id, utc, event, json.loads(detail))
            )
        return [
            Run(*row, events=tuple(events.get(row[0], ())))
            for row in self._conn.execute(
                "SELECT run_id, test_set, freeze_identity, manifest_hash, store_path, "
                "claimed_utc, reason, git_commit FROM runs ORDER BY rowid"
            )
        ]

    def run(self, run_id: str) -> Run | None:
        return next((r for r in self.runs() if r.run_id == run_id), None)

    def related_test_sets(self, checksums: frozenset[str]) -> set[str]:
        """The recorded test sets that share at least one clip with ``checksums``."""

        self._conn.execute("CREATE TEMP TABLE IF NOT EXISTS wanted (checksum TEXT PRIMARY KEY)")
        self._conn.execute("DELETE FROM wanted")
        self._conn.executemany(
            "INSERT INTO wanted VALUES (?)", ((c,) for c in sorted(checksums))
        )
        found = {
            row[0]
            for row in self._conn.execute(
                "SELECT DISTINCT c.test_set FROM test_set_clips c "
                "JOIN wanted w ON w.checksum = c.checksum"
            )
        }
        self._conn.commit()
        return found

    def checksums(self, test_set: str) -> frozenset[str]:
        query = "SELECT checksum FROM test_set_clips WHERE test_set = ?"
        return frozenset(row[0] for row in self._conn.execute(query, (test_set,)))

    def related_runs(self, run: Run) -> list[Run]:
        sets = self._related.get(run.test_set)
        if sets is None:
            sets = self.related_test_sets(self.checksums(run.test_set))
            self._related[run.test_set] = sets
        return [r for r in self.runs() if r.run_id != run.run_id and r.test_set in sets]

    def is_superseded(self, run: Run) -> bool:
        """Whether a related run has made progress since this unreported run was claimed."""

        if run.has(REPORTED):
            return False
        claimed = run.events[0].number
        return any(
            e.event in _PROGRESS_EVENTS and e.number > claimed
            for other in self.related_runs(run)
            for e in other.events
        )

    def state(self, run: Run) -> str:
        if run.has(REPORTED):
            return "reported"
        if self.is_superseded(run):
            return "superseded"
        if run.has(WIRING_FAILED):
            return "failed"
        if run.has(REPORT_STARTED):
            return "reporting"
        if run.has(COMPLETED):
            return "completed"
        return "interrupted"

    def claim(
        self,
        checksums: frozenset[str],
        *,
        freeze_identity: str,
        manifest_hash: str,
        store_path: str,
        reason: str | None,
        git_commit: str,
    ) -> str:
        """Add a run. Whether it is allowed is the caller's check, under the same lock."""

        self._write_file()
        run_id = uuid.uuid4().hex
        key = test_set_key(checksums)
        now = _now()
        self._related.clear()
        with self._conn:
            self._conn.execute("BEGIN IMMEDIATE")
            self._conn.executemany(
                "INSERT OR IGNORE INTO test_set_clips VALUES (?, ?)",
                ((key, c) for c in sorted(checksums)),
            )
            self._conn.execute(
                "INSERT INTO runs VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    run_id, key, freeze_identity, manifest_hash, store_path, now, reason,
                    git_commit,
                ),
            )
            self._conn.execute(
                "INSERT INTO events (run_id, utc, event, detail) VALUES (?, ?, ?, ?)",
                (run_id, now, CLAIMED, "{}"),
            )
        return run_id

    def _write_file(self) -> None:
        """Put a ledger that is still in memory on disk, under the lock already held."""

        if not self._pending:
            return
        try:
            _create(self.path)
            conn = sqlite3.connect(self.path)
        except (sqlite3.DatabaseError, OSError) as exc:
            raise LedgerError(f"cannot write {self.path}: {exc}", "ledger_unreadable") from exc
        self._conn.close()
        self._conn = conn
        self._pending = False

    def record(self, run_id: str, event: str, detail: Mapping[str, Any] | None = None) -> None:
        with self._conn:
            self._conn.execute(
                "INSERT INTO events (run_id, utc, event, detail) VALUES (?, ?, ?, ?)",
                (run_id, _now(), event, json.dumps(dict(detail or {}), sort_keys=True)),
            )

    def describe(self, run: Run) -> dict[str, Any]:
        """A run as a report names it: no paths."""

        return {
            "run_id": run.run_id,
            "claimed_utc": run.claimed_utc,
            "reason": run.reason,
            "git_commit": run.git_commit,
            "state": self.state(run),
            "freeze_identity": run.freeze_identity,
            "test_set": run.test_set,
            "conditions_committed": sum(e.event == CONDITION_COMMITTED for e in run.events),
        }


def open_ledger(*, create: bool) -> Ledger | None:
    """Lock and open the ledger; ``None`` when there is none and ``create`` is false.

    With ``create``, a missing ledger is written only by its first claim. A file that is
    damaged or of another version is refused, never replaced.
    """

    folder = ledger_dir()
    path = folder / "evaluation_ledger.db"
    if not create and not path.exists():
        return None
    try:
        folder.mkdir(parents=True, exist_ok=True)
        lock = os.open(folder / "ledger.lock", os.O_RDWR | os.O_CREAT, 0o600)
    except OSError as exc:
        raise LedgerError(f"cannot use {folder}: {exc}", "ledger_unreadable") from exc
    try:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise LedgerError(
                "another evaluation scoring or report is running", "evaluation_running"
            ) from exc
        created = not path.exists()
        conn = sqlite3.connect(":memory:" if created else path)
        try:
            if created:
                _initialise(conn)
            version = conn.execute("PRAGMA user_version").fetchone()[0]
            check = conn.execute("PRAGMA quick_check").fetchone()[0]
            if version != LEDGER_VERSION or check != "ok":
                raise LedgerError(
                    f"{path} is not a version {LEDGER_VERSION} ledger; restore it from its "
                    "copy, do not delete it",
                    "ledger_unreadable",
                )
        except BaseException:
            conn.close()
            raise
    except (sqlite3.DatabaseError, OSError) as exc:
        os.close(lock)
        raise LedgerError(f"cannot read {path}: {exc}", "ledger_unreadable") from exc
    except BaseException:
        os.close(lock)
        raise
    return Ledger(path, conn, lock, created)


def _initialise(conn: sqlite3.Connection) -> None:
    conn.executescript(_SCHEMA)
    conn.execute(f"PRAGMA user_version = {LEDGER_VERSION}")
    conn.commit()


def _create(path: Path) -> None:
    """Build the file beside its place and rename it, so that a crash leaves no half."""

    staging = path.with_name(f".{path.name}.tmp-{uuid.uuid4().hex}")
    try:
        with contextlib.closing(sqlite3.connect(staging)) as conn:
            _initialise(conn)
        os.replace(staging, path)
    finally:
        staging.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# What the commands may do
# ---------------------------------------------------------------------------


def known_overlaps(checksums: frozenset[str]) -> list[str]:
    """Names of the pre-ledger evaluations whose test set this one shares."""

    key = test_set_key(checksums)
    prefixes = {c[:LA_2019_PREFIX_LENGTH] for c in checksums}
    return [k.name for k in KNOWN_RUNS if k.test_set == key or k.sentinels & prefixes]


def check_new_run(
    ledger: Ledger,
    checksums: frozenset[str],
    *,
    freeze_identity: str,
    reason: str | None,
    store_exists: bool,
) -> list[str]:
    """Allow a new run, or refuse; returns what was run before on this test set."""

    if store_exists:
        raise LedgerError(
            "a new evaluation run needs a --store that does not exist yet; to continue an "
            "interrupted run pass --resume",
            "evaluation_store_exists",
        )
    sets = ledger.related_test_sets(checksums)
    related = [r for r in ledger.runs() if r.test_set in sets]
    known = known_overlaps(checksums)
    earlier = known + [f"run {r.run_id} ({ledger.state(r)})" for r in related]
    if not earlier or reason is not None:
        return earlier
    detail = f"this test set was evaluated before: {', '.join(earlier)}"
    same = [r for r in related if r.freeze_identity == freeze_identity]
    open_runs = [r for r in same if ledger.state(r) == "interrupted"]
    if open_runs:
        raise LedgerError(
            f"{detail}; continue it with --resume --store {open_runs[-1].store}, or pass "
            "--second-run-reason",
            "evaluation_run_interrupted",
        )
    state = ledger.state(same[-1]) if same else None
    raise LedgerError(
        f"{detail}; a further run needs --second-run-reason",
        "evaluation_run_failed" if state == "failed" else "evaluation_already_run",
    )


def find_resumed_run(
    ledger: Ledger,
    *,
    freeze_identity: str,
    store_path: str,
    store_run_id: str | None,
    store_conditions: int,
    store_exists: bool,
) -> Run:
    """The run ``--resume`` continues, or a refusal.

    ``store_run_id`` and ``store_conditions`` are what the store holds now; a missing
    store has ``None`` and 0. A run that never wrote a score may continue into a store
    that does not exist yet, at any path.
    """

    if store_run_id is not None:
        run = ledger.run(store_run_id)
    else:  # no store yet, or a crash before the run's ID was pinned in it
        runs = ledger.runs()
        at_path = [r for r in runs if store_path in (r.store_path, r.store)]
        same = [r for r in runs if r.freeze_identity == freeze_identity]
        open_here = [r for r in at_path if ledger.state(r) == "interrupted"]
        unwritten = [] if store_exists else [
            r for r in same
            if not r.has(COMMIT_STARTED) and ledger.state(r) == "interrupted"
        ]
        run = (open_here or unwritten or at_path or [None])[-1]
    if run is None:
        hint = "".join(
            f"; run {r.run_id} wrote to {r.store}"
            for r in ledger.runs()
            if r.freeze_identity == freeze_identity and ledger.state(r) == "interrupted"
        )
        raise LedgerError(
            f"the ledger {ledger.path} holds no run for this store{hint}",
            "evaluation_run_not_found",
        )
    if run.freeze_identity != freeze_identity:
        raise LedgerError(
            "the store's run was claimed under another freeze record", "evaluation_run_mismatch"
        )
    state = ledger.state(run)
    if state == "superseded":
        raise LedgerError(
            "a later run on this test set has made progress; this one is closed",
            "evaluation_run_superseded",
        )
    if state == "failed":
        raise LedgerError(
            "the wiring check failed; a further run needs --second-run-reason",
            "evaluation_run_failed",
        )
    if state in ("reporting", "reported"):
        raise LedgerError(f"this run is {state}; it is not scored again", "evaluation_already_run")
    committed = sum(e.event == CONDITION_COMMITTED for e in run.events)
    lost = store_run_id is None and run.has(COMMIT_STARTED)
    if lost or store_conditions < committed:
        raise LedgerError(
            "the run saved scores that this store does not hold; restore its store, or start "
            "a new run with --second-run-reason",
            "evaluation_store_lost",
        )
    return run


@dataclass(frozen=True)
class ReportPlan:
    run: Run
    # Set when the report is already recorded and only the freeze record is behind.
    reported_hash: str | None = None


def check_report(
    ledger: Ledger | None,
    *,
    store_run_id: str | None,
    freeze_identity: str,
    predictions_hash: str,
    out_dir: str,
    record_state: str,
) -> ReportPlan:
    """Allow the locked report of a run into ``out_dir``, or refuse."""

    run = None if ledger is None or store_run_id is None else ledger.run(store_run_id)
    if ledger is None or run is None:
        raise LedgerError(
            f"the ledger in {ledger_dir()} holds no run for this store; the report runs "
            "against the ledger that scored it",
            "evaluation_run_not_found",
        )
    if run.freeze_identity != freeze_identity:
        raise LedgerError(
            "the store's run was claimed under another freeze record", "evaluation_run_mismatch"
        )
    state = ledger.state(run)
    if state in ("superseded", "failed"):
        raise LedgerError(f"this run is {state}; it is not reported", f"evaluation_run_{state}")
    completed = run.last(COMPLETED)
    if completed is None:
        raise LedgerError(
            "the run did not finish scoring; continue it with eval-score --resume",
            "evaluation_run_incomplete",
        )
    if completed.detail.get("predictions_hash") != predictions_hash:
        raise LedgerError("the store is not the one the run completed", "store_hash_mismatch")
    reported, started = run.last(REPORTED), run.last(REPORT_STARTED)
    if reported is not None:
        if record_state == "SCORED" and reported.detail.get("out_dir") == out_dir:
            return ReportPlan(run, str(reported.detail["report_hash"]))
        advice = "if the freeze record was reset, restore its REPORTED copy"
        if record_state == "SCORED":  # a crash before the record was saved as REPORTED
            advice = f"finish its record with --out-dir {reported.detail.get('out_dir')}"
        raise LedgerError(
            f"this run has its final report, hash {reported.detail.get('report_hash')}; {advice}",
            "evaluation_already_reported",
        )
    if started is None and record_state != "FROZEN":
        raise LedgerError(
            f"the record is {record_state} but the ledger never started this run's report, so "
            "the ledger is an old copy",
            "ledger_behind_record",
        )
    if started is not None and started.detail.get("out_dir") != out_dir:
        raise LedgerError(
            "this run's report was started in another folder; finish it with --out-dir "
            f"{started.detail.get('out_dir')}",
            "report_started_elsewhere",
        )
    return ReportPlan(run)


def report_provenance(ledger: Ledger, run: Run) -> dict[str, Any]:
    """The run and every other run on its test set, as the report names them."""

    return {
        "run": ledger.describe(run),
        "other_runs": [ledger.describe(r) for r in ledger.related_runs(run)],
        "earlier_evaluations": known_overlaps(ledger.checksums(run.test_set)),
    }
