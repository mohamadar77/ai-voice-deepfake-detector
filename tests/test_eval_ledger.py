"""The evaluation ledger on its own: what counts as a repeat, and which run stays open."""

from __future__ import annotations

import hashlib
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from voice_detector import eval_ledger as el

_CLIPS = frozenset(hashlib.sha256(str(i).encode()).hexdigest() for i in range(10))


def _claim(ledger: el.Ledger, clips=_CLIPS, *, identity="id", store="/s/a.db", reason=None) -> str:
    return ledger.claim(
        clips, freeze_identity=identity, manifest_hash="m", store_path=store, reason=reason,
        git_commit="c",
    )


def _new(ledger: el.Ledger, clips=_CLIPS, *, identity="id", reason=None) -> list[str]:
    return el.check_new_run(
        ledger, clips, freeze_identity=identity, reason=reason, store_exists=False
    )


def _resume(
    ledger: el.Ledger, run_id: str | None, conditions: int = 0, store="/s/a.db",
    identity="id",
) -> el.Run:
    return el.find_resumed_run(
        ledger, freeze_identity=identity, store_path=store, store_run_id=run_id,
        store_conditions=conditions, store_exists=run_id is not None,
    )


def _refused(reason: str, action) -> None:
    with pytest.raises(el.LedgerError) as caught:
        action()
    assert caught.value.reason == reason


@pytest.fixture
def ledger():
    with el.open_ledger(create=True) as opened:
        yield opened


def test_the_test_set_is_the_evaluation_audio_only():
    rows = [
        {"official_split": "evaluation", "checksum_sha256": "a", "clip_id": "x"},
        {"official_split": "development", "checksum_sha256": "b", "clip_id": "y"},
    ]

    assert el.evaluation_checksums(rows) == {"a"}


@pytest.mark.parametrize(
    "clips",
    [_CLIPS, frozenset(list(_CLIPS)[1:]), frozenset([next(iter(_CLIPS)), "f" * 64])],
    ids=["same", "one clip dropped", "one clip shared"],
)
def test_shared_audio_needs_a_reason_even_under_another_record(ledger, clips):
    _claim(ledger)

    _refused("evaluation_already_run", lambda: _new(ledger, clips, identity="other"))
    assert _new(ledger, clips, identity="other", reason="second look")


def test_disjoint_audio_is_a_first_run(ledger):
    _claim(ledger)

    assert _new(ledger, frozenset({"f" * 64})) == []


def test_the_published_2019_la_evaluation_is_known_to_an_empty_ledger(ledger):
    known = el.KNOWN_RUNS[0]
    some = frozenset({next(iter(known.sentinels)) + "0" * 48, "f" * 64})

    assert len(known.sentinels) == 1024
    _refused("evaluation_already_run", lambda: _new(ledger, some))
    assert known.name in _new(ledger, some, reason="reproduction")


def test_a_new_run_never_takes_an_existing_store(ledger):
    _refused(
        "evaluation_store_exists",
        lambda: el.check_new_run(
            ledger, _CLIPS, freeze_identity="id", reason="r", store_exists=True
        ),
    )


def test_a_claim_alone_closes_no_earlier_run(ledger):
    first = _claim(ledger)
    ledger.record(first, el.COMPLETED, {"predictions_hash": "h"})
    _claim(ledger, store="/s/b.db", reason="again")

    assert ledger.state(ledger.run(first)) == "completed"


@pytest.mark.parametrize("winner", [0, 1])
def test_the_first_related_run_to_make_progress_closes_the_other(ledger, winner):
    runs = [_claim(ledger), _claim(ledger, store="/s/b.db", reason="again")]

    ledger.record(runs[winner], el.COMMIT_STARTED)

    assert ledger.state(ledger.run(runs[winner])) == "interrupted"
    assert ledger.state(ledger.run(runs[1 - winner])) == "superseded"


def test_progress_made_before_a_claim_does_not_close_the_new_run(ledger):
    first = _claim(ledger)
    ledger.record(first, el.COMMIT_STARTED)
    second = _claim(ledger, store="/s/b.db", reason="again")

    assert ledger.state(ledger.run(second)) == "interrupted"


def test_a_reported_run_is_never_closed(ledger):
    first = _claim(ledger)
    ledger.record(first, el.REPORTED, {"report_hash": "r"})
    second = _claim(ledger, store="/s/b.db", reason="again")
    ledger.record(second, el.COMMIT_STARTED)

    assert ledger.state(ledger.run(first)) == "reported"


def test_resume_continues_only_its_own_saved_scores(ledger):
    run_id = _claim(ledger)
    assert _resume(ledger, None).run_id == run_id  # a crash before the store existed

    ledger.record(run_id, el.COMMIT_STARTED)
    assert _resume(ledger, run_id).run_id == run_id  # a crash around the first commit
    _refused("evaluation_store_lost", lambda: _resume(ledger, None))

    ledger.record(run_id, el.CONDITION_COMMITTED, {"condition": "clean"})
    _refused("evaluation_store_lost", lambda: _resume(ledger, run_id, conditions=0))
    _refused("evaluation_run_not_found", lambda: _resume(ledger, "gone", conditions=1))


def test_only_one_process_holds_the_ledger(ledger):
    _refused("evaluation_running", lambda: el.open_ledger(create=True))


def test_a_report_needs_the_ledger_that_scored():
    assert el.open_ledger(create=False) is None


@pytest.mark.parametrize("damage", ["empty", "text", "other_version"])
def test_a_damaged_ledger_is_refused_and_left_as_it_is(damage, evaluation_ledger_dir: Path):
    evaluation_ledger_dir.mkdir()
    path = evaluation_ledger_dir / "evaluation_ledger.db"
    if damage == "other_version":
        with sqlite3.connect(path) as conn:
            conn.execute("PRAGMA user_version = 99")
    else:
        path.write_bytes(b"" if damage == "empty" else b"not a database at all" * 100)
    before = path.read_bytes()

    _refused("ledger_unreadable", lambda: el.open_ledger(create=True))

    assert path.read_bytes() == before


def test_the_ledger_is_outside_the_artifacts_folder(monkeypatch, tmp_path: Path):
    monkeypatch.delenv(el.LEDGER_DIR_ENV)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("VOICE_DETECTOR_ARTIFACTS_DIR", str(tmp_path / "artifacts"))

    assert el.ledger_dir() == tmp_path / "state" / "voice-detector"


def _report(ledger: el.Ledger, run_id: str, *, identity="id", out_dir="/r", state="FROZEN"):
    return el.check_report(
        ledger, store_run_id=run_id, freeze_identity=identity, predictions_hash="h",
        out_dir=out_dir, record_state=state,
    )


def test_another_freeze_record_neither_resumes_nor_reports_a_run(ledger):
    run_id = _claim(ledger)
    ledger.record(run_id, el.COMPLETED, {"predictions_hash": "h"})

    _refused("evaluation_run_mismatch", lambda: _resume(ledger, run_id, identity="other"))
    _refused("evaluation_run_mismatch", lambda: _report(ledger, run_id, identity="other"))


@pytest.mark.parametrize("event", [el.REPORT_STARTED, el.REPORTED])
def test_a_run_past_scoring_is_not_scored_again(ledger, event):
    run_id = _claim(ledger)
    ledger.record(run_id, event, {"out_dir": "/r", "report_hash": "r"})

    _refused("evaluation_already_run", lambda: _resume(ledger, run_id))


def test_a_started_report_closes_the_runs_claimed_before_it(ledger):
    first = _claim(ledger)
    ledger.record(first, el.COMPLETED, {"predictions_hash": "h"})
    second = _claim(ledger, store="/s/b.db", reason="again")

    ledger.record(first, el.REPORT_STARTED, {"out_dir": "/r"})

    _refused("evaluation_run_superseded", lambda: _resume(ledger, second))


def test_an_unfinished_run_is_not_reported(ledger):
    run_id = _claim(ledger)

    _refused("evaluation_run_incomplete", lambda: _report(ledger, run_id))


def test_report_refusals_name_the_folder_to_finish_in(ledger):
    run_id = _claim(ledger)
    ledger.record(run_id, el.COMPLETED, {"predictions_hash": "h"})
    ledger.record(run_id, el.REPORT_STARTED, {"out_dir": "/first"})
    with pytest.raises(el.LedgerError, match="--out-dir /first"):
        _report(ledger, run_id)

    ledger.record(run_id, el.REPORTED, {"out_dir": "/first", "report_hash": "r"})

    with pytest.raises(el.LedgerError, match="--out-dir /first"):
        _report(ledger, run_id, state="SCORED")
    with pytest.raises(el.LedgerError, match="REPORTED copy"):
        _report(ledger, run_id)


def test_an_older_interrupted_run_is_offered_with_its_store(ledger):
    _claim(ledger)
    second = _claim(ledger, store="/s/b.db", reason="again")
    ledger.record(second, el.WIRING_FAILED)

    with pytest.raises(el.LedgerError, match="--resume --store /s/a.db"):
        _new(ledger)


def test_a_new_ledger_is_written_only_by_a_claim(evaluation_ledger_dir: Path):
    path = evaluation_ledger_dir / "evaluation_ledger.db"
    with el.open_ledger(create=True) as opened:
        assert opened.runs() == []
        _refused("evaluation_run_not_found", lambda: _resume(opened, None))
        assert not path.exists()
        _claim(opened)
        assert path.exists()
    with el.open_ledger(create=False) as opened:
        assert len(opened.runs()) == 1


def test_a_relative_ledger_folder_is_refused(monkeypatch):
    monkeypatch.setenv(el.LEDGER_DIR_ENV, "ledger")

    _refused("ledger_dir_invalid", el.ledger_dir)


def test_processes_racing_for_a_first_run_claim_it_once(evaluation_ledger_dir: Path):
    script = """
import time
from voice_detector import eval_ledger as el
clips = frozenset({"a" * 64})
try:
    with el.open_ledger(create=True) as ledger:
        el.check_new_run(ledger, clips, freeze_identity="id", reason=None, store_exists=False)
        time.sleep(0.3)
        ledger.claim(clips, freeze_identity="id", manifest_hash="m", store_path="/s",
                     reason=None, git_commit="c")
    print("claimed")
except el.LedgerError as exc:
    print(exc.reason)
"""
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
    running = [
        subprocess.Popen([sys.executable, "-c", script], env=env, stdout=subprocess.PIPE, text=True)
        for _ in range(4)
    ]
    said = sorted(p.communicate(timeout=60)[0].strip() for p in running)

    assert said.count("claimed") == 1, said
    assert set(said) <= {"claimed", "evaluation_running", "evaluation_already_run"}, said
    with el.open_ledger(create=False) as opened:
        assert len(opened.runs()) == 1
