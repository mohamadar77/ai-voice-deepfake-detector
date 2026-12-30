"""The commands against repeats, crashes and reset records (#163, #172)."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

import pytest
import yaml
from test_eval_cli import artifacts_root, clean_code  # noqa: F401 - fixtures
from test_eval_score_wiring import _at_call, _Scorer, run  # noqa: F401 - fixture

from voice_detector import eval_ledger, eval_report, eval_scoring, evaluation
from voice_detector import manifest as mm
from voice_detector.cli import main
from voice_detector.eval_ledger import ledger_dir, open_ledger
from voice_detector.evaluation import freeze_identity_hash, load_freeze_record
from voice_detector.manifest import read_manifest_sqlite

_REASON = ("--second-run-reason", "a planned second look")


def _boot(run) -> tuple[str, ...]:  # noqa: F811
    return ("--dev-store", str(run.tmp / "dev.db"), "--bootstrap")


def _scored(run) -> str:  # noqa: F811
    """Score both partitions; returns the frozen record's text."""

    frozen = run.record.read_text()
    assert run.score("development")[0] == 0
    assert run.score("evaluation")[0] == 0
    return frozen


def _another(run, name: str, *extra: str):  # noqa: F811
    return run.score("evaluation", "--store", str(run.tmp / name), *extra)


def evaluation_ledger_path() -> Path:
    return ledger_dir() / "evaluation_ledger.db"


class _Crash(BaseException):
    pass


def _crash() -> None:
    raise _Crash


def test_a_second_store_needs_a_reason(run):  # noqa: F811
    _scored(run)

    assert _another(run, "b.db")[1]["reason"] == "evaluation_already_run"
    assert not (run.tmp / "b.db").exists()
    code, out, _ = _another(run, "b.db", *_REASON)
    assert code == 0
    assert len(out["evaluation_run"]["earlier"]) == 1


def test_the_first_run_cannot_be_chosen_after_a_second_has_scores(run):  # noqa: F811
    _scored(run)
    assert _another(run, "b.db", *_REASON)[0] == 0

    assert run.report("eval.db", *_boot(run))[1]["reason"] == "evaluation_run_superseded"
    code, out = run.report("b.db", *_boot(run))
    assert (code, out["state"]) == (0, "REPORTED")
    report = json.loads(Path(out["output"]).read_text())
    named = report["provenance"]["evaluation_run"]
    assert named["run"]["reason"] == _REASON[1]
    assert [other["state"] for other in named["other_runs"]] == ["superseded"]


def test_a_second_run_without_scores_leaves_the_first_reportable(run, monkeypatch):  # noqa: F811
    _scored(run)
    monkeypatch.setattr(_Scorer, "on_score", _at_call(1, _crash))
    with pytest.raises(_Crash):
        _another(run, "b.db", *_REASON)

    assert run.report("eval.db", *_boot(run))[1]["state"] == "REPORTED"


@pytest.mark.parametrize("after_store", [False, True], ids=["before the store", "after it"])
def test_a_second_run_cut_off_around_a_commit_closes_the_first(
    run, monkeypatch, after_store  # noqa: F811
):
    _scored(run)
    write = eval_scoring.write_predictions

    def cut_off(*args, **kwargs):
        if after_store:
            write(*args, **kwargs)
        raise _Crash

    monkeypatch.setattr(eval_scoring, "write_predictions", cut_off)
    with pytest.raises(_Crash):
        _another(run, "b.db", *_REASON)

    assert run.report("eval.db", *_boot(run))[1]["reason"] == "evaluation_run_superseded"


def test_a_record_ahead_of_the_ledger_is_refused(run):  # noqa: F811
    """A ledger restored from a copy taken before the report would allow a second one."""

    _scored(run)
    ledger_file = evaluation_ledger_path()
    copy = ledger_file.read_bytes()
    assert run.report("eval.db", *_boot(run))[1]["state"] == "REPORTED"
    ledger_file.write_bytes(copy)

    other = ("--out-dir", str(run.tmp / "report2"))
    assert run.report("eval.db", *_boot(run), *other)[1]["reason"] == "ledger_behind_record"


def test_a_reset_record_cannot_be_scored_or_reported_again(run):  # noqa: F811
    frozen = _scored(run)
    assert run.report("eval.db", *_boot(run))[1]["state"] == "REPORTED"
    run.record.write_text(frozen)  # what `git checkout` does

    assert _another(run, "b.db")[1]["reason"] == "evaluation_already_run"
    other = ("--out-dir", str(run.tmp / "report2"))
    code, out = run.report("eval.db", *_boot(run), *other)
    assert (code, out["reason"]) == (1, "evaluation_already_reported")
    assert not (run.tmp / "report2" / "evaluation_report.json").exists()


def test_an_interrupted_run_continues_only_into_its_store(run, monkeypatch):  # noqa: F811
    assert run.score("development")[0] == 0
    manifest_dir = Path(run.freeze[run.freeze.index("--manifest-dir") + 1])
    rows = read_manifest_sqlite(manifest_dir / "manifest.sqlite")[0]
    clips = sum(row["official_split"] == "evaluation" for row in rows)
    # Stop on the first clip of the second condition: the first is saved.
    monkeypatch.setattr(_Scorer, "on_score", _at_call(clips + 1, _crash))
    with pytest.raises(_Crash):
        run.score("evaluation")

    assert _another(run, "b.db")[1]["reason"] == "evaluation_run_interrupted"
    assert _another(run, "b.db", "--resume")[1]["reason"] == "evaluation_run_not_found"
    kept = (run.tmp / "eval.db").rename(run.tmp / "kept.db")
    assert run.score("evaluation", "--resume")[1]["reason"] == "evaluation_store_lost"
    kept.rename(run.tmp / "eval.db")
    assert run.score("evaluation", "--resume")[0] == 0


def test_a_report_cut_off_after_the_ledger_advances_the_record_only(run, monkeypatch):  # noqa: F811
    _scored(run)
    save = evaluation.save_freeze_record

    def crash_on_reported(record, path):
        if record.state == "REPORTED":
            raise _Crash
        return save(record, path)

    monkeypatch.setattr(evaluation, "save_freeze_record", crash_on_reported)
    with pytest.raises(_Crash):
        run.report("eval.db", *_boot(run))
    monkeypatch.setattr(evaluation, "save_freeze_record", save)
    written = (run.tmp / "report" / "evaluation_report.json").read_bytes()

    code, out = run.report("eval.db", *_boot(run))

    assert (code, out["state"]) == (0, "REPORTED")
    assert (run.tmp / "report" / "evaluation_report.json").read_bytes() == written


def test_a_report_cut_off_before_the_ledger_is_finished_in_its_folder(run, monkeypatch):  # noqa: F811
    frozen = _scored(run)
    write = eval_report.generate_report
    monkeypatch.setattr(eval_report, "generate_report", lambda *a, **k: _crash())
    with pytest.raises(_Crash):
        run.report("eval.db", *_boot(run))
    monkeypatch.setattr(eval_report, "generate_report", write)
    run.record.write_text(frozen)  # even after a reset

    other = ("--out-dir", str(run.tmp / "report2"))
    assert run.report("eval.db", *_boot(run), *other)[1]["reason"] == "report_started_elsewhere"
    code, out = run.report("eval.db", *_boot(run))
    assert (code, out["state"]) == (0, "REPORTED")


@pytest.mark.parametrize(
    "reason",
    ["", "  ", "rerun of LA_E_1000137", "rerun of DF_E_2000011", "see /home/me/notes.txt"],
)
def test_a_reason_that_cannot_be_published_is_refused(run, reason):  # noqa: F811
    out = run.score("evaluation", "--second-run-reason", reason)[1]

    assert out["reason"] == "second_run_reason_invalid"


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (lambda s: s.update(conditions=["clean", "nope"]), "robustness_spec_invalid"),
        (lambda s: s.update(conditions=["codec_opus_24k"]), "conditions_invalid"),
        (lambda s: s.update(conditions=["clean", "clean"]), "conditions_invalid"),
        (lambda s: s.update(conditions=None), "conditions_invalid"),
        (lambda s: s.pop("dev_parity"), "dev_parity_invalid"),
        (lambda s: s["dev_parity"].update(eer_abs_tolerance=None), "dev_parity_invalid"),
        (lambda s: s["dev_parity"].update(eer_abs_tolerance=float("nan")), "dev_parity_invalid"),
        (lambda s: s["dev_parity"].update(roc_auc_abs_tolerance=-1.0), "dev_parity_invalid"),
    ],
)
@pytest.mark.parametrize("dry_run", [(), ("--dry-run",)], ids=["freeze", "dry run"])
def test_freeze_refuses_settings_that_scoring_would(run, capsys, change, reason, dry_run):  # noqa: F811
    path = run.configs / "evaluation_protocol.yaml"
    spec = yaml.safe_load(path.read_text())
    change(spec)
    path.write_text(yaml.safe_dump(spec))
    args = list(run.freeze)
    args[args.index("--out") + 1] = str(run.tmp / "other.json")

    code = main([*args, *dry_run])

    out = json.loads(capsys.readouterr().out)
    assert (code, out["reason"]) == (1, reason), out
    assert not (run.tmp / "other.json").exists()


_PHASE_1_RECORD = Path("reports/evaluation_freeze_g2.json")
_PHASE_1_IDENTITY = "9f3ee9c2f1c185a5cbf2b62933ccacd57e48cb9c3b170e27ab476b6390ba5204"


_PHASE_1_SHA256 = "cfd1406ca977362207228aa2af8a494c45c0f3cbe1216ef9509aa3ea1d8cb4d2"
_PINS = ("analysis_fields_sha256", "preprocessing_fingerprint", "reservation_record_sha256")


def _files(run) -> dict[str, bytes]:  # noqa: F811
    paths = (run.tmp / "eval.db", run.tmp / "dev.db", run.record, evaluation_ledger_path())
    return {path.name: path.read_bytes() for path in paths}


def test_the_committed_phase_1_record_is_unchanged_and_takes_no_new_report(run):  # noqa: F811
    assert hashlib.sha256(_PHASE_1_RECORD.read_bytes()).hexdigest() == _PHASE_1_SHA256
    assert freeze_identity_hash(load_freeze_record(_PHASE_1_RECORD)) == _PHASE_1_IDENTITY
    _scored(run)
    run.record.write_bytes(_PHASE_1_RECORD.read_bytes())  # a copy, never the file itself
    before = _files(run)

    out = run.report("eval.db", *_boot(run))[1]

    assert out["reason"] == "record_predates_checks"
    assert _files(run) == before
    assert hashlib.sha256(_PHASE_1_RECORD.read_bytes()).hexdigest() == _PHASE_1_SHA256


@pytest.mark.parametrize("command", ["score", "report"])
def test_an_unpinned_record_changes_nothing(run, command):  # noqa: F811
    _scored(run)
    data = json.loads(run.record.read_text())
    run.record.write_text(json.dumps({k: v for k, v in data.items() if k not in _PINS}))
    before = _files(run)

    if command == "score":
        out = _another(run, "b.db", *_REASON)[1]
    else:
        out = run.report("eval.db", *_boot(run))[1]

    assert out["reason"] == "record_predates_checks"
    assert _files(run) == before
    assert not (run.tmp / "b.db").exists()


def _ledger_run(index: int = -1):
    with open_ledger(create=False) as ledger:
        found = ledger.runs()[index]
        return found, ledger.state(found)


def test_a_run_records_its_commit_and_each_condition(run):  # noqa: F811
    _scored(run)

    found, state = _ledger_run()

    assert state == "completed"
    assert found.git_commit == mm.code_state().commit
    assert [e.detail["condition"] for e in found.events if e.event == "condition_committed"] == [
        "clean", "codec_opus_24k",
    ]


def test_the_report_names_the_commit_that_scored(run):  # noqa: F811
    _scored(run)

    out = run.report("eval.db", *_boot(run))[1]

    named = json.loads(Path(out["output"]).read_text())["provenance"]["evaluation_run"]
    assert named["run"]["git_commit"] == mm.code_state().commit


def test_nothing_is_started_when_the_code_changed_before_a_commit(run, monkeypatch):  # noqa: F811
    assert run.score("development")[0] == 0
    state = [mm.code_state()]
    monkeypatch.setattr(mm, "code_state", lambda directory=None: state[0])

    def commit() -> None:
        state[0] = state[0]._replace(commit="d" * 40)

    monkeypatch.setattr(_Scorer, "on_score", _at_call(1, commit))

    assert run.score("evaluation")[1]["reason"] == "code_changed_during_run"
    found, _ = _ledger_run()
    assert not found.has("commit_started")


def _locked_out(seen: list[str]) -> None:
    try:
        with open_ledger(create=True):
            seen.append("open")
    except eval_ledger.LedgerError as exc:
        seen.append(exc.reason)


def test_the_ledger_stays_locked_while_scoring_and_reporting(run, monkeypatch):  # noqa: F811
    assert run.score("development")[0] == 0
    seen: list[str] = []
    monkeypatch.setattr(_Scorer, "on_score", _at_call(1, lambda: _locked_out(seen)))
    assert run.score("evaluation")[0] == 0
    write = eval_report.generate_report

    def while_reporting(*args, **kwargs):
        _locked_out(seen)
        return write(*args, **kwargs)

    monkeypatch.setattr(eval_report, "generate_report", while_reporting)
    assert run.report("eval.db", *_boot(run))[0] == 0

    assert seen == ["evaluation_running", "evaluation_running"]


def _cut_at(monkeypatch, name: str, event: str | None, after: bool):
    """Make the ledger method ``name`` stop the process around ``event``."""

    original = getattr(eval_ledger.Ledger, name)

    def cut(self, *args, **kwargs):
        if event is not None and args[1] != event:
            return original(self, *args, **kwargs)
        if after:
            original(self, *args, **kwargs)
        raise _Crash

    monkeypatch.setattr(eval_ledger.Ledger, name, cut)
    return lambda: monkeypatch.setattr(eval_ledger.Ledger, name, original)


@pytest.mark.parametrize("after", [False, True], ids=["before", "after"])
@pytest.mark.parametrize(
    ("name", "event"),
    [
        ("claim", None),
        ("record", "commit_started"),
        ("record", "condition_committed"),
        ("record", "completed"),
    ],
)
def test_scoring_recovers_from_a_cut_at_any_ledger_write(
    run, monkeypatch, name, event, after  # noqa: F811
):
    assert run.score("development")[0] == 0
    restore = _cut_at(monkeypatch, name, event, after)
    with pytest.raises(_Crash):
        run.score("evaluation")
    restore()
    claimed = (name, after) != ("claim", False)

    code = run.score("evaluation", *(("--resume",) if claimed else ()))[0]

    assert code == 0
    assert _ledger_run()[1] == "completed"
    assert run.report("eval.db", *_boot(run))[1]["state"] == "REPORTED"


@pytest.mark.parametrize("after", [False, True], ids=["before", "after"])
@pytest.mark.parametrize("event", ["report_started", "reported"])
def test_reporting_recovers_from_a_cut_at_any_ledger_write(
    run, monkeypatch, event, after  # noqa: F811
):
    _scored(run)
    restore = _cut_at(monkeypatch, "record", event, after)
    with pytest.raises(_Crash):
        run.report("eval.db", *_boot(run))
    restore()

    assert run.report("eval.db", *_boot(run))[1]["state"] == "REPORTED"


def test_the_ledger_starts_a_report_before_the_record_is_scored(run, monkeypatch):  # noqa: F811
    _scored(run)
    monkeypatch.setattr(evaluation, "save_freeze_record", lambda *a: _crash())

    with pytest.raises(_Crash):
        run.report("eval.db", *_boot(run))

    assert _ledger_run()[1] == "reporting"


def test_a_written_report_is_finished_after_the_record_was_reset(run, monkeypatch):  # noqa: F811
    frozen = _scored(run)
    hash_report = eval_report.compute_report_hash
    monkeypatch.setattr(eval_report, "compute_report_hash", lambda path: _crash())
    with pytest.raises(_Crash):
        run.report("eval.db", *_boot(run))
    monkeypatch.setattr(eval_report, "compute_report_hash", hash_report)
    run.record.write_text(frozen)

    assert run.report("eval.db", *_boot(run))[1]["state"] == "REPORTED"


def test_a_changed_report_does_not_advance_the_record(run, monkeypatch):  # noqa: F811
    _scored(run)
    save = evaluation.save_freeze_record

    def crash_on_reported(record, path):
        if record.state == "REPORTED":
            raise _Crash
        return save(record, path)

    monkeypatch.setattr(evaluation, "save_freeze_record", crash_on_reported)
    with pytest.raises(_Crash):
        run.report("eval.db", *_boot(run))
    monkeypatch.setattr(evaluation, "save_freeze_record", save)
    report = run.tmp / "report" / "evaluation_report.json"
    changed = json.loads(report.read_text())
    changed["results"] = []
    report.write_text(json.dumps(changed))

    out = run.report("eval.db", *_boot(run))[1]

    assert out["reason"] == "report_hash_mismatch"
    assert load_freeze_record(run.record).state == "SCORED"


@pytest.mark.parametrize("name", ["b.db", "elsewhere/b.db"])
def test_a_run_without_scores_resumes_into_another_store(run, monkeypatch, name):  # noqa: F811
    assert run.score("development")[0] == 0
    monkeypatch.setattr(_Scorer, "on_score", _at_call(1, _crash))
    with pytest.raises(_Crash):
        run.score("evaluation")

    assert _another(run, name, "--resume")[0] == 0

    with open_ledger(create=False) as ledger:
        (only,) = ledger.runs()
    assert only.store == str((run.tmp / name).resolve())


def test_a_store_that_cannot_be_written_claims_nothing(run):  # noqa: F811
    assert run.score("development")[0] == 0
    (run.tmp / "a_file").write_text("")

    out = _another(run, "a_file/x.db")[1]

    assert out["reason"] == "store_unwritable"
    assert not evaluation_ledger_path().exists()
    assert run.score("evaluation")[0] == 0


def test_a_store_without_tables_is_refused_and_can_be_moved_aside(run, monkeypatch):  # noqa: F811
    assert run.score("development")[0] == 0
    restore = _cut_at(monkeypatch, "claim", None, True)
    with pytest.raises(_Crash):
        run.score("evaluation")
    restore()
    with sqlite3.connect(run.tmp / "eval.db") as conn:
        conn.execute("CREATE TABLE half (x)")

    assert run.score("evaluation", "--resume")[1]["reason"] == "store_unreadable"
    (run.tmp / "eval.db").rename(run.tmp / "half.db")
    assert run.score("evaluation", "--resume")[0] == 0


@pytest.mark.parametrize("extra", [("--resume",), ()], ids=["resume", "not allowed"])
def test_a_refused_first_command_leaves_no_ledger(run, extra):  # noqa: F811
    assert run.score("development")[0] == 0
    if not extra:
        (run.tmp / "eval.db").write_bytes(b"")

    code, _, err = run.score("evaluation", *extra)

    assert code == 1
    assert "no evaluation ledger yet" in err
    assert not evaluation_ledger_path().exists()


def test_a_ledger_that_fails_on_the_way_out_keeps_the_first_error(run, monkeypatch):  # noqa: F811
    assert run.score("development")[0] == 0
    record = eval_ledger.Ledger.record

    def no_note(self, run_id, event, detail=None):
        if event == "attempt_ended":
            raise sqlite3.OperationalError("disk is full")
        return record(self, run_id, event, detail)

    monkeypatch.setattr(eval_ledger.Ledger, "record", no_note)

    def fail() -> None:
        raise RuntimeError("the scorer failed")

    monkeypatch.setattr(_Scorer, "on_score", _at_call(1, fail))

    with pytest.raises(RuntimeError, match="the scorer failed"):
        run.score("evaluation")


@pytest.mark.parametrize(
    "body",
    [b"\xff\xfe\x00bad", b"", b"- a\n", b"a: \x01\n"],
    ids=["not UTF-8", "empty", "a list", "control character"],
)
def test_freeze_refuses_a_settings_file_it_cannot_read(run, capsys, body):  # noqa: F811
    (run.configs / "evaluation_protocol.yaml").write_bytes(body)
    args = list(run.freeze)
    args[args.index("--out") + 1] = str(run.tmp / "other.json")

    code = main(args)

    out = json.loads(capsys.readouterr().out)
    assert (code, out["reason"]) == (1, "settings_invalid"), out


def _edit_store(path: Path) -> None:
    with sqlite3.connect(path) as conn:
        conn.execute("UPDATE predictions SET clip_score = clip_score + 0.001")


@pytest.mark.parametrize("command", ["resume", "report"])
def test_a_store_changed_after_the_run_completed_is_refused(run, command):  # noqa: F811
    _scored(run)
    _edit_store(run.tmp / "eval.db")

    if command == "resume":
        out = run.score("evaluation", "--resume")[1]
    else:
        out = run.report("eval.db", *_boot(run))[1]

    assert out["reason"] == "store_hash_mismatch"
    assert load_freeze_record(run.record).state == "FROZEN"


def test_a_stopped_attempt_is_noted_by_its_error_type(run, monkeypatch):  # noqa: F811
    assert run.score("development")[0] == 0

    def fail() -> None:
        raise RuntimeError("not to be stored")

    monkeypatch.setattr(_Scorer, "on_score", _at_call(1, fail))
    with pytest.raises(RuntimeError):
        run.score("evaluation")

    found, _ = _ledger_run()
    assert found.last("attempt_ended").detail == {"error": "RuntimeError"}


def test_a_run_refused_for_its_input_is_never_claimed(run):  # noqa: F811
    assert run.score("development")[0] == 0
    (run.tmp / "audio" / "LA_E_2").unlink()

    assert run.score("evaluation")[0] == 1

    assert not evaluation_ledger_path().exists()
