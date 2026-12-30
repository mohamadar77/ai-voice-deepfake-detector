"""probe-dev's store-backed report, rebuild and --check (#84). Synthetic, torch-free."""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import json
import re
import shutil
import socket
import types
from pathlib import Path

import pytest
from test_silence_run import (
    PER_GROUP,
    PROBES,
    SCALES,
    SR,
    Decodes,
    FakeScorer,
    make_preflight,
    select_rows,
)
from test_silence_stats import cli_args, gated_preflight, run_cli

from voice_detector import silence_probes as sp
from voice_detector import silence_stats as st
from voice_detector import silence_store as ss
from voice_detector.exploration import find_private_content

CLEAN = types.SimpleNamespace(commit="c0ffee", changed=(), root=None)
SAME = ("models", "subset", "edits", "gate", "room_tone", "rerun_history", "notes")


def settings_file(folder: Path) -> Path:
    """The committed probes.yaml, small enough for a test run."""

    text = PROBES.read_text(encoding="utf-8")
    for old, new in (
        ("n_resamples: 10000", "n_resamples: 60"),
        ("spoof_per_attack: 500", f"spoof_per_attack: {PER_GROUP - 1}"),
    ):
        assert text.count(old) == 1
        text = text.replace(old, new)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "probes.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def prepared(tmp_path: Path, **inputs) -> sp.Preflight:
    pre = gated_preflight(tmp_path)
    probes = settings_file(tmp_path)
    pre.settings = sp.load_probe_settings(probes, sample_rate_hz=SR)
    pre.inputs = dataclasses.replace(pre.inputs, probes_path=probes, **inputs)
    return pre


def next_run(pre: sp.Preflight, reason: str) -> None:
    """What preflight establishes for another run on the same paths."""

    pre.inputs = dataclasses.replace(pre.inputs, rerun_reason=reason)
    pre.rerun_history = sp.rerun_history(pre.out_dir, pre.report_path, reason)


def smoke_prepared(tmp_path: Path) -> sp.Preflight:
    """A smoke run, whose gate and reading entries differ from a full run's."""

    return prepared(tmp_path, max_clips=PER_GROUP)


def score(pre: sp.Preflight, **kwargs) -> dict:
    return sp.run_probe_dev(
        pre.inputs,
        preflight_fn=lambda _inputs: pre,
        load_scorer=kwargs.pop("load_scorer", lambda b: FakeScorer(SCALES[b.pin.name])),
        decode=kwargs.pop("decode", None) or Decodes(),
        **kwargs,
    )


def rebuild(pre: sp.Preflight, reason: str | None = None, **kwargs) -> dict:
    return sp.rebuild_report(
        sp.ReportInputs(
            probes_path=kwargs.pop("probes", pre.inputs.probes_path),
            out_dir=kwargs.pop("out_dir", pre.out_dir),
            report_path=kwargs.pop("report", pre.report_path),
            rerun_reason=reason,
        ),
        code_state=lambda: kwargs.pop("state", CLEAN),
        is_tracked=lambda *_: kwargs.pop("tracked", True),
    )


def report_of(pre: sp.Preflight) -> dict:
    return json.loads(pre.report_path.read_text())


def refused(reason: str, call, *args, **kwargs) -> sp.ProbeRefused:
    with pytest.raises(sp.ProbeRefused) as caught:
        call(*args, **kwargs)
    assert caught.value.reason == reason, caught.value
    return caught.value


def statistics_fail() -> pytest.MonkeyPatch:
    """Make the statistics fail after scoring, until ``undo`` is called."""

    def fail(*_args, **_kwargs):
        raise RuntimeError("statistics failed")

    patch = pytest.MonkeyPatch()
    patch.setattr(st, "own_threshold", fail)
    return patch


def score_without_report(pre: sp.Preflight) -> None:
    patch = statistics_fail()
    try:
        with pytest.raises(RuntimeError):
            score(pre)
    finally:
        patch.undo()


def stored(pre: sp.Preflight) -> str:
    return ss.read_run(pre.out_dir)[0]["run_id"]


def attempts(pre: sp.Preflight) -> list[dict]:
    return sorted(ss.read_attempts(pre.out_dir), key=lambda r: r["started_at"])


def reasons(history: list[dict]) -> list[str | None]:
    return [entry.get("reason") for entry in history]


# -- a failure after scoring loses nothing ----------------------------------------


def test_a_report_rebuilds_without_scoring_after_a_failure(tmp_path):
    pre = prepared(tmp_path / "a")
    score_without_report(pre)
    assert not pre.report_path.exists()

    outcome = rebuild(pre)  # no reason: nothing is scored and no report is replaced

    report = report_of(pre)
    assert outcome["status"] == report["status"] == "complete"
    assert report["rerun_history"] == [] and report["report_history"] == []
    provenance = report["provenance"]
    assert (provenance["git_commit"], provenance["report_git_commit"]) == ("unknown", "c0ffee")
    assert provenance["attempt_records_found"] is True
    assert [a["outcome"] for a in attempts(pre)] == ["scored"]
    clean = prepared(tmp_path / "b")
    score(clean)
    assert {k: report[k] for k in SAME} == {k: report_of(clean)[k] for k in SAME}


def test_a_scan_refusal_after_scoring_keeps_the_scores(tmp_path, monkeypatch):
    pre = prepared(tmp_path)
    monkeypatch.setattr(sp, "ROOM_TONE_NOTE", "from LA_0079")
    error = refused("private_content_in_report", score, pre)
    assert "--stage report" in error.details["scores_saved"]
    assert not pre.report_path.exists()
    assert [a["outcome"] for a in attempts(pre)] == ["scored"]  # scoring did end
    monkeypatch.undo()
    assert rebuild(pre)["status"] == "complete"


def test_a_rebuild_over_its_own_report_needs_a_reason_and_is_not_a_rerun(tmp_path):
    pre = prepared(tmp_path)
    score(pre)
    first = report_of(pre)
    digest = hashlib.sha256(pre.report_path.read_bytes()).hexdigest()
    refused("report_exists", rebuild, pre)

    rebuild(pre, "new column")
    second = report_of(pre)
    assert second["rerun_history"] == first["rerun_history"] == []
    assert second["provenance"]["run_id"] == first["provenance"]["run_id"]
    assert second["report_history"] == [
        {
            "reason": "new column",
            "previous_run_id": first["provenance"]["run_id"],
            "previous_report_sha256": digest,
            "previous_report_commit": "unknown",
        }
    ]
    rebuild(pre, "again")
    assert reasons(report_of(pre)["report_history"]) == ["new column", "again"]


def test_a_reason_is_recorded_when_nothing_is_replaced(tmp_path):
    pre = prepared(tmp_path)
    score_without_report(pre)
    rebuild(pre, "statistics had failed")
    assert report_of(pre)["report_history"] == [
        {
            "reason": "statistics had failed",
            "previous_run_id": None,
            "previous_report_sha256": None,
            "previous_report_commit": None,
        }
    ]


def test_a_newer_unfinished_run_rebuilds_over_the_older_report(tmp_path):
    pre = prepared(tmp_path)
    score(pre)
    older = report_of(pre)["provenance"]["run_id"]
    next_run(pre, "second run")
    score_without_report(pre)

    rebuild(pre)  # the report there is the one this run found when it started
    report = report_of(pre)
    assert report["provenance"]["run_id"] != older
    assert report["provenance"]["rerun_reason"] == "second run"
    assert [e["run_id"] for e in report["rerun_history"]] == [older]
    assert report["report_history"] == []


def test_a_report_rewritten_after_a_run_started_is_not_replaced_without_a_reason(tmp_path):
    pre = prepared(tmp_path)
    score(pre)
    first = stored(pre)
    next_run(pre, "second")
    score_without_report(pre)
    (aside,) = pre.out_dir.glob("previous-*")
    rebuild(pre, "show the first run", out_dir=aside)
    second = attempts(pre)[-1]["run_id"]
    shown = report_of(pre)
    assert [e["run_id"] for e in shown["rerun_history"]] == [second]

    refused("report_exists", rebuild, pre)
    digest = hashlib.sha256(pre.report_path.read_bytes()).hexdigest()
    rebuild(pre, "back to the second")
    report = report_of(pre)
    assert [e["run_id"] for e in report["rerun_history"]] == [first]
    assert reasons(report["report_history"]) == ["show the first run", "back to the second"]
    assert report["report_history"][-1]["previous_report_sha256"] == digest


def test_a_newer_report_is_never_replaced_silently(tmp_path):
    pre = prepared(tmp_path)
    score(pre)
    next_run(pre, "second")
    score(pre)
    second = stored(pre)
    (aside,) = pre.out_dir.glob("previous-*")

    refused("report_exists", rebuild, pre, out_dir=aside)
    rebuild(pre, "show the first", out_dir=aside)
    report = report_of(pre)
    assert [e["run_id"] for e in report["rerun_history"]] == [second]
    assert report["provenance"]["run_id"] not in [e["run_id"] for e in report["rerun_history"]]


def test_another_runs_report_is_not_replaced_without_a_reason(tmp_path):
    first, second = prepared(tmp_path / "a"), prepared(tmp_path / "b")
    score(first)
    score(second)
    first.report_path.write_bytes(second.report_path.read_bytes())
    refused("report_exists", rebuild, first)
    assert report_of(first) == report_of(second)
    rebuild(first, "mine")
    assert [e["run_id"] for e in report_of(first)["rerun_history"]] == [stored(second)]


def test_a_scoring_run_keeps_the_report_history_it_replaces(tmp_path):
    pre = prepared(tmp_path)
    score(pre)
    rebuild(pre, "rebuilt once")
    next_run(pre, "second")
    score(pre)
    assert reasons(report_of(pre)["report_history"]) == ["rebuilt once"]


def test_a_failed_gate_gives_no_report_from_the_store(tmp_path):
    pre = prepared(tmp_path)
    pre.bundles[0].descriptor.run_record["dev_select_metrics"]["eer"] += 0.5
    refused("parity_failed", score, pre)
    refused("store_incomplete", rebuild, pre)


def test_a_stored_gate_that_did_not_pass_gives_no_report(tmp_path, monkeypatch):
    pre = prepared(tmp_path)
    score(pre)
    pre.report_path.unlink()
    monkeypatch.setattr("voice_detector.eval_scoring.parity_passed", lambda _gate: False)
    refused("parity_failed", rebuild, pre)
    assert not pre.report_path.exists()


@pytest.mark.parametrize(
    "name", ["run.json", "column_means.csv", "natural_select.csv", "facts.csv", "add-1s.csv"]
)
def test_a_changed_store_file_gives_no_report(tmp_path, name):
    pre = prepared(tmp_path)
    score(pre)
    pre.report_path.unlink()
    path = pre.out_dir / ss.STORE_DIR_NAME / name
    path.write_text(path.read_text() + "\n")
    error = refused("store_mismatch", rebuild, pre)
    assert error.details["file"] == name and not pre.report_path.exists()


def test_a_rebuild_refuses_other_settings_and_a_dirty_tree(tmp_path):
    pre = prepared(tmp_path)
    score(pre)
    pre.report_path.unlink()
    other = settings_file(tmp_path / "other")
    other.write_text(other.read_text() + "# moved\n")
    refused("settings_changed", rebuild, pre, probes=other)
    refused("settings_not_tracked", rebuild, pre, tracked=False)
    dirty = types.SimpleNamespace(commit="c0ffee", changed=("x.py",), root=None)
    refused("tracked_files_changed", rebuild, pre, state=dirty)
    assert not pre.report_path.exists()


@pytest.mark.parametrize(
    "after",
    [
        types.SimpleNamespace(commit="c0ffee", changed=(), root=None),  # another commit
        types.SimpleNamespace(commit="unknown", changed=("x.py",), root=None),  # edited
        types.SimpleNamespace(commit="unknown", changed=None, root=None),  # git cannot say
    ],
)
def test_code_that_changes_during_a_run_is_refused_and_stays_on_record(tmp_path, after):
    pre = prepared(tmp_path)
    pre.code_state = lambda: after  # the run recorded commit "unknown"
    error = refused("code_changed_during_run", score, pre)
    assert error.details["now"] == after.commit and not pre.report_path.exists()
    assert [a["outcome"] for a in attempts(pre)] == ["scored"]
    rebuild(pre)
    report = report_of(pre)
    assert report["provenance"]["code_state_after_scoring"] == {
        "commit": after.commit,
        "clean": after.changed == (),
    }
    assert sp.CODE_CHANGED_NOTE in report["notes"]


def test_an_unchanged_tree_adds_no_note(tmp_path):
    pre = prepared(tmp_path)
    pre.code_state = lambda: types.SimpleNamespace(commit="unknown", changed=(), root=None)
    score(pre)
    report = report_of(pre)
    assert report["provenance"]["code_state_after_scoring"] == {"commit": "unknown", "clean": True}
    assert sp.CODE_CHANGED_NOTE not in report["notes"]


def test_a_failure_after_scoring_says_the_scores_are_saved(tmp_path):
    said: list[str] = []
    patch = statistics_fail()
    try:
        with pytest.raises(RuntimeError):
            score(prepared(tmp_path), progress=said.append)
    finally:
        patch.undo()
    assert any("--stage report" in line for line in said)


# -- no scoring attempt drops out of the history -----------------------------------


def again(pre: sp.Preflight, reason: str) -> list[dict]:
    """The history a next scoring run would record."""

    return sp.rerun_history(pre.out_dir, pre.report_path, reason)


def two_runs(pre: sp.Preflight) -> tuple[str, str]:
    score(pre)
    first = stored(pre)
    next_run(pre, "second")
    score(pre)
    return first, stored(pre)


def ids(history: list[dict]) -> list[str | None]:
    return [entry["run_id"] for entry in history]


def damage(path: Path) -> None:
    path.write_text(path.read_text()[:-20])


def fail_the_gate(pre: sp.Preflight, reason: str) -> str:
    next_run(pre, reason)
    recorded = pre.bundles[0].descriptor.run_record["dev_select_metrics"]
    recorded["eer"] += 0.5
    refused("parity_failed", score, pre)
    recorded["eer"] -= 0.5
    return attempts(pre)[-1]["run_id"]


def test_each_entry_holds_that_attempts_own_record(tmp_path):
    pre = prepared(tmp_path)
    first, second = two_runs(pre)
    history = again(pre, "third")
    assert ids(history) == [first, second] and reasons(history) == [None, "second"]
    assert [e["outcome"] for e in history] == ["scored", "scored"]
    assert history[1]["replaced_report"]["run_id"] == first
    assert "earlier" not in history[1]


def test_a_later_failed_gate_is_listed_when_an_older_run_is_rebuilt(tmp_path):
    pre = prepared(tmp_path)
    score(pre)
    failed = fail_the_gate(pre, "after a change")
    (aside,) = pre.out_dir.glob("previous-*")
    aside = aside.rename(pre.out_dir / "run1")  # the folder's name does not matter

    rebuild(pre, "show run 1", out_dir=aside)

    (entry,) = report_of(pre)["rerun_history"]
    assert (entry["run_id"], entry["outcome"]) == (failed, "parity_failed")


def test_a_store_copied_away_says_that_later_runs_may_be_missing(tmp_path):
    pre = prepared(tmp_path)
    score(pre)
    copy = tmp_path / "copy"
    shutil.copytree(pre.out_dir, copy, ignore=shutil.ignore_patterns(ss.ATTEMPTS_DIR_NAME))
    pre.report_path.unlink()

    rebuild(pre, out_dir=copy)

    report = report_of(pre)
    assert report["provenance"]["attempt_records_found"] is False
    assert sp.NO_RECORDS_NOTE in report["notes"]


def test_the_history_survives_without_the_attempt_folder(tmp_path):
    pre = prepared(tmp_path)
    first, second = two_runs(pre)
    shutil.rmtree(pre.out_dir / ss.ATTEMPTS_DIR_NAME)
    pre.report_path.unlink()
    assert sorted(ids(again(pre, "third"))) == sorted([first, second])


def test_a_damaged_record_is_still_listed_and_blocks_nothing(tmp_path):
    pre = prepared(tmp_path)
    first = fail_the_gate(pre, "first")  # no store or report names this attempt
    damage(pre.out_dir / ss.ATTEMPTS_DIR_NAME / f"{first}.json")
    (pre.out_dir / ss.ATTEMPTS_DIR_NAME / "notes.txt").write_text("not a record")

    (entry,) = again(pre, "second")

    assert entry["run_id"] == first and entry["unreadable"] is True and len(entry["sha256"]) == 64
    next_run(pre, "second")
    score(pre)
    assert [e["run_id"] for e in report_of(pre)["rerun_history"]] == [first]


def test_a_damaged_store_and_a_deleted_report_keep_the_older_runs(tmp_path):
    pre = prepared(tmp_path)
    first, second = two_runs(pre)
    damage(pre.out_dir / ss.STORE_DIR_NAME / "run.json")
    pre.report_path.unlink()
    assert sorted(ids(again(pre, "third"))) == sorted([first, second])


def test_files_that_name_no_attempt_still_ask_for_a_reason(tmp_path):
    pre = prepared(tmp_path)
    fail_the_gate(pre, "first")
    shutil.rmtree(pre.out_dir / ss.ATTEMPTS_DIR_NAME)
    assert sorted(p.name for p in pre.out_dir.iterdir()) == [ss.PARITY_NAME, ss.STORE_DIR_NAME]
    refused("already_scored", sp.rerun_history, pre.out_dir, pre.report_path, None)
    assert again(pre, "lost run") == [{"run_id": None, "untraced": True}]


def test_a_successful_run_from_another_folder_is_not_dropped(tmp_path):
    pre, other = prepared(tmp_path / "a"), prepared(tmp_path / "b")
    other.report_path = pre.report_path
    score_without_report(pre)
    score(other)
    history = again(pre, "third")
    assert sorted(ids(history)) == sorted([attempts(pre)[0]["run_id"], stored(other)])


def test_a_run_from_another_folder_survives_its_reports_deletion(tmp_path):
    a, b = prepared(tmp_path / "a"), prepared(tmp_path / "b")
    b.report_path = a.report_path
    score(a)
    next_run(b, "other folder")
    score_without_report(b)
    a.report_path.unlink()

    history = again(b, "third")

    assert sorted(ids(history)) == sorted([stored(a), attempts(b)[0]["run_id"]])


@pytest.mark.parametrize("stop", ["after the record", "before the outcome"])
def test_an_interrupted_attempt_is_still_listed(tmp_path, monkeypatch, stop):
    pre = prepared(tmp_path)

    def interrupt(*_args, **_kwargs):
        raise KeyboardInterrupt

    if stop == "after the record":
        monkeypatch.setattr(sp, "set_store_aside", interrupt)
    else:
        monkeypatch.setattr(sp, "write_facts", interrupt)
    with pytest.raises(KeyboardInterrupt):
        score(pre)
    monkeypatch.undo()

    refused("already_scored", sp.rerun_history, pre.out_dir, pre.report_path, None)
    (entry,) = again(pre, "resume")
    assert entry["run_id"] == attempts(pre)[0]["run_id"] and entry["outcome"] is None


def test_a_scorer_that_cannot_load_leaves_no_attempt_behind(tmp_path):
    pre = prepared(tmp_path)
    score(pre)
    before = sorted(p.relative_to(pre.out_dir) for p in pre.out_dir.rglob("*"))

    def cannot_load(_bundle):
        raise OSError("bad weights")

    error = refused("bundle_load_failed", score, pre, load_scorer=cannot_load)
    assert "bad weights" in error.details["detail"]
    assert sorted(p.relative_to(pre.out_dir) for p in pre.out_dir.rglob("*")) == before


def test_the_scoring_host_is_refused_wherever_the_report_is_built(tmp_path):
    refused(
        "private_content_in_report",
        sp.write_report,
        {"note": "scored on gpu-box-7"},
        report_path=tmp_path / "report.json",
        hostname="gpu-box-7.local",
    )
    assert socket.gethostname() and not (tmp_path / "report.json").exists()


# -- the report holds what design 5.1 lists ---------------------------------------


def test_the_report_gives_every_metric_and_interval_in_both_views(tmp_path):
    pre = prepared(tmp_path)
    score(pre)
    model = report_of(pre)["models"]["m_a"]
    assert model["family"] == "clean"
    without = model["without_silent_last_window"]
    for conditions, tone in (
        (model["conditions"], model["tone_fake_minus_tone_real"]),
        (without["conditions"], without["tone_fake_minus_tone_real"]),
    ):
        assert set(conditions) == set(sp.CONDITIONS)
        assert set(conditions["natural"]) == {"pooled", "bonafide", "A01", "A02"}
        for groups in conditions.values():
            for block in groups.values():
                assert {"eer", "eer_interval", "roc_auc", "median_score_shift_interval"} <= set(
                    block
                )
                assert block["n_speakers_bonafide"] <= block["n_speakers"]
                for point in ("at_own_5pct_point", "at_frozen_threshold"):
                    assert set(block[point]) == {
                        "confusion",
                        "false_alarm_rate",
                        "false_alarm_rate_interval",
                        "detection_rate",
                        "detection_rate_interval",
                        "balanced_accuracy",
                        "macro_f1",
                    }
                    assert set(block["minus_natural"][point]) == set(st.RATES)
        assert set(tone) == {"pooled", "A01", "A02"}
        assert set(tone["pooled"]) == {"eer", *st.RATES}


class LouderFakeTone(Decodes):
    """The spoof train clips are louder, so fake room tone differs from real."""

    def __call__(self, row):
        waveform = super().__call__(row)
        return waveform * 30 if str(row["clip_id"]).startswith("T_spoof") else waveform


def test_every_contrast_is_named_minuend_minus_subtrahend(tmp_path):
    pre = prepared(tmp_path)
    score(pre, decode=LouderFakeTone())
    model = report_of(pre)["models"]["m_a"]
    conditions, tone = model["conditions"], model["tone_fake_minus_tone_real"]
    differences = []
    for group, block in tone.items():
        fake, real = conditions["tone-fake"][group], conditions["tone-real"][group]
        natural = conditions["natural"][group]
        assert block["eer"]["difference"] == pytest.approx(fake["eer"] - real["eer"])
        for name in st.RATES:
            point = "at_own_5pct_point"
            expected = fake[point][name] - real[point][name]
            assert block[name]["difference"] == pytest.approx(expected)
            differences.append(expected)
        assert fake["minus_natural"]["eer"]["difference"] == pytest.approx(
            fake["eer"] - natural["eer"]
        )
    assert any(differences), "a zero contrast would not show its direction"


# -- --check ----------------------------------------------------------------------


def with_files(tmp_path: Path) -> tuple[sp.Preflight, list[Path]]:
    """A preflight whose rows name real files with their checksums."""

    audio = tmp_path / "audio"
    audio.mkdir(parents=True)
    pre = make_preflight(tmp_path)
    files = []
    for rows in (pre.select, *pre.pool_rows.values()):
        for row in rows:
            path = audio / f"{row['clip_id']}.flac"
            path.write_bytes(row["clip_id"].encode())
            row["local_path"] = str(path)
            row["checksum_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            files.append(path)
    return pre, files


def check(pre: sp.Preflight, loaded: list | None = None) -> dict:
    return sp.check_probe_dev(
        pre.inputs,
        preflight_fn=lambda _inputs: pre,
        load_scorer=lambda b: (loaded if loaded is not None else []).append(b.pin.name),
    )


def tree(folder: Path) -> dict[str, bytes | None]:
    return {
        str(p.relative_to(folder)): p.read_bytes() if p.is_file() else None
        for p in folder.rglob("*")
    }


def test_check_loads_the_scorers_reads_every_file_and_writes_nothing(tmp_path):
    pre, files = with_files(tmp_path)
    before = tree(tmp_path)
    loaded: list[str] = []
    outcome = check(pre, loaded)
    assert outcome["status"] == "check_ok" and loaded == ["m_a", "m_b"]
    assert outcome["n_files_verified"] == len(files)
    assert outcome["n_subset"] == PER_GROUP + 2 * 4
    assert outcome["subset_sha256"] == sp.subset_hash(sp.draw_subset(select_rows(), pre.settings))
    assert tree(tmp_path) == before


def test_check_refuses_one_changed_byte(tmp_path):
    pre, files = with_files(tmp_path)
    files[-1].write_bytes(files[-1].read_bytes() + b"!")  # the last train spoof file
    error = refused("audio_checksum_mismatch", check, pre)
    assert error.details["clip_id"] == files[-1].stem


# -- the command ------------------------------------------------------------------


@pytest.mark.parametrize(
    "extra, reason, field, value",
    [
        (["--stage", "report"], "arguments_not_used", "arguments", "--bundle"),
        (["--stage", "report", "--all-spoof"], "arguments_not_used", "arguments", "--all-spoof"),
    ],
)
def test_the_report_stage_takes_no_scoring_argument(tmp_path, extra, reason, field, value):
    done = run_cli("probe-dev", *cli_args(tmp_path), *extra)
    assert done.returncode == 1, done.stderr
    payload = json.loads(done.stdout)
    assert payload["reason"] == reason and value in payload[field]


def test_scoring_without_its_inputs_is_refused_as_json(tmp_path):
    done = run_cli(
        "probe-dev",
        "--probes",
        str(PROBES),
        "--out-dir",
        str(tmp_path / "store"),
        "--report",
        str(tmp_path / "report.json"),
    )
    assert done.returncode == 1, done.stderr
    payload = json.loads(done.stdout)
    assert payload["reason"] == "missing_arguments"
    assert payload["missing"] == ["--bundle", "--bundle-pins", "--manifest-dir", "--reservation"]


# -- a store whose files disagree is refused ---------------------------------------


def rewrite(pre: sp.Preflight, name: str, change) -> None:
    """Change one stored file and its hash, as a faulty writer would."""

    out = pre.out_dir
    meta = json.loads((out / ss.STORE_META_NAME).read_text())
    path = out / ss.STORE_DIR_NAME / f"{name}.{'json' if name == 'run' else 'csv'}"
    text = change(path.read_text())
    assert text != path.read_text(), "the change did nothing"
    path.write_text(text)
    meta["files_sha256"][name] = hashlib.sha256(text.encode()).hexdigest()
    (out / ss.STORE_META_NAME).write_text(sp.canonical_json(meta))


def cell(column: str, value: str, *, row: int = -1):
    """Set one cell of one data row."""

    def change(text: str) -> str:
        lines = text.splitlines()
        header = lines[0].split(",")
        row_index = row if row >= 0 else len(lines) - 1
        cells = lines[row_index].split(",")
        cells[header.index(column)] = value
        lines[row_index] = ",".join(cells)
        return "\n".join(lines) + "\n"

    return change


def drop_last(text: str) -> str:
    return "\n".join(text.splitlines()[:-1]) + "\n"


def repeat_last(text: str) -> str:
    return text + text.splitlines()[-1] + "\n"


def run_field(key: str, value):
    def change(text: str) -> str:
        run = json.loads(text)
        run[key] = value
        return sp.canonical_json(run)

    return change


@pytest.mark.parametrize(
    "name, change",
    [
        ("add-1s", drop_last),
        ("add-1s", repeat_last),
        ("add-1s", cell("condition", "trim-20")),
        ("add-1s", cell("group", "A02", row=1)),  # row 1 is an A01 clip
        ("add-1s", cell("speaker_id", "other")),
        ("add-1s", cell("score", "nan")),
        ("add-1s", cell("edit", "invented")),
        ("add-1s", cell("edit", "no_edges")),
        ("add-1s", cell("edges_left_out_score", "0.5")),
        ("natural", cell("edit", "edited")),
        ("natural", cell("score", "12.5")),
        ("natural_select", drop_last),
        ("column_means", drop_last),
        ("facts", repeat_last),
        ("run", run_field("subset_sha256", "0" * 64)),
        ("run", run_field("smoke", True)),
        ("run", run_field("models", ["m_a"])),
        ("run", run_field("room_tone", {})),
        ("run", run_field("all_spoof", True)),
    ],
)
def test_a_store_whose_files_disagree_gives_no_report(tmp_path, name, change):
    pre = prepared(tmp_path)
    score(pre)
    pre.report_path.unlink()
    rewrite(pre, name, change)
    refused("store_mismatch", rebuild, pre)
    assert not pre.report_path.exists()


def test_an_edit_label_that_every_model_agrees_on_must_be_a_known_one(tmp_path):
    pre = prepared(tmp_path)
    score(pre)
    pre.report_path.unlink()
    clip = ss.read_condition(pre.out_dir, "add-1s")[-1]["clip_id"]

    def invent(text: str) -> str:
        lines = [
            line.replace(",edited,", ",invented,") if f",{clip}," in line else line
            for line in text.splitlines()
        ]
        return "\n".join(lines) + "\n"

    rewrite(pre, "add-1s", invent)
    error = refused("store_mismatch", rebuild, pre)
    assert error.details["detail"] == "an unknown edit label"


def test_a_clip_removed_from_every_file_is_caught_by_the_subset_hash(tmp_path):
    pre = prepared(tmp_path)
    score(pre)
    pre.report_path.unlink()
    clip = ss.read_condition(pre.out_dir, "natural")[-1]["clip_id"]  # an A02 or bona fide clip

    def without(text: str) -> str:
        return "".join(
            line for line in text.splitlines(keepends=True) if clip not in line.split(",")[:2]
        )

    for name in (*sp.CONDITIONS, "column_means"):
        rewrite(pre, name, without)
    error = refused("store_mismatch", rebuild, pre)
    assert error.details["detail"] == "the rows do not hash to the recorded subset"


def test_a_skipped_clip_must_keep_its_natural_score(tmp_path):
    pre = prepared(tmp_path, all_spoof=True)  # draws the clip with the short core
    score(pre)
    pre.report_path.unlink()
    rows = ss.read_condition(pre.out_dir, "trim-30")
    index = next(i for i, row in enumerate(rows) if row["edit"] == "kept_original")
    rewrite(pre, "trim-30", cell("score", "7.0", row=index + 1))
    refused("store_mismatch", rebuild, pre)


# -- nothing that can be checked early is left for after the statistics -------------


def report_words(text: str) -> set[str]:
    """The words the private-content scan could match as a host name."""

    out = set()
    for word in re.findall(r"(?<![\w-])[\w-]+(?![\w-])", text.lower()):
        with contextlib.suppress(ValueError):
            float(word)
            continue
        if not re.fullmatch(r"[0-9a-f]{16,}", word) and not re.match(r"\d{4}-\d\d-\d\dt", word):
            out.add(word)
    return out


def test_every_word_of_a_report_is_scanned_before_scoring(tmp_path, monkeypatch):
    seen: list[str] = []
    real = find_private_content
    monkeypatch.setattr(
        "voice_detector.exploration.find_private_content",
        lambda text, **kwargs: seen.append(text) or real(text, **kwargs),
    )
    full = prepared(tmp_path / "full")
    full.hashes = {"probes": "0" * 64, "made_up_settings": "1" * 64}
    full.bundles[1].pin = dataclasses.replace(full.bundles[1].pin, family="augmented")
    score(full)
    next_run(full, "again")
    rebuild(full, "shown again")
    smoke = smoke_prepared(tmp_path / "smoke")
    score(smoke)
    words = report_words(full.report_path.read_text() + smoke.report_path.read_text())
    # A second scoring lists the first attempt, and replaces a report that appears meanwhile.
    next_run(full, "again")
    real_write_meta = sp.write_meta

    def write_meta(*args):
        full.report_path.write_bytes(smoke.report_path.read_bytes())
        return real_write_meta(*args)

    with monkeypatch.context() as patch:
        patch.setattr(sp, "write_meta", write_meta)
        score(full)
    words |= report_words(full.report_path.read_text())
    assert {"outcome", "max_clips", "written"} <= words
    # What a rebuild scans before its statistics: run.json without the host name.
    for pre in (full, smoke):
        run = {k: v for k, v in ss.read_run(pre.out_dir)[0].items() if k != "hostname"}
        words |= report_words(sp.canonical_json(run))

    seen.clear()
    sp.check_report_text(full.settings, full.bundles, full.select, full.hashes)
    (early,) = seen

    assert sorted(words - report_words(early) - {"shown", "again", "c0ffee"}) == []


@pytest.mark.parametrize("host", ["20", "84.local", "seed", "complete", "clean.example.org"])
def test_a_host_name_the_report_would_match_stops_preflight(tmp_path, monkeypatch, host):
    pre = prepared(tmp_path)
    monkeypatch.setattr(socket, "gethostname", lambda: host)
    refused("private_content_in_report", sp.check_report_text, pre.settings, [], pre.select, {})


@pytest.mark.parametrize("where", ["reason", "stored text"])
def test_a_rebuild_elsewhere_refuses_the_scoring_host_before_statistics(
    tmp_path, monkeypatch, where
):
    pre = prepared(tmp_path)
    with monkeypatch.context() as patch:
        patch.setattr(socket, "gethostname", lambda: "gpu-box-7")
        score(pre)
        if where == "stored text":
            pre.report_path.unlink()
            rewrite(pre, "run", run_field("package_version", "built on gpu-box-7"))
    ran: list[int] = []
    monkeypatch.setattr(st, "own_threshold", lambda *a, **k: ran.append(1))
    if where == "reason":
        refused("private_content_in_rerun_reason", rebuild, pre, "moved from gpu-box-7")
    else:
        refused("private_content_in_report", rebuild, pre)
    assert ran == []


# -- errors are refusals -----------------------------------------------------------


def test_a_store_without_its_fields_is_refused(tmp_path):
    pre = prepared(tmp_path)
    score(pre)
    pre.report_path.unlink()
    meta_path = pre.out_dir / ss.STORE_META_NAME
    meta = json.loads(meta_path.read_text())
    del meta["conditions"]
    meta_path.write_text(json.dumps(meta))
    refused("store_mismatch", rebuild, pre)


def test_audio_that_cannot_be_read_or_decoded_is_refused(tmp_path):
    missing = {"clip_id": "D_x", "local_path": str(tmp_path / "gone.flac")}
    missing["checksum_sha256"] = "0" * 64
    refused("audio_unreadable", sp.verify_checksum, missing)
    refused("audio_unreadable", sp.verified_decoder(SR), missing)
    path = tmp_path / "bad.flac"
    path.write_bytes(b"not audio")
    bad = {"clip_id": "D_y", "local_path": str(path)}
    bad["checksum_sha256"] = hashlib.sha256(b"not audio").hexdigest()
    refused("audio_unreadable", sp.verified_decoder(SR), bad)


def test_check_refuses_a_scorer_that_cannot_load(tmp_path):
    pre, _ = with_files(tmp_path)

    def cannot_load(_bundle):
        raise RuntimeError("bad weights")

    error = refused(
        "bundle_load_failed",
        sp.check_probe_dev,
        pre.inputs,
        preflight_fn=lambda _inputs: pre,
        load_scorer=cannot_load,
    )
    assert error.details["bundle"] == "m_a"


def test_the_command_refuses_a_malformed_report_as_json(tmp_path):
    report = tmp_path / "out" / "report.json"
    report.parent.mkdir()
    report.write_text("{")
    done = run_cli("probe-dev", *cli_args(tmp_path), "--rerun-reason", "x")
    assert done.returncode == 1, done.stderr
    assert json.loads(done.stdout)["reason"] == "unreadable_report"


def test_an_unreadable_report_does_not_ask_for_a_new_run(tmp_path):
    pre = prepared(tmp_path)
    score(pre)
    pre.report_path.write_text("{")
    error = refused("unreadable_report", rebuild, pre)
    assert "repeat the same command" in error.details["hint"]


def test_a_report_written_while_a_run_scores_is_recorded_as_replaced(tmp_path, monkeypatch):
    other = prepared(tmp_path / "other")
    score(other)
    pre = prepared(tmp_path / "a")
    real = sp.write_meta

    def write_meta(*args):
        pre.report_path.write_bytes(other.report_path.read_bytes())
        return real(*args)

    monkeypatch.setattr(sp, "write_meta", write_meta)
    score(pre)

    (entry,) = report_of(pre)["report_history"]
    assert entry["previous_run_id"] == stored(other)
    digest = hashlib.sha256(other.report_path.read_bytes()).hexdigest()
    assert entry["previous_report_sha256"] == digest


def test_a_refused_history_text_says_where_to_look(tmp_path, monkeypatch):
    pre = prepared(tmp_path)
    with monkeypatch.context() as patch:
        patch.setattr(socket, "gethostname", lambda: "gpu-box-7")
        score(pre)
    monkeypatch.setattr(socket, "gethostname", lambda: "box-b")
    next_run(pre, "moved from gpu-box-7")
    with monkeypatch.context() as patch:
        patch.setattr(socket, "gethostname", lambda: "box-b")
        score(pre)
    (aside,) = pre.out_dir.glob("previous-*")

    error = refused("private_content_in_report", rebuild, pre, "show the first", out_dir=aside)

    assert "record named by its run ID" in error.details["hint"]


@pytest.mark.parametrize("host", ["eer", "speakers"])
def test_a_rebuild_host_named_like_a_report_word_is_refused_before_statistics(
    tmp_path, monkeypatch, host
):
    pre = prepared(tmp_path)
    score(pre)
    pre.report_path.unlink()
    ran: list[int] = []
    monkeypatch.setattr(st, "own_threshold", lambda *a, **k: ran.append(1))
    monkeypatch.setattr(socket, "gethostname", lambda: host)
    refused("private_content_in_report", rebuild, pre)
    assert ran == []
