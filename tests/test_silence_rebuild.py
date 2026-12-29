"""probe-dev's store-backed report, rebuild and --check (#84). Synthetic, torch-free."""

from __future__ import annotations

import dataclasses
import hashlib
import json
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


@pytest.fixture
def broken_statistics(monkeypatch):
    """Statistics fail after scoring until the returned function is called."""

    def fail(*_args, **_kwargs):
        raise RuntimeError("statistics failed")

    monkeypatch.setattr(st, "own_threshold", fail)
    return monkeypatch.undo


def marker(pre: sp.Preflight) -> Path:
    return pre.out_dir / ss.UNFINISHED_NAME


# -- a failure after scoring loses nothing ----------------------------------------


def test_a_report_rebuilds_without_scoring_after_a_failure(tmp_path, broken_statistics):
    pre = prepared(tmp_path / "a")
    with pytest.raises(RuntimeError):
        score(pre)
    assert marker(pre).exists() and not pre.report_path.exists()
    broken_statistics()

    outcome = rebuild(pre)  # no reason: nothing is scored and no report is replaced

    report = report_of(pre)
    assert outcome["status"] == report["status"] == "complete"
    assert report["rerun_history"] == [] and report["report_history"] == []
    assert not marker(pre).exists()
    provenance = report["provenance"]
    assert (provenance["git_commit"], provenance["report_git_commit"]) == ("unknown", "c0ffee")
    clean = prepared(tmp_path / "b")
    score(clean)
    assert {k: report[k] for k in SAME} == {k: report_of(clean)[k] for k in SAME}


def test_a_scan_refusal_after_scoring_keeps_the_scores(tmp_path, monkeypatch):
    pre = prepared(tmp_path)
    monkeypatch.setattr(sp, "ROOM_TONE_NOTE", "from LA_0079")
    error = refused("private_content_in_report", score, pre)
    assert "--stage report" in error.details["scores_saved"]
    assert not pre.report_path.exists() and marker(pre).exists()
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
    assert [e["reason"] for e in report_of(pre)["report_history"]] == ["new column", "again"]


def test_a_newer_unfinished_run_rebuilds_over_the_older_report(tmp_path, monkeypatch):
    pre = prepared(tmp_path)
    score(pre)
    older = report_of(pre)["provenance"]["run_id"]
    pre.rerun_history = sp.rerun_history(pre.out_dir, pre.report_path, "second run")

    def fail(*_args, **_kwargs):
        raise RuntimeError("statistics failed")

    monkeypatch.setattr(st, "own_threshold", fail)
    with pytest.raises(RuntimeError):
        score(pre)
    monkeypatch.undo()

    rebuild(pre)  # the older report is already in the newer run's history
    report = report_of(pre)
    assert report["provenance"]["run_id"] != older
    assert [e["reason"] for e in report["rerun_history"]] == ["second run"]
    assert report["report_history"] == []


def test_another_runs_report_is_not_replaced_without_a_reason(tmp_path):
    first, second = prepared(tmp_path / "a"), prepared(tmp_path / "b")
    score(first)
    score(second)
    first.report_path.write_bytes(second.report_path.read_bytes())
    refused("report_exists", rebuild, first)
    assert report_of(first) == report_of(second)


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


def test_the_marker_of_another_run_is_kept(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    marker_file = out / ss.UNFINISHED_NAME
    marker_file.write_text(json.dumps({"rerun_history": [], "scores_sha256": "a" * 64}))
    sp.write_report({}, report_path=tmp_path / "r.json", out_dir=out, store_sha256="b" * 64)
    assert marker_file.exists()
    sp.write_report({}, report_path=tmp_path / "r.json", out_dir=out, store_sha256="a" * 64)
    assert not marker_file.exists()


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


def test_a_failure_after_scoring_says_the_scores_are_saved(tmp_path, broken_statistics):
    said: list[str] = []
    with pytest.raises(RuntimeError):
        score(prepared(tmp_path), progress=said.append)
    assert any("--stage report" in line for line in said)


# -- no scored run drops out of the history ----------------------------------------


def damage(pre: sp.Preflight) -> str:
    """Break the stored run.json; return the hash of the unchanged store.json."""

    run_file = pre.out_dir / ss.STORE_DIR_NAME / "run.json"
    run_file.write_text(run_file.read_text() + "\n")
    return hashlib.sha256((pre.out_dir / ss.STORE_META_NAME).read_bytes()).hexdigest()


def test_a_damaged_store_still_counts_beside_an_older_report(tmp_path):
    pre, other = prepared(tmp_path / "a"), prepared(tmp_path / "b")
    score(pre)
    score(other)
    pre.report_path.write_bytes(other.report_path.read_bytes())
    digest = damage(pre)

    history = sp.rerun_history(pre.out_dir, pre.report_path, "second")
    assert [e.get("previous_scores_sha256") for e in history] == [None, digest]


def test_a_damaged_store_with_its_own_report_is_listed_once(tmp_path):
    pre = prepared(tmp_path)
    score(pre)
    damage(pre)

    assert len(sp.rerun_history(pre.out_dir, pre.report_path, "second")) == 1


def test_a_run_recorded_by_its_store_hash_is_not_listed_again(tmp_path, monkeypatch):
    pre = prepared(tmp_path)
    score(pre)
    pre.rerun_history = again(pre, "second")

    def fail(*_args, **_kwargs):
        raise RuntimeError("statistics failed")

    monkeypatch.setattr(st, "own_threshold", fail)
    with pytest.raises(RuntimeError):
        score(pre)  # recorded by the next run through its marker: a hash, no ID
    monkeypatch.undo()
    pre.rerun_history = again(pre, "third")
    score(pre)
    second = next(
        folder
        for folder in pre.out_dir.glob("previous-*")
        if [e["reason"] for e in ss.read_run(folder)[0]["rerun_history"]] == ["second"]
    )
    rebuild(pre, "show the failed run", out_dir=second)

    assert [e["reason"] for e in again(pre, "fourth")] == ["second", "third", "fourth"]


def again(pre: sp.Preflight, reason: str) -> list[dict]:
    """The history a next scoring run would record."""

    return sp.rerun_history(pre.out_dir, pre.report_path, reason)


def run_id_of_store(pre: sp.Preflight) -> str:
    return ss.read_run(pre.out_dir)[0]["run_id"]


def two_runs(pre: sp.Preflight) -> tuple[str, str]:
    score(pre)
    first = run_id_of_store(pre)
    pre.rerun_history = again(pre, "second")
    score(pre)
    return first, run_id_of_store(pre)


def recorded(history: list[dict]) -> list[tuple[str, str]]:
    return [(entry["previous_run_id"], entry["reason"]) for entry in history]


def test_a_report_rebuilt_elsewhere_keeps_its_run_in_the_history(tmp_path, monkeypatch):
    pre = prepared(tmp_path)
    score(pre)
    first = run_id_of_store(pre)
    pre.rerun_history = again(pre, "second")

    def fail(*_args, **_kwargs):
        raise RuntimeError("statistics failed")

    monkeypatch.setattr(st, "own_threshold", fail)
    with pytest.raises(RuntimeError):
        score(pre)
    monkeypatch.undo()
    second = run_id_of_store(pre)
    rebuild(pre, report=tmp_path / "elsewhere.json")  # removes the marker

    assert recorded(again(pre, "third")) == [(first, "second"), (second, "third")]


def test_an_older_store_rebuilt_over_the_report_keeps_the_newer_run(tmp_path):
    pre = prepared(tmp_path)
    first, second = two_runs(pre)
    (aside,) = pre.out_dir.glob("previous-*")
    rebuild(pre, "show the first run", out_dir=aside)

    assert recorded(again(pre, "third")) == [(first, "second"), (second, "third")]


def test_a_deleted_report_keeps_the_whole_trail(tmp_path):
    pre = prepared(tmp_path)
    first, second = two_runs(pre)
    pre.report_path.unlink()

    assert recorded(again(pre, "third")) == [(first, "second"), (second, "third")]


def test_the_usual_history_names_the_report_it_supersedes(tmp_path):
    pre = prepared(tmp_path)
    score(pre)
    digest = hashlib.sha256(pre.report_path.read_bytes()).hexdigest()
    assert again(pre, "second") == [
        {
            "previous_run_id": run_id_of_store(pre),
            "previous_report_sha256": digest,
            "reason": "second",
        }
    ]


def test_a_report_of_a_later_run_elsewhere_is_chained_once(tmp_path):
    pre = prepared(tmp_path)
    score(pre)
    first = run_id_of_store(pre)
    other = prepared(tmp_path / "other")
    other.report_path = pre.report_path
    other.rerun_history = sp.rerun_history(other.out_dir, pre.report_path, "other folder")
    score(other)
    second = run_id_of_store(other)

    assert recorded(again(pre, "third")) == [(first, "other folder"), (second, "third")]


def test_a_report_of_an_unrelated_run_is_recorded_beside_the_stored_one(tmp_path):
    pre, other = prepared(tmp_path / "a"), prepared(tmp_path / "b")
    score(pre)
    score(other)
    pre.report_path.write_bytes(other.report_path.read_bytes())

    assert recorded(again(pre, "third")) == [
        (run_id_of_store(other), "third"),
        (run_id_of_store(pre), "third"),
    ]


def test_the_scoring_host_is_refused_wherever_the_report_is_built(tmp_path):
    out = tmp_path / "out"
    refused(
        "private_content_in_report",
        sp.write_report,
        {"note": "scored on gpu-box-7"},
        report_path=tmp_path / "report.json",
        out_dir=out,
        hostname="gpu-box-7.local",
    )
    assert socket.gethostname() and not (tmp_path / "report.json").exists()


def test_a_scorer_that_cannot_load_leaves_no_run_behind(tmp_path):
    pre = prepared(tmp_path)
    score(pre)
    before = sorted(p.relative_to(pre.out_dir) for p in pre.out_dir.rglob("*"))

    def cannot_load(_bundle):
        raise OSError("bad weights")

    with pytest.raises(OSError, match="bad weights"):
        score(pre, load_scorer=cannot_load)
    assert not marker(pre).exists()
    assert sorted(p.relative_to(pre.out_dir) for p in pre.out_dir.rglob("*")) == before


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
