"""The rehearsal script of the DF transfer test (``scripts/df_rehearsal.py``).

Both rehearsal commands run end to end on synthetic data, with tiny bundles, the stages in
this process and stand-in memory figures.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import os
import re
import shlex
import shutil
import signal
import sys
import threading
import time
from pathlib import Path

import pytest
import test_df_protocol_settings as protocol
import test_eval_cli as helpers
import yaml
from conftest import full_manifest_rows, manifest_row
from test_eval_cli import artifacts_root, clean_code  # noqa: F401 - fixtures

from voice_detector import eval_scoring, preprocessing, reservation
from voice_detector import manifest as mm
from voice_detector.cli import main as cli_main
from voice_detector.evaluation import load_freeze_record
from voice_detector.runtime import scoring_library_versions
from voice_detector.tags import clip_tags_sha256, write_clip_tags

_spec = importlib.util.spec_from_file_location("df_rehearsal", Path("scripts/df_rehearsal.py"))
rehearsal = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = rehearsal  # dataclasses look their module up
_spec.loader.exec_module(rehearsal)

GIB = 2**30
CANDIDATES = list(protocol.REFERENCE_EER)


def _memory(**changes) -> dict:
    return {
        "samples": 3,
        "total_bytes": 32 * GIB,
        "min_available_bytes": 20 * GIB,
        "peak_pss_bytes": 6 * GIB,
        "peak_pss_before_last_condition_bytes": 5 * GIB,
        "peak_swap_pss_bytes": 0,
        "sum_high_water_bytes": 7 * GIB,
        **changes,
    }


def _meminfo(folder: Path, *, available_gib: int = 30) -> Path:
    folder.mkdir(exist_ok=True)
    (folder / "meminfo").write_text(
        f"MemTotal: {32 * GIB // 1024} kB\nMemAvailable: {available_gib * GIB // 1024} kB\n"
    )
    return folder


@pytest.fixture
def ledgers(tmp_path: Path, monkeypatch) -> dict[str, Path]:
    """A real and a default ledger folder with something in them."""

    monkeypatch.delenv(rehearsal.LEDGER_ENV, raising=False)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    folders = {"real": tmp_path / "real_ledger", "default": tmp_path / "state/voice-detector"}
    for name, folder in folders.items():
        folder.mkdir(parents=True)
        (folder / "evaluation_ledger.db").write_bytes(f"the {name} ledger".encode())
    return folders


class _Runner:
    """Runs each stage in this process, as the child would, and records it."""

    def __init__(self, monkeypatch, *, stand_in_models: bool = False) -> None:
        self.monkeypatch = monkeypatch
        self.stand_in_models = stand_in_models
        self.stages: list[tuple[str, list[str]]] = []
        self.environments: list[dict[str, str]] = []

    def __call__(self, name, args, env, log_dir):
        self.stages.append((name, list(args)))
        self.environments.append(dict(env))
        out = io.StringIO()
        with self.monkeypatch.context() as patch, contextlib.redirect_stdout(out):
            for key in (rehearsal.LEDGER_ENV, rehearsal.ARTIFACTS_ENV):
                patch.setenv(key, env[key])
            if name.startswith("score_"):
                patch.setattr(preprocessing, "load_waveform", protocol._load_waveform)
                if self.stand_in_models:
                    patch.setattr(eval_scoring, "load_scorers", _stand_in_scorers)
                    patch.setattr(eval_scoring, "dev_parity", _stand_in_parity)
            if name == "decode_check":
                patch.setattr(preprocessing, "load_waveform", protocol._load_waveform)
            code = cli_main(args[1:]) if args[0] == "cli" else rehearsal.main(args)
        (log_dir / f"{name}.out").write_text(out.getvalue())
        return rehearsal.StageResult(
            code, 0.0, _memory(), rehearsal._json_or_empty(out.getvalue())
        )


def _stand_in_scorers(record, *_args, **_kwargs):
    return {c.candidate_id: protocol._Scorer(c.threshold) for c in record.candidates}


def _stand_in_parity(*_args):
    return {name: {"within_tolerance": True} for name in CANDIDATES}


def _expected_record(tmp_path: Path, source: Path) -> Path:
    """Five tiny bundles in ``source`` and a freeze record that declares them."""

    bundles = [
        helpers._lr_bundle(source) if name == "lr_baseline" else helpers._cnn_bundle(source, name)
        for name in CANDIDATES
    ]
    out = tmp_path / "expected.json"
    assert cli_main(
        helpers._freeze_args(helpers._catalog(tmp_path), out, *bundles, dry_run=False)
    ) == 0
    return out


def _audio_files(rows: list[dict], folder: Path) -> list[dict]:
    """A file per row whose bytes are what the row's checksum is of."""

    folder.mkdir(exist_ok=True)
    written = []
    for row in rows:
        data = row["clip_id"].encode()
        if row["official_split"] == "evaluation" and row["label"] == "spoof":
            data += b"\xff" * 400
        path = folder / row["clip_id"]
        path.write_bytes(data)
        written.append(
            {**row, "local_path": str(path), "checksum_sha256": hashlib.sha256(data).hexdigest()}
        )
    return written


# ---------------------------------------------------------------------------
# Rehearsals 1 and 2
# ---------------------------------------------------------------------------


@pytest.fixture
def real(tmp_path: Path, artifacts_root: Path, monkeypatch, capsys):  # noqa: F811
    """A synthetic stand-in for the real DF manifest, and the command's arguments."""

    rows, tags = protocol._test_set()
    development = [r for r in helpers._reserved()[0] if r["official_split"] == "development"]
    expected = _expected_record(tmp_path, artifacts_root)
    catalog = tmp_path / "df_manifest" / "manifest.sqlite"
    mm.write_manifest_sqlite(
        _audio_files([*development, *rows], tmp_path / "audio"), catalog, meta={"built": "test"}
    )
    write_clip_tags(catalog, tags)

    committed = tmp_path / "phase2"  # the committed settings, for this test set's tags
    shutil.copytree(rehearsal.PHASE2, committed)
    spec = yaml.safe_load((committed / rehearsal.PROTOCOL_FILE).read_text())
    spec["clip_tags"]["sha256"] = clip_tags_sha256(tags)
    (committed / rehearsal.PROTOCOL_FILE).write_text(yaml.safe_dump(spec, sort_keys=False))
    monkeypatch.setattr(rehearsal, "PHASE2", committed)
    capsys.readouterr()

    def arguments(ledger: Path, root: str = "run") -> list[str]:
        return [
            "real-manifest", "--root", str(tmp_path / root), "--real-ledger", str(ledger),
            "--manifest-dir", str(catalog.parent), "--source-artifacts", str(artifacts_root),
            "--reservation", str(tmp_path / "dev_reservation_frozen.json"),
            "--expect-candidates", str(expected), "--report-workers", "1",
        ]

    return arguments


def _run_real(arguments, tmp_path: Path, runner, **kwargs) -> tuple[int, dict]:
    args = rehearsal.build_parser().parse_args(arguments)
    code = rehearsal.real_manifest(
        args, runner=runner, proc=_meminfo(tmp_path / "proc"), test_n_resamples=50, **kwargs
    )
    result = json.loads((args.root / rehearsal.RESULT_NAME).read_text())
    return code, result


def test_the_real_manifest_rehearsals_run_apart_from_the_real_run(
    tmp_path: Path, real, ledgers, monkeypatch, capsys
):
    before = {name: rehearsal.fingerprint(folder) for name, folder in ledgers.items()}
    runner = _Runner(monkeypatch)
    originals = (eval_scoring.load_scorers, eval_scoring.dev_parity, eval_scoring.decode_verified)

    code, result = _run_real(real(ledgers["real"]), tmp_path, runner)

    # The progress line that splits the memory trace is the one scoring prints.
    assert rehearsal._CONDITION_DONE.search(capsys.readouterr().err)
    assert (code, result["passed"], result["failure"]) == (0, True, None), result
    assert [name for name, _ in runner.stages] == [
        "decode_check", "freeze", "score_development", "score_evaluation", "label_report",
        "report",
    ]
    assert {name: rehearsal.fingerprint(f) for name, f in ledgers.items()} == before
    root = tmp_path / "run"
    assert all(
        env[rehearsal.LEDGER_ENV] == str(root.resolve() / "ledger") for env in runner.environments
    )
    assert (root / "ledger/evaluation_ledger.db").is_file()
    assert (root / rehearsal.MARKER_NAME).is_file()
    report = json.loads((root / "report_REHEARSAL/evaluation_report.json").read_text())
    run_reason = report["provenance"]["evaluation_run"]["run"]["reason"]
    assert run_reason.startswith("REHEARSAL")
    assert result["label_report"] == {"pairs": 10, "slices": 35, "one_class": []}
    assert result["decode_check"]["clips"] == len(protocol._test_set()[0])
    # The stand-ins do not outlive the stage.
    assert originals == (
        eval_scoring.load_scorers, eval_scoring.dev_parity, eval_scoring.decode_verified
    )


def test_the_rehearsal_record_is_not_the_committed_identity(
    tmp_path: Path, real, ledgers, monkeypatch
):
    code, _ = _run_real(real(ledgers["real"]), tmp_path, _Runner(monkeypatch))
    assert code == 0

    record = load_freeze_record(tmp_path / "run" / rehearsal.RECORD_NAME, allow_tag_slices=True)
    committed = yaml.safe_load((rehearsal.PHASE2 / rehearsal.PROTOCOL_FILE).read_text())
    assert record.bootstrap.seed == committed["bootstrap"]["seed"] + 1
    assert record.config_hashes[rehearsal.PROTOCOL_FILE] != rehearsal._sha256(
        rehearsal.PHASE2 / rehearsal.PROTOCOL_FILE
    )


def test_a_stage_that_leaves_too_little_memory_stops_the_rehearsal(
    tmp_path: Path, real, ledgers, monkeypatch
):
    inner = _Runner(monkeypatch)

    def runner(*args):
        done = inner(*args)
        done.memory = _memory(min_available_bytes=GIB)
        return done

    code, result = _run_real(real(ledgers["real"]), tmp_path, runner)

    assert code == 1 and not result["passed"]
    assert result["failure"].startswith("too_little_memory_left")
    assert len(result["stages"]) == 1


def test_a_change_to_the_real_ledger_fails_the_rehearsal(
    tmp_path: Path, real, ledgers, monkeypatch
):
    def runner(*_args):
        (ledgers["real"] / "ledger.lock").write_text("")
        return rehearsal.StageResult(1, 0.0, _memory(), {"reason": "stopped here"})

    code, result = _run_real(real(ledgers["real"]), tmp_path, runner)

    assert code == 1
    assert result["failure"].startswith("ledger_changed: the real ledger")


# ---------------------------------------------------------------------------
# Rehearsal 3
# ---------------------------------------------------------------------------


@pytest.fixture
def small(tmp_path: Path, artifacts_root: Path, monkeypatch, capsys):  # noqa: F811
    """An LA manifest with four evaluation speakers, its reservation and tiny bundles."""

    spec = reservation.load_reservation_spec(Path("configs/dev_reservation.yaml").resolve())
    extra = [
        manifest_row(f"LA_E_X{n}", speaker_id=f"LA_02{n:02d}", official_split="evaluation")
        for n in range(1, 5)
    ]
    plan = reservation.plan_reservation([*full_manifest_rows(), *extra], spec)
    record = reservation.build_reservation_record(plan)
    rows = [dict(row) for row in plan.rows]
    reserved = (rows, record, json.dumps(record).encode())
    monkeypatch.setattr(helpers, "_reserved", lambda: reserved)

    la_root = tmp_path / "la_root"
    monkeypatch.setenv(mm.LA_ROOT_ENV_VAR, str(la_root))
    la_root.mkdir()
    la_rows = []
    for row in rows:
        if row["official_split"] == "development":
            (la_root / row["clip_id"]).write_bytes(row["clip_id"].encode())
        la_rows.append({**row, "local_path": row["clip_id"]})
    la_dir = tmp_path / "la_manifest"
    mm.write_manifest_sqlite(la_rows, la_dir / "manifest.sqlite", meta={"built": "test"})
    expected = _expected_record(tmp_path, artifacts_root)

    earlier = tmp_path / "earlier" / rehearsal.RESULT_NAME
    earlier.parent.mkdir()
    earlier.write_text(json.dumps({
        "command": "real-manifest",
        "passed": True,
        "git_commit": mm.code_state().commit,
        "library_versions": scoring_library_versions(),
        "committed_settings_sha256": rehearsal._sha256(
            rehearsal.PHASE2 / rehearsal.PROTOCOL_FILE
        ),
        "stages": [{"name": "score_evaluation", "memory": _memory()}],
    }))
    capsys.readouterr()

    def arguments(ledger: Path) -> list[str]:
        return [
            "synthetic", "--root", str(tmp_path / "run3"), "--real-ledger", str(ledger),
            "--la-manifest-dir", str(la_dir), "--source-artifacts", str(artifacts_root),
            "--reservation", str(tmp_path / "dev_reservation_frozen.json"),
            "--expect-candidates", str(expected), "--real-manifest-result", str(earlier),
            "--workers", "1", "--report-workers", "1",
        ]

    return arguments


def _run_synthetic(arguments, tmp_path: Path, runner) -> tuple[int, dict]:
    args = rehearsal.build_parser().parse_args(arguments)
    code = rehearsal.synthetic(
        args, runner=runner, proc=_meminfo(tmp_path / "proc"), test_n_resamples=50
    )
    return code, json.loads((args.root / rehearsal.RESULT_NAME).read_text())


def test_the_synthetic_rehearsal_builds_freezes_scores_and_reports(
    tmp_path: Path, small, ledgers, monkeypatch
):
    before = {name: rehearsal.fingerprint(folder) for name, folder in ledgers.items()}
    runner = _Runner(monkeypatch, stand_in_models=True)

    code, result = _run_synthetic(small(ledgers["real"]), tmp_path, runner)

    assert (code, result["passed"]) == (0, True), result
    assert [name for name, _ in runner.stages] == [
        "build", "freeze", "score_development", "score_evaluation", "report",
    ]
    # Real commands, with nothing of the stub stage.
    assert all(args[0] == "cli" for name, args in runner.stages if name != "build")
    assert result["step8_prediction"]["predicted_peak_bytes"] == 11 * GIB
    assert result["step8_prediction"]["fits"]
    assert {name: rehearsal.fingerprint(f) for name, f in ledgers.items()} == before


def test_the_synthetic_rehearsal_fails_when_step_8_would_not_fit(
    tmp_path: Path, small, ledgers, monkeypatch
):
    inner = _Runner(monkeypatch, stand_in_models=True)

    def runner(name, *args):
        done = inner(name, *args)
        if name.startswith("score_"):  # fits by itself, not beside the full-size parent
            done.memory = _memory(peak_pss_bytes=24 * GIB)
        return done

    code, result = _run_synthetic(small(ledgers["real"]), tmp_path, runner)

    assert code == 1
    assert result["failure"].startswith("step8_would_not_fit")


@pytest.mark.parametrize("field, value", [
    ("passed", False),
    ("git_commit", "0" * 40),
    ("committed_settings_sha256", "0" * 64),
    ("command", "synthetic"),
    ("library_versions", {}),
])
def test_the_synthetic_rehearsal_needs_the_earlier_result_of_this_commit(
    tmp_path: Path, small, ledgers, field, value
):
    arguments = small(ledgers["real"])
    earlier = tmp_path / "earlier" / rehearsal.RESULT_NAME
    earlier.write_text(json.dumps({**json.loads(earlier.read_text()), field: value}))

    with pytest.raises(rehearsal.Refused, match="real_manifest_result_unusable"):
        rehearsal.synthetic(rehearsal.build_parser().parse_args(arguments))
    assert not (tmp_path / "run3").exists()


def test_an_earlier_result_that_step_8_cannot_use_is_refused_at_the_start(
    tmp_path: Path, small, ledgers
):
    arguments = small(ledgers["real"])
    args = rehearsal.build_parser().parse_args(arguments)
    earlier = args.real_manifest_result
    unmeasured = {"name": "score_evaluation",
                  "memory": _memory(peak_pss_before_last_condition_bytes=None)}
    earlier.write_text(json.dumps({**json.loads(earlier.read_text()), "stages": [unmeasured]}))

    with pytest.raises(rehearsal.Refused, match="step8_not_predicted"):
        rehearsal.synthetic(args)
    earlier.unlink()
    with pytest.raises(rehearsal.Refused, match="real_manifest_result_unusable"):
        rehearsal.synthetic(args)
    assert not (tmp_path / "run3").exists()


def test_the_synthetic_build_runs_as_a_child(tmp_path: Path, small, ledgers):
    args = rehearsal.build_parser().parse_args(small(ledgers["real"]))

    done = rehearsal.run_process(
        "build",
        ["_build-synthetic", "--work-dir", str(tmp_path / "work"),
         "--la-manifest-dir", str(args.la_manifest_dir), "--reservation", str(args.reservation)],
        os.environ, tmp_path, proc=tmp_path / "no_proc", interval=0.1,
    )

    assert done.exit_code == 0, (tmp_path / "build.err").read_text()
    assert set(done.output) == {"clip_tags_sha256", "manifest_hash"}


def test_a_full_size_scoring_that_was_not_measured_fails_the_first_command(
    tmp_path: Path, real, ledgers, monkeypatch
):
    inner = _Runner(monkeypatch)

    def runner(*args):
        done = inner(*args)
        done.memory = _memory(peak_pss_before_last_condition_bytes=None)
        return done

    code, result = _run_real(real(ledgers["real"]), tmp_path, runner)

    assert code == 1 and result["failure"].startswith("step8_not_predicted")
    assert result["stages"][-1]["name"] == "score_evaluation"


# ---------------------------------------------------------------------------
# Isolation
# ---------------------------------------------------------------------------


def _refused(root: Path, real_ledger: Path, inputs=()) -> str:
    with pytest.raises(rehearsal.Refused) as caught:
        rehearsal.check_places(root, real_ledger, list(inputs))
    return caught.value.reason


def test_a_folder_that_could_touch_the_real_run_is_refused(tmp_path: Path, ledgers):
    real_ledger, default = ledgers["real"], ledgers["default"]
    link = tmp_path / "link"
    link.symlink_to(real_ledger)

    assert _refused(tmp_path / "a", Path("relative")) == "real_ledger_not_absolute"
    assert _refused(tmp_path, real_ledger) == "root_exists"
    assert _refused(real_ledger / "run", real_ledger) == "root_overlaps_ledger"
    assert _refused(link / "run", real_ledger) == "root_overlaps_ledger"
    assert _refused(default / "run", real_ledger) == "root_overlaps_ledger"
    assert _refused(tmp_path / "a", tmp_path / "a/ledger") == "root_overlaps_ledger"
    assert _refused(tmp_path / "in/a", real_ledger, [tmp_path / "in"]) == "root_overlaps_input"
    assert _refused(Path("tests/not_ignored_run").resolve(), real_ledger) == "root_in_repository"
    assert rehearsal.check_places(tmp_path / "a", real_ledger, [])["ledger"] == (
        tmp_path.resolve() / "a/ledger"
    )


def test_an_exported_ledger_that_is_not_the_named_one_is_refused(
    tmp_path: Path, ledgers, monkeypatch
):
    monkeypatch.setenv(rehearsal.LEDGER_ENV, str(ledgers["real"]))

    assert _refused(tmp_path / "a", tmp_path / "typo") == "real_ledger_disagrees"
    assert rehearsal.check_places(tmp_path / "a", ledgers["real"], [])
    assert os.environ[rehearsal.LEDGER_ENV] == str(ledgers["real"])


def test_settings_that_could_give_the_real_identity_are_refused(tmp_path: Path):
    good = tmp_path / "good"
    rehearsal.write_settings(good)
    rehearsal.check_settings(good)

    def changed(name: str, edit) -> str:
        folder = tmp_path / name
        shutil.copytree(good, folder)
        spec = yaml.safe_load((folder / rehearsal.PROTOCOL_FILE).read_text())
        edit(spec)
        (folder / rehearsal.PROTOCOL_FILE).write_text(yaml.safe_dump(spec))
        with pytest.raises(rehearsal.Refused) as caught:
            rehearsal.check_settings(folder)
        return caught.value.reason

    committed_seed = yaml.safe_load(
        (rehearsal.PHASE2 / rehearsal.PROTOCOL_FILE).read_text()
    )["bootstrap"]["seed"]
    assert changed("seed", lambda s: s["bootstrap"].update(seed=committed_seed)) == (
        "settings_are_the_real_ones"
    )
    assert changed("more", lambda s: s.update(primary_slice="pooled")) == (
        "settings_differ_too_much"
    )
    (good / "default.yaml").write_text("project: {}\n")
    with pytest.raises(rehearsal.Refused, match="settings_file_changed"):
        rehearsal.check_settings(good)


# ---------------------------------------------------------------------------
# Memory and processes
# ---------------------------------------------------------------------------


def _process(proc: Path, pid: int, parent: int, *, pss_mib: int, swap_mib: int = 0) -> None:
    folder = proc / str(pid)
    folder.mkdir()
    (folder / "stat").write_text(f"{pid} (a) b) S {parent} 1 1")
    (folder / "smaps_rollup").write_text(
        f"Pss: {pss_mib * 1024} kB\nSwapPss: {swap_mib * 1024} kB\n"
    )
    (folder / "status").write_text(f"Name: python\nVmHWM: {2 * pss_mib * 1024} kB\n")


def test_memory_is_summed_over_the_process_tree(tmp_path: Path):
    proc = _meminfo(tmp_path / "proc")
    _process(proc, 10, 1, pss_mib=100)
    _process(proc, 11, 10, pss_mib=200, swap_mib=1)
    _process(proc, 12, 11, pss_mib=300)
    _process(proc, 20, 1, pss_mib=999)  # another tree
    _process(proc, 13, 10, pss_mib=1)
    (proc / "13" / "smaps_rollup").unlink()  # exited between the listing and the read

    trace = rehearsal.MemoryTrace(proc, 10)
    trace.sample()
    split = trace.samples[0][0]
    _process(proc, 14, 10, pss_mib=400)
    trace.sample()
    memory = trace.summary(split_at=split)

    assert memory["peak_pss_before_last_condition_bytes"] == 600 * 2**20
    assert memory["peak_pss_bytes"] == 1000 * 2**20
    assert memory["peak_swap_pss_bytes"] == 2**20
    assert memory["sum_high_water_bytes"] == 2000 * 2**20
    assert memory["min_available_bytes"] == 30 * GIB


def test_the_memory_rule():
    assert rehearsal.memory_failure(_memory()) is None
    assert rehearsal.memory_failure(None) == "memory_not_measured"
    assert rehearsal.memory_failure(_memory(min_available_bytes=4 * GIB)) == (
        "too_little_memory_left"
    )
    assert rehearsal.memory_failure(_memory(peak_swap_pss_bytes=GIB)) == "stage_was_swapped"


def test_a_host_that_cannot_be_measured_or_is_busy_is_refused(tmp_path: Path):
    with pytest.raises(rehearsal.Refused, match="memory_not_measurable"):
        rehearsal._baseline(tmp_path / "no_proc")
    with pytest.raises(rehearsal.Refused, match="host_busy"):
        rehearsal._baseline(_meminfo(tmp_path / "proc", available_gib=10))


def test_a_stage_runs_in_a_child_and_keeps_its_output(tmp_path: Path):
    done = rehearsal.run_process(
        "version", ["cli", "--version"], os.environ, tmp_path,
        proc=tmp_path / "no_proc", interval=0.1,
    )

    assert done.exit_code == 0
    assert done.memory is None
    assert (tmp_path / "version.out").read_text().strip()


def _stage_script(tmp_path: Path, monkeypatch, code: str) -> None:
    """Make ``run_process`` start ``code`` in place of a hidden stage."""

    script = tmp_path / "stage.py"
    script.write_text(code)
    monkeypatch.setattr(rehearsal, "__file__", str(script))


def test_error_output_that_is_not_utf8_does_not_hang_a_stage(tmp_path: Path, monkeypatch):
    _stage_script(
        tmp_path, monkeypatch,
        "import sys\nsys.stderr.buffer.write(b'\\xff\\n' + b'x' * 1_000_000)\n",
    )

    done = rehearsal.run_process(
        "noisy", ["_noisy"], os.environ, tmp_path, proc=tmp_path / "no_proc", interval=0.1
    )

    assert done.exit_code == 0
    assert (tmp_path / "noisy.err").stat().st_size > 1_000_000


@pytest.mark.parametrize("number", [signal.SIGHUP, signal.SIGTERM])
def test_a_signal_stops_the_running_stage(tmp_path: Path, monkeypatch, number):
    pid_file = tmp_path / "pid"
    _stage_script(
        tmp_path, monkeypatch,
        "import os, sys, time\nfrom pathlib import Path\n"
        "Path(sys.argv[2] + '.tmp').write_text(str(os.getpid()))\n"
        "os.replace(sys.argv[2] + '.tmp', sys.argv[2])\ntime.sleep(60)\n",
    )

    def send() -> None:
        deadline = time.monotonic() + 30
        while not pid_file.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        os.kill(os.getpid(), number)

    before = signal.getsignal(number)
    with pytest.raises(SystemExit) as stopped, rehearsal.stop_on_signals():
        sender = threading.Thread(target=send)
        sender.start()
        rehearsal.run_process(
            "sleep", ["_sleep", str(pid_file)], os.environ, tmp_path,
            proc=tmp_path / "no_proc", interval=0.1,
        )
    sender.join()

    assert stopped.value.code == 128 + number
    with pytest.raises(ProcessLookupError):
        os.kill(int(pid_file.read_text()), 0)
    assert signal.getsignal(number) == before


# ---------------------------------------------------------------------------
# The host runbook
# ---------------------------------------------------------------------------


def test_the_runbook_commands_parse():
    text = Path("docs/reproduction.md").read_text(encoding="utf-8")
    section = text.split("\n## 13. ", 1)[1].split("\n## ", 1)[0]
    commands = []
    for block in re.findall(r"^```bash\n(.*?)^```", section, flags=re.M | re.S):
        for line in block.replace("\\\n", " ").splitlines():
            if "scripts/df_rehearsal.py " in line:
                commands.append(shlex.split(line.split("scripts/df_rehearsal.py ", 1)[1]))

    assert [c[0] for c in commands] == ["real-manifest", "synthetic"]
    for command in commands:
        rehearsal.build_parser().parse_args(command)
