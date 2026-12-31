"""Rehearsals of the ASVspoof 2021 DF transfer test (docs/reproduction.md section 13, step 5).

``real-manifest`` runs rehearsals 1 and 2 on the real DF manifest: a label-only report and a
full-size ``eval-report``, both on random scores. ``synthetic`` runs rehearsal 3: LA
development plus a small synthetic DF through build, freeze, score and report with the real
bundles. **Nothing either command writes is a result.**

A freeze record made from the committed settings, the real manifest and the same commit is the
real run's identity, and the ledger counts a test set by its audio. So each command works in a
new folder with its own ledger, artifacts, stores, reports, record and settings, the settings
differ from ``configs/phase2`` in frozen fields, and the real and default ledgers are compared
before and after.

Every stage runs in its own process, so that its memory can be measured (Linux only). The
evaluation commands are the real ones. Only the ``_stub-score`` stage replaces anything: it
gives random scores, reads no audio and takes development parity as passed.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

REPO = Path(__file__).resolve().parents[1]
PHASE2 = REPO / "configs/phase2"
DF_MANIFEST_SETTINGS = REPO / "configs/df/manifest.yaml"
PROTOCOL_FILE = "evaluation_protocol.yaml"
LEDGER_ENV = "VOICE_DETECTOR_LEDGER_DIR"
ARTIFACTS_ENV = "VOICE_DETECTOR_ARTIFACTS_DIR"

RESULT_NAME = "rehearsal_result.json"
RECORD_NAME = "evaluation_freeze_REHEARSAL.json"
MARKER_NAME = "REHEARSAL-NOT-A-RESULT.txt"
RESULT_SCHEMA = "df-rehearsal-v1"

# The pass rule, fixed before any rehearsal is run.
MIN_AVAILABLE_FRACTION = 0.15  # of MemTotal, in every stage and in the step 8 prediction
MAX_SWAP_BYTES = 256 * 2**20  # of the stage's own processes
MIN_IDLE_FRACTION = 0.70  # available before the start, for a measurement that means something
SAMPLE_SECONDS = 2.0

STUB_SEED = 20261231
UNMET_TARGET = 0.49  # the loader takes (0, 0.5); random scores cannot meet real targets
DECODE_CHECK_CLIPS = 2000
SYNTHETIC_LA_NO_CODEC = 20  # per class, so that the wiring check cannot fail by chance
_CONDITION_DONE = re.compile(r": done, \d+ clips x ")
_ALLOWED = (("bootstrap", "seed"), ("wiring_check", "reference_eer"),
            ("wiring_check", "max_abs_eer_difference"))


class Refused(Exception):
    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason
        self.detail = detail


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Memory
# ---------------------------------------------------------------------------


def _kib_fields(path: Path) -> dict[str, int]:
    """``Name: 123 kB`` lines of a /proc file, in bytes."""

    fields = {}
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[2] == "kB":
            fields[parts[0].rstrip(":")] = int(parts[1]) * 1024
    return fields


def read_meminfo(proc: Path) -> dict[str, int] | None:
    try:
        info = _kib_fields(proc / "meminfo")
    except OSError:
        return None
    return info if {"MemTotal", "MemAvailable"} <= info.keys() else None


def _process_tree(proc: Path, root_pid: int) -> list[int]:
    children: dict[int, list[int]] = {}
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / "stat").read_text()
            parent = int(stat.rsplit(")", 1)[1].split()[1])
        except (OSError, IndexError, ValueError):
            continue  # it exited while being listed
        children.setdefault(parent, []).append(int(entry.name))
    tree, pending = [], [root_pid]
    while pending:
        pid = pending.pop()
        tree.append(pid)
        pending += children.get(pid, [])
    return tree


class MemoryTrace:
    """Samples of one process tree: proportional set size, swap and what the host has left."""

    def __init__(self, proc: Path, pid: int) -> None:
        self.proc, self.pid = proc, pid
        self.samples: list[tuple[float, int]] = []  # time, PSS of the tree
        self.peak_swap = 0
        self.min_available: int | None = None
        self.total: int | None = None
        self.high_water: dict[int, int] = {}

    def sample(self) -> None:
        info = read_meminfo(self.proc)
        if info is None:
            return
        pss = swap = seen = 0
        for pid in _process_tree(self.proc, self.pid):
            try:
                rollup = _kib_fields(self.proc / str(pid) / "smaps_rollup")
                status = _kib_fields(self.proc / str(pid) / "status")
            except OSError:
                continue  # it exited between the listing and the read
            if "Pss" not in rollup:
                continue
            seen += 1
            pss += rollup["Pss"]
            swap += rollup.get("SwapPss", 0)
            self.high_water[pid] = max(self.high_water.get(pid, 0), status.get("VmHWM", 0))
        if not seen:
            return
        self.total = info["MemTotal"]
        available = info["MemAvailable"]
        self.min_available = min(available, self.min_available or available)
        self.peak_swap = max(self.peak_swap, swap)
        self.samples.append((time.monotonic(), pss))

    def summary(self, split_at: float | None = None) -> dict[str, Any] | None:
        if not self.samples:
            return None
        before = [pss for at, pss in self.samples if split_at is not None and at <= split_at]
        return {
            "samples": len(self.samples),
            "total_bytes": self.total,
            "min_available_bytes": self.min_available,
            "peak_pss_bytes": max(pss for _, pss in self.samples),
            "peak_pss_before_last_condition_bytes": max(before) if before else None,
            "peak_swap_pss_bytes": self.peak_swap,
            "sum_high_water_bytes": sum(self.high_water.values()),
        }


def memory_failure(memory: Mapping[str, Any] | None) -> str | None:
    if memory is None:
        return "memory_not_measured"
    if memory["min_available_bytes"] < MIN_AVAILABLE_FRACTION * memory["total_bytes"]:
        return "too_little_memory_left"
    if memory["peak_swap_pss_bytes"] > MAX_SWAP_BYTES:
        return "stage_was_swapped"
    return None


def full_size_memory(real: Mapping[str, Any]) -> Mapping[str, Any]:
    """Memory of the full-size stub scoring, with what step 8 is predicted from."""

    for stage in real.get("stages") or []:
        memory = stage.get("memory") or {}
        if (
            stage.get("name") == "score_evaluation"
            and memory.get("peak_pss_before_last_condition_bytes") is not None
        ):
            return memory
    raise Refused("step8_not_predicted", "the full-size scoring peak was not measured")


def predict_step8(
    real: Mapping[str, Any],
    synthetic_stages: Sequence[Mapping[str, Any]],
    *,
    idle_available: int,
    total: int,
) -> dict[str, Any]:
    """Peak of the real DF scoring, which neither rehearsal runs as such.

    The full-size run has the parent's rows but no models and no workers; the synthetic run
    has both on a small set. The larger of (parent until its last condition was done, plus
    the whole synthetic scoring tree) and the parent's own peak, which may come after the
    workers have gone.
    """

    stub = full_size_memory(real)
    before = stub["peak_pss_before_last_condition_bytes"]
    workers = [
        s["memory"]["peak_pss_bytes"]
        for s in synthetic_stages
        if s["name"].startswith("score_")
    ]
    if not workers:
        raise Refused("step8_not_predicted", "no synthetic scoring stage was measured")
    predicted = max(before + max(workers), stub["peak_pss_bytes"])
    return {
        "predicted_peak_bytes": predicted,
        "idle_available_bytes": idle_available,
        "fits": idle_available - predicted >= MIN_AVAILABLE_FRACTION * total,
    }


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class StageResult:
    exit_code: int
    seconds: float
    memory: dict[str, Any] | None
    output: dict[str, Any]


def _json_or_empty(text: str) -> dict[str, Any]:
    try:
        value = json.loads(text)
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


@contextlib.contextmanager
def stop_on_signals():
    """Turn a hang-up or termination into ``SystemExit``.

    A stage has its own session, so it outlives this process unless the ``finally`` blocks
    run. A signal that is ignored already (``nohup``) stays ignored.
    """

    wanted = (signal.SIGHUP, signal.SIGTERM)
    before = {s: signal.getsignal(s) for s in wanted}
    ours = [s for s in wanted if before[s] != signal.SIG_IGN]

    def stop(number: int, _frame: Any) -> None:
        for other in ours:  # a second signal must not cut the clean-up short
            signal.signal(other, signal.SIG_IGN)
        raise SystemExit(128 + number)

    try:
        for number in ours:
            signal.signal(number, stop)
        yield
    finally:
        for number in ours:
            signal.signal(number, before[number])


def run_process(
    name: str,
    args: Sequence[str],
    env: Mapping[str, str],
    log_dir: Path,
    *,
    proc: Path = Path("/proc"),
    interval: float = SAMPLE_SECONDS,
) -> StageResult:
    """Run one stage in a child process, keeping its output in files and tracing its memory.

    ``args`` begins with ``cli`` for an evaluation command or with a hidden stage of this
    script.
    """

    if args[0] == "cli":
        command = [sys.executable, "-m", "voice_detector.cli", *args[1:]]
    else:
        command = [sys.executable, str(Path(__file__).resolve()), *args]
    started = time.monotonic()
    last_done: list[float] = []
    out_path = log_dir / f"{name}.out"
    err_path = log_dir / f"{name}.err"
    with open(out_path, "w") as out, open(err_path, "w", encoding="utf-8") as err:
        # A byte that is not UTF-8 must not end the thread that empties the pipe.
        child = subprocess.Popen(
            command, cwd=REPO, env=dict(env), stdout=out, stderr=subprocess.PIPE,
            encoding="utf-8", errors="replace", start_new_session=True,
        )

        def drain() -> None:
            for line in child.stderr:
                if _CONDITION_DONE.search(line):
                    last_done[:] = [time.monotonic()]
                err.write(line)
                err.flush()

        reader = threading.Thread(target=drain, daemon=True)
        try:
            reader.start()
            trace = MemoryTrace(proc, child.pid)
            while True:
                trace.sample()
                try:
                    child.wait(timeout=interval)
                    break
                except subprocess.TimeoutExpired:
                    pass
        finally:
            if child.poll() is None:  # interrupted: the workers go with the child
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(child.pid, signal.SIGKILL)
                child.wait()
            if reader.is_alive():
                reader.join(timeout=30)
    return StageResult(
        child.returncode,
        round(time.monotonic() - started, 1),
        trace.summary(last_done[0] if last_done else None),
        _json_or_empty(out_path.read_text(encoding="utf-8", errors="replace")),
    )


# ---------------------------------------------------------------------------
# Isolation and settings
# ---------------------------------------------------------------------------


def _overlaps(one: Path, other: Path) -> bool:
    return one == other or one.is_relative_to(other) or other.is_relative_to(one)


def _default_ledger() -> Path:
    from voice_detector.eval_ledger import ledger_dir

    inherited = os.environ.pop(LEDGER_ENV, None)
    try:
        return ledger_dir()
    finally:
        if inherited is not None:
            os.environ[LEDGER_ENV] = inherited


def fingerprint(folder: Path) -> dict[str, str] | None:
    """Every file in a ledger folder with its hash, read without opening the ledger."""

    if not folder.exists():
        return None
    return {
        path.relative_to(folder).as_posix(): "folder" if path.is_dir() else _sha256(path)
        for path in sorted(folder.rglob("*"))
    }


def check_places(root: Path, real_ledger: Path, inputs: Sequence[Path]) -> dict[str, Path]:
    """Refuse a rehearsal folder or a ledger that could touch the real run."""

    from voice_detector.silence_probes import writes_into_repository

    if not real_ledger.is_absolute():
        raise Refused("real_ledger_not_absolute", str(real_ledger))
    real = real_ledger.resolve()
    inherited = os.environ.get(LEDGER_ENV)
    if inherited and Path(inherited).expanduser().resolve() != real:
        raise Refused(
            "real_ledger_disagrees", f"--real-ledger is not the folder that {LEDGER_ENV} names"
        )
    default = _default_ledger()
    root = root.resolve()
    if root.exists():
        raise Refused("root_exists", "a rehearsal needs a folder that does not exist yet")
    ledger = root / "ledger"
    for name, other in (("real ledger", real), ("default ledger", default)):
        if _overlaps(root, other) or _overlaps(ledger.resolve(), other):
            raise Refused("root_overlaps_ledger", f"the rehearsal folder overlaps the {name}")
    for given in inputs:
        if _overlaps(root, given.resolve()):
            raise Refused("root_overlaps_input", str(given))
    if writes_into_repository(root, directory=True):
        raise Refused("root_in_repository", "use a folder outside the checkout")
    return {"root": root, "ledger": ledger, "real": real, "default": default}


def write_settings(
    folder: Path,
    *,
    tags_sha256: str | None = None,
    test_n_resamples: int | None = None,
) -> None:
    """The committed Phase 2 settings, changed only so that no record can be the real one.

    ``test_n_resamples`` is for the tests; no command-line option reaches it.
    """

    folder.mkdir()
    for path in sorted(PHASE2.iterdir()):
        if path.name != PROTOCOL_FILE:
            shutil.copyfile(path, folder / path.name)
    spec = yaml.safe_load((PHASE2 / PROTOCOL_FILE).read_text(encoding="utf-8"))
    spec["bootstrap"]["seed"] += 1
    wiring = spec["wiring_check"]
    wiring["reference_eer"] = dict.fromkeys(wiring["reference_eer"], UNMET_TARGET)
    wiring["max_abs_eer_difference"] = UNMET_TARGET
    if tags_sha256 is not None:
        spec["clip_tags"]["sha256"] = tags_sha256
    if test_n_resamples is not None:
        spec["bootstrap"]["n_resamples"] = test_n_resamples
    (folder / PROTOCOL_FILE).write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")


def check_settings(folder: Path, *, extra_allowed: Sequence[tuple[str, str]] = ()) -> None:
    """The settings differ from the committed ones in the allowed fields and in no other."""

    names = {p.name for p in PHASE2.iterdir()}
    if {p.name for p in folder.iterdir()} != names:
        raise Refused("settings_files_differ")
    for name in names - {PROTOCOL_FILE}:
        if _sha256(folder / name) != _sha256(PHASE2 / name):
            raise Refused("settings_file_changed", name)
    committed, mine = (
        yaml.safe_load((d / PROTOCOL_FILE).read_text(encoding="utf-8")) for d in (PHASE2, folder)
    )
    if mine["bootstrap"]["seed"] == committed["bootstrap"]["seed"]:
        raise Refused("settings_are_the_real_ones", "the bootstrap seed is the committed one")
    for section, key in (*_ALLOWED, *extra_allowed):
        committed[section].pop(key)
        mine[section].pop(key)
    if committed != mine:
        raise Refused("settings_differ_too_much")


def check_record(record_path: Path) -> None:
    """The frozen record cannot be the identity of a run with the committed settings."""

    from voice_detector.evaluation import load_freeze_record

    record = load_freeze_record(record_path, allow_tag_slices=True)
    committed = yaml.safe_load((PHASE2 / PROTOCOL_FILE).read_text(encoding="utf-8"))
    if (
        record.bootstrap.seed == committed["bootstrap"]["seed"]
        or record.config_hashes[PROTOCOL_FILE] == _sha256(PHASE2 / PROTOCOL_FILE)
    ):
        raise Refused("record_is_the_real_identity")


def copy_bundles(source: Path, artifacts: Path, expected_record: Path) -> list[Path]:
    from voice_detector.evaluation import load_freeze_record

    copies = []
    for candidate in load_freeze_record(expected_record).candidates:
        bundle = source / candidate.candidate_id
        if not bundle.is_dir():
            raise Refused("bundle_not_found", candidate.candidate_id)
        # A bundle's hash covers every file in its folder.
        # Nothing is left out, so a stray file fails here and not first at the real freeze.
        copies.append(shutil.copytree(bundle, artifacts / candidate.candidate_id))
    return copies


# ---------------------------------------------------------------------------
# The two commands
# ---------------------------------------------------------------------------


class Rehearsal:
    def __init__(
        self,
        command: str,
        places: Mapping[str, Path],
        *,
        runner: Callable[..., StageResult],
        baseline: Mapping[str, int],
    ) -> None:
        from voice_detector.manifest import code_state
        from voice_detector.runtime import scoring_library_versions

        self.places, self.runner = places, runner
        self.root = places["root"]
        self.before = {name: fingerprint(places[name]) for name in ("real", "default")}
        self.root.mkdir(parents=True, exist_ok=False)
        for name in ("ledger", "artifacts", "stores", "logs"):
            (self.root / name).mkdir()
        (self.root / MARKER_NAME).write_text(
            "A rehearsal of the DF transfer test. Scores are random or from synthetic audio. "
            "Nothing here is a result.\n"
        )
        # A copy: git, the audio root and the rest of the shell's settings stay.
        self.env = {
            **os.environ,
            LEDGER_ENV: str(places["ledger"]),
            ARTIFACTS_ENV: str(self.root / "artifacts"),
        }
        self.result: dict[str, Any] = {
            "schema_version": RESULT_SCHEMA,
            "command": command,
            "passed": False,
            "git_commit": code_state(REPO).commit,
            "library_versions": scoring_library_versions(),
            "committed_settings_sha256": _sha256(PHASE2 / PROTOCOL_FILE),
            "stub_seed": STUB_SEED,
            "idle_available_bytes": baseline["MemAvailable"],
            "total_bytes": baseline["MemTotal"],
            "stages": [],
        }
        self.save()

    def save(self) -> None:
        target = self.root / RESULT_NAME
        partial = target.with_suffix(".tmp")
        partial.write_text(json.dumps(self.result, indent=2, sort_keys=True) + "\n")
        partial.replace(target)

    def stage(self, name: str, *args: Any) -> dict[str, Any]:
        print(f"REHEARSAL stage {name}", file=sys.stderr, flush=True)
        done = self.runner(name, [str(a) for a in args], self.env, self.root / "logs")
        self.result["stages"].append(
            {"name": name, "exit_code": done.exit_code, "seconds": done.seconds,
             "memory": done.memory}
        )
        self.save()
        if done.exit_code != 0:
            raise Refused(
                "stage_failed",
                f"{name}: {done.output.get('reason') or done.output.get('status') or ''} "
                f"(logs/{name}.out, logs/{name}.err)",
            )
        failure = memory_failure(done.memory)
        if failure is not None:
            raise Refused(failure, name)
        return done.output

    def freeze_score(
        self,
        *,
        manifest: Path,
        settings: Path,
        bundles: Sequence[Path],
        reservation: Path,
        expected: Path,
        score: Sequence[str],
        workers: int,
        reason: str,
    ) -> dict[str, Path]:
        config = settings / "default.yaml"
        paths = {
            "record": self.root / RECORD_NAME,
            "development": self.root / "stores/predictions_dev_REHEARSAL.db",
            "evaluation": self.root / "stores/predictions_REHEARSAL.db",
        }
        frozen = self.stage(
            "freeze", "cli", "eval-freeze", "--manifest-dir", manifest, "--config", config,
            "--evaluation-config", settings / PROTOCOL_FILE,
            "--reservation-record", reservation, "--expect-candidates", expected,
            *(a for bundle in bundles for a in ("--bundle", bundle)),
            "--out", paths["record"],
        )
        check_record(paths["record"])
        self.result["manifest_hash"] = frozen.get("manifest_hash")
        self.result["freeze_preflight"] = frozen.get("preflight")
        self.result["rehearsal_settings_sha256"] = _sha256(settings / PROTOCOL_FILE)
        common = ("eval-score", "--manifest-dir", manifest, "--config", config,
                  "--freeze-record", paths["record"], "--workers", workers)
        self.stage(
            "score_development", *score, *common,
            "--partition", "development", "--store", paths["development"],
        )
        out = self.stage(
            "score_evaluation", *score, *common,
            "--partition", "evaluation", "--store", paths["evaluation"],
            "--dev-store", paths["development"], "--second-run-reason", reason,
        )
        # What the ledger or the pre-ledger list knew of this audio stays visible.
        self.result["earlier_runs"] = (out.get("evaluation_run") or {}).get("earlier")
        self.save()
        return paths

    def report(
        self, manifest: Path, settings: Path, paths: Mapping[str, Path], workers: int
    ) -> None:
        out = self.stage(
            "report", "cli", "eval-report", "--manifest-dir", manifest,
            "--evaluation-config", settings / PROTOCOL_FILE,
            "--freeze-record", paths["record"], "--store", paths["evaluation"],
            "--dev-store", paths["development"],
            "--out-dir", self.root / "report_REHEARSAL", "--bootstrap", "--workers", workers,
        )
        if out.get("status") != "reported":
            raise Refused("report_not_complete", str(out.get("status")))

    def finish(self, failure: str | None) -> int:
        changed = [
            name for name, before in self.before.items()
            if fingerprint(self.places[name]) != before
        ]
        if changed:
            failure = (
                f"ledger_changed: the {' and '.join(changed)} ledger folder changed during the "
                "rehearsal (another evaluation on this host would do this too)"
            )
        self.result["passed"] = failure is None
        self.result["failure"] = failure
        self.save()
        print(json.dumps(
            {"status": "passed" if failure is None else "failed", "failure": failure,
             "result": str(self.root / RESULT_NAME),
             "note": "REHEARSAL: nothing here is a result"},
            indent=2,
        ))
        return 0 if failure is None else 1


def _baseline(proc: Path) -> dict[str, int]:
    info = read_meminfo(proc)
    if info is None:
        raise Refused("memory_not_measurable", "the rehearsals need Linux /proc")
    if info["MemAvailable"] < MIN_IDLE_FRACTION * info["MemTotal"]:
        raise Refused("host_busy", "too little memory is free to measure a rehearsal")
    return info


def _run(rehearsal: Rehearsal, flow: Callable[[], None]) -> int:
    failure = None
    try:
        flow()
    except Refused as exc:
        failure = str(exc)
    except BaseException as exc:
        code = f" {exc.code}" if isinstance(exc, SystemExit) else ""
        rehearsal.finish(f"stopped: {type(exc).__name__}{code}")
        raise
    return rehearsal.finish(failure)


def real_manifest(
    args: argparse.Namespace,
    *,
    runner: Callable[..., StageResult] = run_process,
    proc: Path = Path("/proc"),
    test_n_resamples: int | None = None,
) -> int:
    """Rehearsals 1 and 2 on the real DF manifest, with random scores."""

    baseline = _baseline(proc)
    places = check_places(args.root, args.real_ledger, [args.manifest_dir, args.source_artifacts])
    rehearsal = Rehearsal("real-manifest", places, runner=runner, baseline=baseline)
    root, manifest = rehearsal.root, args.manifest_dir.resolve()

    def flow() -> None:
        bundles = copy_bundles(args.source_artifacts, root / "artifacts", args.expect_candidates)
        settings = root / "settings"
        write_settings(settings, test_n_resamples=test_n_resamples)
        check_settings(
            settings,
            extra_allowed=[] if test_n_resamples is None else [("bootstrap", "n_resamples")],
        )
        rehearsal.result["decode_check"] = rehearsal.stage(
            "decode_check", "_decode-check", "--manifest-dir", manifest, "--settings", settings
        )
        rehearsal.result["report_workers"] = args.report_workers
        paths = rehearsal.freeze_score(
            manifest=manifest, settings=settings, bundles=bundles,
            reservation=args.reservation.resolve(), expected=args.expect_candidates.resolve(),
            score=("_stub-score",), workers=1,
            reason="REHEARSAL: random scores, not a result",
        )
        full_size_memory(rehearsal.result)  # rehearsal 3 needs it
        # Rehearsal 1: labels and tags only, before the long report.
        rehearsal.result["label_report"] = rehearsal.stage(
            "label_report", "_label-report", "--manifest-dir", manifest,
            "--freeze-record", paths["record"], "--store", paths["evaluation"],
            "--out-dir", root / "report_REHEARSAL_labels",
        )
        # Rehearsal 2.
        rehearsal.report(manifest, settings, paths, args.report_workers)

    return _run(rehearsal, flow)


def synthetic(
    args: argparse.Namespace,
    *,
    runner: Callable[..., StageResult] = run_process,
    proc: Path = Path("/proc"),
    test_n_resamples: int | None = None,
) -> int:
    """Rehearsal 3: LA development and a synthetic DF, with the real bundles."""

    from voice_detector.manifest import code_state
    from voice_detector.runtime import scoring_library_versions

    try:
        text = args.real_manifest_result.read_text(encoding="utf-8")
    except OSError as exc:
        raise Refused("real_manifest_result_unusable", "the file cannot be read") from exc
    real = _json_or_empty(text)
    if (
        real.get("command") != "real-manifest"
        or not real.get("passed")
        or real.get("git_commit") != code_state(REPO).commit
        or real.get("committed_settings_sha256") != _sha256(PHASE2 / PROTOCOL_FILE)
        or real.get("library_versions") != scoring_library_versions()
    ):
        raise Refused(
            "real_manifest_result_unusable",
            "it must be a passed real-manifest result of this commit, these settings and these "
            "library versions",
        )
    full_size_memory(real)
    baseline = _baseline(proc)
    places = check_places(
        args.root, args.real_ledger,
        [args.la_manifest_dir, args.source_artifacts, args.real_manifest_result.parent],
    )
    rehearsal = Rehearsal("synthetic", places, runner=runner, baseline=baseline)
    root = rehearsal.root

    def flow() -> None:
        bundles = copy_bundles(args.source_artifacts, root / "artifacts", args.expect_candidates)
        built = rehearsal.stage(
            "build", "_build-synthetic", "--work-dir", root / "synthetic",
            "--la-manifest-dir", args.la_manifest_dir.resolve(),
            "--reservation", args.reservation.resolve(),
        )
        settings = root / "settings"
        write_settings(
            settings, tags_sha256=built["clip_tags_sha256"], test_n_resamples=test_n_resamples
        )
        extra = [("clip_tags", "sha256")]
        if test_n_resamples is not None:
            extra.append(("bootstrap", "n_resamples"))
        check_settings(settings, extra_allowed=extra)
        manifest = root / "synthetic/manifest"
        rehearsal.result["workers"] = args.workers
        rehearsal.result["report_workers"] = args.report_workers
        paths = rehearsal.freeze_score(
            manifest=manifest, settings=settings, bundles=bundles,
            reservation=args.reservation.resolve(), expected=args.expect_candidates.resolve(),
            score=("cli",), workers=args.workers,
            reason="REHEARSAL: synthetic audio, not a result",
        )
        rehearsal.report(manifest, settings, paths, args.report_workers)
        prediction = predict_step8(
            real, rehearsal.result["stages"],
            idle_available=baseline["MemAvailable"], total=baseline["MemTotal"],
        )
        rehearsal.result["step8_prediction"] = prediction
        if not prediction["fits"]:
            raise Refused(
                "step8_would_not_fit",
                "repeat this rehearsal with the smaller --workers that step 8 would use",
            )

    return _run(rehearsal, flow)


# ---------------------------------------------------------------------------
# Hidden stages, each in its own process
# ---------------------------------------------------------------------------


def stub_score(argv: Sequence[str]) -> int:
    """``eval-score`` with random scores, no audio and parity taken as passed."""

    import numpy as np

    from voice_detector import eval_scoring
    from voice_detector.cli import main as cli_main
    from voice_detector.scoring import WaveformScore

    argv = list(argv)
    if not argv or argv[0] != "eval-score":
        raise Refused("stub_scores_eval_score_only")
    argv[argv.index("--workers") + 1] = "1"  # spawned workers would not see the stand-ins
    waveform = np.random.default_rng(STUB_SEED).normal(0, 0.1, 8000).astype(np.float32)

    class Scorer:
        sample_rate_hz = 16000

        def __init__(self, threshold: float, seed: int) -> None:
            self.threshold = threshold
            self.random = np.random.default_rng(seed)

        def score_waveform(self, _waveform: Any) -> WaveformScore:
            return WaveformScore(clip_score=float(self.random.random()), n_windows=1)

    def load_scorers(record: Any, *_args: Any, **_kwargs: Any) -> dict[str, Scorer]:
        return {
            c.candidate_id: Scorer(c.threshold, STUB_SEED + number)
            for number, c in enumerate(record.candidates)
        }

    stand_ins = {
        "load_scorers": load_scorers,
        "decode_verified": lambda *_args: waveform,
        "dev_parity": lambda _store, _root, candidates, _tolerances: {
            c: {"within_tolerance": True, "checked": False, "stubbed": True} for c in candidates
        },
    }
    originals = {name: getattr(eval_scoring, name) for name in stand_ins}  # all must exist
    try:
        for name, value in stand_ins.items():
            setattr(eval_scoring, name, value)
        return cli_main(argv)
    finally:
        for name, value in originals.items():
            setattr(eval_scoring, name, value)


def label_report(args: argparse.Namespace) -> int:
    """Rehearsal 1: every slice on the real labels and tags, without intervals."""

    from voice_detector.eval_preflight import open_record
    from voice_detector.eval_report import generate_report
    from voice_detector.manifest import read_manifest_sqlite
    from voice_detector.prediction_store import read_predictions

    catalog = args.manifest_dir / "manifest.sqlite"
    rows, _meta = read_manifest_sqlite(catalog)
    record, tags = open_record(args.freeze_record, rows, catalog)
    rows = None
    report = generate_report(
        record, read_predictions(args.store), output_dir=args.out_dir,
        primary_partition="evaluation", tags=tags,
        provenance={"rehearsal": True, "note": "random scores, not a result"},
    )
    empty = sorted({
        s["slice_id"]
        for result in report["results"]
        for s in result["slices"]
        if not (s["metrics"]["n_bonafide"] and s["metrics"]["n_spoof"])
    })
    out = {"pairs": len(report["results"]), "slices": len(record.slices), "one_class": empty}
    if empty:
        out["reason"] = "slice_one_class"
    print(json.dumps(out))
    return 1 if empty else 0


def decode_check(manifest_dir: Path, settings: Path, n_clips: int = DECODE_CHECK_CLIPS) -> int:
    """Decode and silence-trim real DF clips as scoring does. No model and no score."""

    from voice_detector.eval_scoring import apply_condition, check_scoring_settings, decode_verified
    from voice_detector.evaluation import load_evaluation_spec
    from voice_detector.manifest import read_manifest_sqlite

    spec = load_evaluation_spec(settings / PROTOCOL_FILE)
    robustness, _ = check_scoring_settings(spec, settings, spec["conditions"])
    rows, _meta = read_manifest_sqlite(manifest_dir / "manifest.sqlite")
    clips = sorted(
        (r for r in rows if r["official_split"] == "evaluation"),
        key=lambda r: hashlib.sha256(str(r["clip_id"]).encode()).hexdigest(),
    )[:n_clips]
    if not clips:
        raise Refused("no_evaluation_clips")
    started = time.perf_counter()
    for row in clips:
        waveform = decode_verified(str(row["local_path"]), 16000, str(row["checksum_sha256"]))
        apply_condition(
            waveform, clip_id=str(row["clip_id"]), condition="silence_trim", spec=robustness,
            sample_rate_hz=16000,
        )
    seconds = max(time.perf_counter() - started, 1e-9)
    print(json.dumps({"clips": len(clips), "clips_per_second": round(len(clips) / seconds, 1)}))
    return 0


def synthetic_inputs(
    work: Path, la_speakers: Sequence[str], codecs: Sequence[str], vocoders: Sequence[str],
    bonafide: tuple[str, str],
) -> dict[str, Any]:
    """Write DF-shaped metadata, two file maps and noise audio that fill every slice.

    Each source has four speakers with both classes under every codec; the 2019 part has
    more clips without a codec, for the wiring check. Its speakers have to be LA evaluation
    speakers, which the builder requires. Both classes are the same noise.
    """

    import numpy as np
    import soundfile as sf

    attack_ids = [f"A{n:02d}" for n in range(7, 20)]
    speakers = {
        "asvspoof": list(la_speakers),
        "vcc2018": [f"SYN_V18_{n}" for n in range(4)],
        "vcc2020": [f"SYN_V20_{n}" for n in range(4)],
    }
    extra = (SYNTHETIC_LA_NO_CODEC - len(la_speakers)) // len(la_speakers)
    trials: list[list[str]] = []
    maps: dict[str, list[list[str]]] = {"vctk": [], "vcc": []}
    for source, names in speakers.items():
        la = source == "asvspoof"
        # VCC has no waveform concatenation.
        classes = [v for v in vocoders if la or v != "waveform_concatenation"]
        fakes = 0
        for speaker in names:
            wanted = list(enumerate(codecs))
            if la:
                wanted += [(codecs.index("nocodec"), "nocodec")] * extra
            for codec_number, codec in wanted:
                for label in ("bonafide", "spoof"):
                    fake = label == "spoof"
                    clip_id = f"SYN_DF_{len(trials):05d}"
                    attack = (attack_ids[fakes % 13] if la else "SYN_VC") if fake else bonafide[0]
                    vocoder = classes[fakes % len(classes)] if fake else bonafide[1]
                    fakes += fake
                    trials.append([
                        speaker, clip_id, codec, source, attack, label, "notrim", "eval",
                        vocoder, "-", "-", "-", "-",
                    ])
                    recording = f"SYNREC_{source}_{codec_number}"
                    if not fake:
                        entry = [clip_id, recording, "-", "-", "-"]
                    elif la:  # text-to-speech has no source recording
                        entry = [clip_id, "-", speaker, "synthetic", "-"]
                    else:
                        entry = [clip_id, "-", speaker, "-", recording]
                    maps["vctk" if la else "vcc"].append(entry)

    audio = work / "audio"
    audio.mkdir(parents=True)
    for number, row in enumerate(trials):
        samples = np.random.default_rng(number).normal(0, 0.1, 16000)
        sf.write(str(audio / f"{row[1]}.flac"), samples, 16000, subtype="PCM_16", format="FLAC")
    metadata = work / "trial_metadata.txt"
    metadata.write_text("".join(" ".join(row) + "\n" for row in trials))
    header = ["ASVspoof_ID", "VCTK_ID", "TTS_VC_target_speaker", "TTS_text", "VC_source_VCTK_ID"]
    map_paths = []
    for name, entries in maps.items():
        path = work / f"source_map_{name}.tsv"
        path.write_text("".join("\t".join(row) + "\n" for row in [header, *entries]))
        map_paths.append(path)

    count = len(trials)
    by_pair: dict[tuple[str, str], int] = {}
    for row in trials:
        by_pair[(row[3], row[5])] = by_pair.get((row[3], row[5]), 0) + 1
    no_codec_la = [r for r in trials if r[3] == "asvspoof" and r[2] == "nocodec"]
    expected = {
        "metadata_rows": count,
        "clips": by_pair,
        "clips_without_recording": {("asvspoof", "spoof"): by_pair[("asvspoof", "spoof")]},
        "speakers": sum(len(v) for v in speakers.values()),
        "vcc_speakers": len(speakers["vcc2018"]) + len(speakers["vcc2020"]),
        "vcc_spoof_speakers": len(speakers["vcc2018"]) + len(speakers["vcc2020"]),
        "vcc_recordings": {"vcc2018": len(codecs), "vcc2020": len(codecs)},
        "la_no_codec_clips": {
            label: sum(r[5] == label for r in no_codec_la) for label in ("bonafide", "spoof")
        },
        "metadata_sha256": None,
        "source_map_sha256": None,
    }
    return {
        "metadata": metadata, "source_maps": map_paths, "audio": audio, "expected": expected,
    }


def build_synthetic(work: Path, la_manifest_dir: Path, reservation_record: Path) -> int:
    """The combined manifest of rehearsal 3. The command cannot build it: it pins the real
    release's counts and file hashes."""

    from voice_detector.df_manifest import build_df_manifest, load_df_settings
    from voice_detector.manifest import read_manifest_sqlite
    from voice_detector.reservation import read_frozen_record

    expected, layout, _ = load_df_settings(DF_MANIFEST_SETTINGS)
    settings = yaml.safe_load(DF_MANIFEST_SETTINGS.read_text(encoding="utf-8"))
    rows, _meta = read_manifest_sqlite(la_manifest_dir / "manifest.sqlite")
    la_speakers = sorted(
        {r["speaker_id"] for r in rows if r["official_split"] == "evaluation"}
    )[:4]
    if len(la_speakers) < 4:
        raise Refused("too_few_la_evaluation_speakers")
    made = synthetic_inputs(
        work, la_speakers, settings["codecs"], settings["vocoders"],
        (expected.bonafide_attack, expected.bonafide_vocoder),
    )
    record, _ = read_frozen_record(reservation_record)
    result = build_df_manifest(
        metadata_path=made["metadata"],
        source_maps=[(path, layout) for path in made["source_maps"]],
        audio_dirs=[made["audio"]],
        la_catalog=la_manifest_dir / "manifest.sqlite",
        la_manifest_hash=record["manifest_hash_after"],
        out_dir=work / "manifest",
        expected=dataclasses.replace(expected, **made["expected"]),
    )
    print(json.dumps({
        "clip_tags_sha256": result["clip_tags_sha256"],
        "manifest_hash": result["manifest_hash"],
    }))
    return 0


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    real = commands.add_parser("real-manifest", help="rehearsals 1 and 2")
    fake = commands.add_parser("synthetic", help="rehearsal 3")
    for command in (real, fake):
        command.add_argument("--root", type=Path, required=True, help="a new folder")
        command.add_argument(
            "--real-ledger", type=Path, required=True,
            help="the ledger folder of the real run, never written",
        )
        command.add_argument(
            "--source-artifacts", type=Path, required=True,
            help="folder with the five bundles; they are copied",
        )
        command.add_argument("--reservation", type=Path, required=True)
        command.add_argument("--expect-candidates", type=Path, required=True)
        command.add_argument("--report-workers", type=int, default=10)
    real.add_argument("--manifest-dir", type=Path, required=True, help="the real DF manifest")
    fake.add_argument("--la-manifest-dir", type=Path, required=True)
    fake.add_argument(
        "--real-manifest-result", type=Path, required=True,
        help=f"{RESULT_NAME} of a passed real-manifest rehearsal on this commit",
    )
    fake.add_argument("--workers", type=int, default=30, help="the workers step 8 will use")

    hidden = commands.add_parser("_label-report")
    hidden.add_argument("--manifest-dir", type=Path, required=True)
    hidden.add_argument("--freeze-record", type=Path, required=True)
    hidden.add_argument("--store", type=Path, required=True)
    hidden.add_argument("--out-dir", type=Path, required=True)
    decode = commands.add_parser("_decode-check")
    decode.add_argument("--manifest-dir", type=Path, required=True)
    decode.add_argument("--settings", type=Path, required=True)
    build = commands.add_parser("_build-synthetic")
    build.add_argument("--work-dir", type=Path, required=True)
    build.add_argument("--la-manifest-dir", type=Path, required=True)
    build.add_argument("--reservation", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        if argv[:1] == ["_stub-score"]:  # the rest belongs to eval-score
            return stub_score(argv[1:])
        args = build_parser().parse_args(argv)
        if args.command in ("real-manifest", "synthetic"):
            command = real_manifest if args.command == "real-manifest" else synthetic
            with stop_on_signals():
                return command(args)
        if args.command == "_label-report":
            return label_report(args)
        if args.command == "_decode-check":
            return decode_check(args.manifest_dir, args.settings)
        return build_synthetic(args.work_dir, args.la_manifest_dir, args.reservation)
    except Refused as exc:
        print(json.dumps({"status": "refused", "reason": exc.reason, "detail": exc.detail}))
        return 2


if __name__ == "__main__":
    sys.exit(main())
