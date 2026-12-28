"""The container smoke checks must be able to fail: no Docker or network needed."""

from __future__ import annotations

import importlib.util
import io
import os
import runpy
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import soundfile as sf
import yaml
from starlette.formparsers import MultiPartParser

REPO = Path(__file__).resolve().parents[1]

_spec = importlib.util.spec_from_file_location(
    "container_checks", REPO / "scripts" / "container_checks.py"
)
checks = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(checks)


def _mounted(monkeypatch: pytest.MonkeyPatch, flags: int) -> None:
    monkeypatch.setattr(os, "statvfs", lambda _root: SimpleNamespace(f_flag=flags))


def test_a_writable_root_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    _mounted(monkeypatch, 0)
    with pytest.raises(SystemExit, match="root filesystem is writable"):
        checks.check_read_only_root()


def test_a_read_only_root_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    _mounted(monkeypatch, os.ST_RDONLY)
    checks.check_read_only_root()


@pytest.fixture
def folders(tmp_path: Path) -> tuple[Path, Path]:
    """A temporary folder and a stand-in for /proc with one process."""
    base = Path(os.path.realpath(tmp_path))
    tmp, proc = base / "tmp", base / "proc"
    tmp.mkdir()
    (proc / "1" / "fd").mkdir(parents=True)
    return tmp, proc


def _open_handle(proc: Path, number: int, target: str) -> Path:
    handle = proc / "1" / "fd" / str(number)
    handle.symlink_to(target)
    return handle


def _left(folders: tuple[Path, Path], action, wait_seconds: float = 0.0) -> set[str]:
    tmp, proc = folders
    return checks.left_behind(
        action,
        lambda: checks.temporary_files(str(tmp), str(proc)),
        settle_seconds=0.0,
        wait_seconds=wait_seconds,
    )


def test_a_new_file_in_a_subfolder_is_reported(folders: tuple[Path, Path]) -> None:
    tmp, _ = folders
    (tmp / "cache").mkdir()
    (tmp / "cache" / "old").write_bytes(b"x")
    new = tmp / "cache" / "upload.wav"
    assert _left(folders, lambda: new.write_bytes(b"x")) == {str(new)}


@pytest.mark.parametrize("mode", ["wb", "ab"], ids=["overwritten", "appended"])
def test_a_change_to_a_file_that_was_already_there_is_reported(
    folders: tuple[Path, Path], mode: str
) -> None:
    tmp, _ = folders
    kept = tmp / "last_upload.wav"
    kept.write_bytes(b"warm-up")
    os.utime(kept, ns=(0, 0))

    def change() -> None:
        with kept.open(mode) as handle:
            handle.write(b"upload!")

    assert _left(folders, change) == {str(kept)}


def test_a_file_written_shortly_after_the_action_is_reported(
    folders: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    tmp, proc = folders
    late = tmp / "late.wav"
    # The settle pause stands for the time in which a background task writes.
    monkeypatch.setattr(checks.time, "sleep", lambda _seconds: late.write_bytes(b"x"))
    found = checks.left_behind(
        lambda: None,
        lambda: checks.temporary_files(str(tmp), str(proc)),
        settle_seconds=1.0,
        wait_seconds=0.0,
    )
    assert found == {str(late)}


def test_a_file_removed_again_is_not_reported(folders: tuple[Path, Path]) -> None:
    tmp, _ = folders

    def write_and_remove() -> None:
        (tmp / "upload.wav").write_bytes(b"x")
        (tmp / "upload.wav").unlink()

    assert _left(folders, write_and_remove) == set()


def test_a_held_open_spool_without_a_file_name_is_reported(
    folders: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    tmp, proc = folders
    spool = f"{tmp}/#4711 (deleted)"

    def hold() -> None:
        Path(spool).write_bytes(b"x")
        _open_handle(proc, 7, spool)

    # The walk alone would also see the stand-in file, so it is left out here.
    monkeypatch.setattr(checks.os, "walk", lambda _tmp: [])
    assert _left(folders, hold) == {spool}


def test_handles_outside_the_temporary_folder_are_ignored(folders: tuple[Path, Path]) -> None:
    tmp, proc = folders

    def open_elsewhere() -> None:
        _open_handle(proc, 7, f"{tmp}-other/file")
        _open_handle(proc, 8, "socket:[123]")

    assert _left(folders, open_elsewhere) == set()


def test_a_spool_closed_within_the_wait_is_not_reported(
    folders: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    tmp, proc = folders
    spool = tmp / "spool"
    handles: list[Path] = []
    pauses: list[float] = []

    def hold() -> None:
        spool.write_bytes(b"x")
        handles.append(_open_handle(proc, 7, str(spool)))

    def sleep(seconds: float) -> None:
        pauses.append(seconds)
        if len(pauses) == 2:  # the first pause is the settle time
            handles[0].unlink()
            spool.unlink()

    monkeypatch.setattr(checks.time, "sleep", sleep)
    assert _left(folders, hold, wait_seconds=60.0) == set()
    assert len(pauses) == 2


def test_an_unreadable_server_fails(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="cannot list the server's open files"):
        checks.require_server_files_readable(str(tmp_path))
    (tmp_path / "1" / "fd").mkdir(parents=True)
    checks.require_server_files_readable(str(tmp_path))


@pytest.fixture
def readable_server(monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    asked: list[bool] = []
    monkeypatch.setattr(checks, "require_server_files_readable", lambda: asked.append(True))
    return asked


def test_the_retention_check_uploads_a_clip_that_reaches_the_disk(
    monkeypatch: pytest.MonkeyPatch, readable_server: list[bool]
) -> None:
    sent: list[int] = []
    monkeypatch.setattr(checks, "upload", lambda clip: sent.append(len(clip)))

    def run_action(action) -> set[str]:
        action()
        return set()

    monkeypatch.setattr(checks, "left_behind", run_action)
    checks.check_upload_retention()
    assert readable_server == [True]
    assert len(sent) == 1 and sent[0] > checks.SPOOL_LIMIT_BYTES


def test_the_retention_check_fails_on_a_leftover(
    monkeypatch: pytest.MonkeyPatch, readable_server: list[bool]
) -> None:
    monkeypatch.setattr(checks, "large_clip", lambda: bytes(checks.SPOOL_LIMIT_BYTES + 1))
    monkeypatch.setattr(checks, "left_behind", lambda _action: {"/tmp/leftover"})
    with pytest.raises(SystemExit, match="/tmp/leftover"):
        checks.check_upload_retention()


def test_the_retention_check_refuses_a_clip_that_stays_in_memory(
    monkeypatch: pytest.MonkeyPatch, readable_server: list[bool]
) -> None:
    monkeypatch.setattr(checks, "large_clip", lambda: bytes(checks.SPOOL_LIMIT_BYTES))
    with pytest.raises(SystemExit, match="stays in memory"):
        checks.check_upload_retention()


@pytest.mark.skipif(not Path("/proc/self/fd").is_dir(), reason="needs Linux /proc")
def test_a_real_spool_is_seen_only_while_it_is_open(tmp_path: Path) -> None:
    tmp = os.path.realpath(tmp_path)
    with tempfile.SpooledTemporaryFile(max_size=4, dir=tmp) as spool:
        spool.write(b"more than four bytes")
        assert os.listdir(tmp) == []
        (held,) = checks.temporary_files(tmp)
        assert held[0].startswith(tmp + "/") and held[2] == len(b"more than four bytes")
    assert checks.temporary_files(tmp) == set()


def test_the_spool_limit_is_the_one_the_server_uses() -> None:
    assert MultiPartParser.spool_max_size == checks.SPOOL_LIMIT_BYTES


def test_the_large_clip_is_over_the_spool_limit_and_within_the_service_limits() -> None:
    serving = yaml.safe_load((REPO / "configs" / "serving.yaml").read_text(encoding="utf-8"))
    limits = serving["input"]
    clip = checks.large_clip()
    info = sf.info(io.BytesIO(clip))
    assert checks.SPOOL_LIMIT_BYTES < len(clip) <= limits["max_upload_bytes"]
    assert limits["min_duration_seconds"] <= info.duration <= limits["max_duration_seconds"]
    assert info.format in limits["accepted_formats"]
    assert info.subtype in limits["accepted_encodings"]


def test_running_the_check_file_runs_the_named_check(monkeypatch: pytest.MonkeyPatch) -> None:
    script = str(REPO / "scripts" / "container_checks.py")
    _mounted(monkeypatch, 0)
    monkeypatch.setattr(sys, "argv", ["-", "read-only-root"])
    with pytest.raises(SystemExit, match="root filesystem is writable"):
        runpy.run_path(script, run_name="__main__")
    monkeypatch.setattr(sys, "argv", ["-", "no-such-check"])
    with pytest.raises(SystemExit, match="usage"):
        runpy.run_path(script, run_name="__main__")


# Stands in for `docker`: logs each `compose exec` as "<service> <check>" and fails
# the one named in STUB_FAIL. The tone-scoring step has no check name.
DOCKER_STUB = """#!/usr/bin/env bash
if [[ "$1 $2" == "compose exec" ]]; then
  cat >/dev/null
  call="$4 ${7:-score}"
  echo "$call" >> "$STUB_LOG"
  [[ "$call" == "${STUB_FAIL:-}" ]] && exit 1
fi
exit 0
"""
CHECK_CALLS = ["api read-only-root", "ui read-only-root", "api upload-retention"]


def _run_smoke(tmp_path: Path, fail: str = "") -> tuple[subprocess.CompletedProcess, list[str]]:
    """Run the real smoke script with stand-ins for docker and curl."""
    stubs = tmp_path / "bin"
    stubs.mkdir()
    for name, body in (("docker", DOCKER_STUB), ("curl", "#!/usr/bin/env bash\necho '{}'\n")):
        (stubs / name).write_text(body, encoding="utf-8")
        (stubs / name).chmod(0o755)
    log = tmp_path / "calls"
    env = {
        "PATH": f"{stubs}{os.pathsep}{os.environ['PATH']}",
        "VOICE_DETECTOR_BUNDLE_DIR": str(tmp_path),
        "STUB_LOG": str(log),
        "STUB_FAIL": fail,
    }
    result = subprocess.run(
        ["bash", "scripts/docker_smoke.sh"],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    return result, log.read_text(encoding="utf-8").splitlines()


def test_the_smoke_script_runs_every_check(tmp_path: Path) -> None:
    result, calls = _run_smoke(tmp_path)
    assert result.returncode == 0, result.stderr
    assert "SMOKE OK" in result.stdout
    assert [call for call in calls if not call.endswith(" score")] == CHECK_CALLS
    assert {call.split()[1] for call in CHECK_CALLS} == set(checks.CHECKS)


@pytest.mark.parametrize("failing", CHECK_CALLS)
def test_a_failing_check_stops_the_smoke_script(tmp_path: Path, failing: str) -> None:
    result, calls = _run_smoke(tmp_path, fail=failing)
    assert result.returncode != 0
    assert "SMOKE OK" not in result.stdout
    assert calls[-1] == failing
