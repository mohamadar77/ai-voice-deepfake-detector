"""Checks that scripts/docker_smoke.sh runs inside a container; each one can fail.

The script is piped to the container's Python (`python - <check> < this file`), so
it is not part of the image. Checks:

  read-only-root    the root filesystem is mounted read-only
  upload-retention  an upload larger than the multipart spool limit leaves no new
                    or changed file in the temporary folder

The second one is a smoke check of one successful request to the service whose
container runs it, and it looks only at the temporary folder. It does not replace the
retention tests in the test suite.
"""

from __future__ import annotations

import io
import os
import sys
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path

# Starlette keeps a multipart file part in memory up to this size and writes a
# larger one to the temporary folder.
SPOOL_LIMIT_BYTES = 1024 * 1024
SAMPLE_RATE_HZ = 16000
# 20 s of 32-bit float mono is about 1.2 MiB and inside the service's 30 s cap.
CLIP_SECONDS = 20
PREDICT_URL = "http://127.0.0.1:8000/predict"


def root_is_read_only(root: str = "/") -> bool:
    """Read the mount flag. A failed `touch` would not do: the service user cannot
    write to / even when the filesystem is writable."""
    return bool(os.statvfs(root).f_flag & os.ST_RDONLY)


# One file as seen at one moment: path, inode, size and modification time.
Entry = tuple[str, int, int, int]


def _entry(path: str, status: os.stat_result) -> Entry:
    return path, status.st_ino, status.st_size, status.st_mtime_ns


def temporary_files(tmp: str = "/tmp", proc: str = "/proc") -> set[Entry]:
    """Files under `tmp`, plus files in it that a process still holds open.

    An upload spool has no directory entry on Linux, so listing the folder never
    shows it; only the process that holds it open does. Each entry carries the
    file's state, so a file that was rewritten or appended to counts as changed.
    """
    found: set[Entry] = set()
    for folder, _, names in os.walk(tmp):
        for name in names:
            path = os.path.join(folder, name)
            try:
                found.add(_entry(path, os.lstat(path)))
            except FileNotFoundError:
                continue
    for handle in Path(proc).glob("[0-9]*/fd/*"):
        try:
            target = os.readlink(handle)
            if target.startswith(tmp.rstrip("/") + "/"):
                found.add(_entry(target, os.stat(handle)))
        except OSError:  # the process or descriptor went away, or is not ours
            continue
    return found


def require_server_files_readable(proc: str = "/proc") -> None:
    """Fail if the server's open files cannot be listed (it is process 1).

    The scan skips descriptors it may not read, so without this a server running
    as another user would pass unseen.
    """
    try:
        os.listdir(os.path.join(proc, "1", "fd"))
    except OSError as error:
        sys.exit(f"FAIL: cannot list the server's open files: {error}")


def large_clip() -> bytes:
    """A generated WAV tone that is larger than the spool limit."""
    import numpy as np
    import soundfile as sf

    t = np.arange(CLIP_SECONDS * SAMPLE_RATE_HZ) / SAMPLE_RATE_HZ
    noise = np.random.default_rng(0).standard_normal(t.size)
    audio = (0.3 * np.sin(2 * np.pi * 220 * t) + 0.02 * noise).astype("float32")
    buffer = io.BytesIO()
    sf.write(buffer, audio, SAMPLE_RATE_HZ, format="WAV", subtype="FLOAT")
    return buffer.getvalue()


def upload(clip: bytes, url: str = PREDICT_URL) -> None:
    """Send the clip to /predict; any answer but 200 raises."""
    boundary = "smoke"
    head = (
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="tone.wav"\r\n'
        "Content-Type: audio/wav\r\n\r\n"
    ).encode()
    request = urllib.request.Request(
        url,
        data=head + clip + f"\r\n--{boundary}--\r\n".encode(),
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        response.read()


def left_behind(
    action: Callable[[], None],
    snapshot: Callable[[], set[Entry]] = temporary_files,
    settle_seconds: float = 1.0,
    wait_seconds: float = 5.0,
) -> set[str]:
    """Run `action` and return the temporary files it created or changed for good.

    The first look comes `settle_seconds` after the action, so that work the request
    started has time to write. Anything found then has `wait_seconds` to disappear.
    """
    before = snapshot()
    action()
    time.sleep(settle_seconds)
    deadline = time.monotonic() + wait_seconds
    while True:
        new = snapshot() - before
        if not new or time.monotonic() >= deadline:
            return {path for path, *_ in new}
        time.sleep(0.2)


def check_read_only_root() -> None:
    if not root_is_read_only():
        sys.exit("FAIL: the root filesystem is writable")
    print("root filesystem is read-only")


def check_upload_retention() -> None:
    require_server_files_readable()
    clip = large_clip()
    if len(clip) <= SPOOL_LIMIT_BYTES:
        sys.exit(f"FAIL: the test clip is only {len(clip)} bytes, so it stays in memory")
    new = left_behind(lambda: upload(clip))
    if new:
        sys.exit(
            "FAIL: new or changed in the temporary folder after the upload: "
            + ", ".join(sorted(new))
        )
    print(f"uploaded {len(clip)} bytes; no new or changed file in this service's /tmp")


CHECKS = {"read-only-root": check_read_only_root, "upload-retention": check_upload_retention}


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in CHECKS:
        sys.exit(f"usage: python - {{{'|'.join(CHECKS)}}} < container_checks.py")
    CHECKS[sys.argv[1]]()
