"""The configured serving limits fit together: every admitted upload can spool (#144).

Starlette spools a file part over 1 MiB to ``/tmp`` while the form is read, before the
scoring queue, so up to ``server.limit_concurrency`` uploads can be on disk at once. The
API's tmpfs must hold all of them plus the caches the image keeps there (``HOME``,
``MPLCONFIGDIR`` and ``NUMBA_CACHE_DIR`` in the Dockerfile).
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

from voice_detector.serving.settings import load_serving_settings

REPO = Path(__file__).resolve().parents[1]
# Room for the caches under /tmp; anything that writes more there must raise this.
CACHE_RESERVE_BYTES = 32 * 1024 * 1024
# Docker reads tmpfs sizes in binary units (RAMInBytes).
_UNITS = {"": 1, "b": 1, "k": 1024, "m": 1024**2, "g": 1024**3}


def tmpfs_bytes(entry: str) -> int:
    """The ``size=`` of a compose tmpfs entry such as ``/tmp:size=384m,mode=1777``."""

    _, _, options = entry.partition(":")
    for option in options.split(","):
        key, _, value = option.partition("=")
        if key == "size":
            match = re.fullmatch(r"(\d+)([bkmg]?)", value.strip().lower())
            if match is None:
                raise ValueError(f"unreadable tmpfs size: {value!r}")
            return int(match.group(1)) * _UNITS[match.group(2)]
    raise ValueError(f"tmpfs entry has no size: {entry!r}")


def _api_tmp_bytes() -> int:
    compose = yaml.safe_load((REPO / "compose.yaml").read_text(encoding="utf-8"))
    entries = [e for e in compose["services"]["api"]["tmpfs"] if e.split(":")[0] == "/tmp"]
    assert len(entries) == 1
    return tmpfs_bytes(entries[0])


def test_the_api_tmpfs_holds_every_upload_that_can_spool_at_once():
    settings = load_serving_settings(REPO / "configs" / "serving.yaml")
    per_upload = settings.input.max_upload_bytes + settings.input.multipart_overhead_bytes
    needed = settings.server.limit_concurrency * per_upload + CACHE_RESERVE_BYTES
    assert needed <= _api_tmp_bytes()


@pytest.mark.parametrize(
    ("entry", "expected"),
    [
        ("/tmp:size=384m,mode=1777", 384 * 1024**2),
        ("/tmp:mode=1777,size=1g", 1024**3),
        ("/tmp:size=512k", 512 * 1024),
        ("/tmp:size=1000", 1000),
    ],
)
def test_tmpfs_sizes_are_read_in_binary_units(entry: str, expected: int):
    assert tmpfs_bytes(entry) == expected


def test_a_tmpfs_entry_without_a_size_is_refused():
    with pytest.raises(ValueError):
        tmpfs_bytes("/tmp:mode=1777")
