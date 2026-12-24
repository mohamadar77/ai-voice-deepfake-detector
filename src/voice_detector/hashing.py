"""Model bundle hashing and folder checks shared by training, evaluation and serving.

A leaf module with no project imports, so the serving process can verify a model
bundle without importing the training, evaluation or metrics code.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path


def is_occupied(path: Path) -> bool:
    """True when a new bundle cannot be published at ``path``.

    Only a missing path or an empty folder can take one; a mount point cannot be
    renamed over, even when it is empty.
    """

    path = Path(path)
    if not path.exists():
        return False
    return not path.is_dir() or os.path.ismount(path) or any(path.iterdir())


def hash_file(path: Path) -> str:
    """SHA-256 over one file's bytes."""

    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hash_directory(directory: Path) -> str:
    """SHA-256 over every file's relative path and bytes, in sorted order."""

    digest = hashlib.sha256()
    for path in sorted(Path(directory).rglob("*")):
        if path.is_file():
            digest.update(path.relative_to(directory).as_posix().encode("utf-8"))
            digest.update(b"|")
            with open(path, "rb") as fh:
                for chunk in iter(lambda: fh.read(65536), b""):
                    digest.update(chunk)
            digest.update(b"\n")
    return digest.hexdigest()
