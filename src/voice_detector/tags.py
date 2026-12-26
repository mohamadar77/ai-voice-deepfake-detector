"""Per-clip tags that report slices select on.

The prediction store does not record which dataset a clip came from (``source``
here), how it was coded or which recording it was made from. A combined manifest
that needs slices on those carries them in a second table of the same SQLite
catalog, so the manifest rows, their hash and the scoring path stay as they are.
``source_recording`` is the manifest's ``source_id``, repeated here so that the
tags hash covers it; speaker and attack are repeated for the same reason.

This module imports nothing from the project.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Mapping
from dataclasses import astuple, dataclass, fields
from pathlib import Path

TAGS_TABLE = "clip_tags"

# Tag fields a slice filter may name. Attacks are selected with ``attack_ids``.
FILTER_FIELDS = ("source", "codec", "vocoder")

_OPTIONAL_FIELDS = ("attack_id", "vocoder", "source_recording")


@dataclass(frozen=True)
class ClipTags:
    speaker_id: str
    attack_id: str | None
    source: str
    codec: str
    vocoder: str | None
    source_recording: str | None

    def __post_init__(self) -> None:
        """A missing value is ``None``, never an empty string or a ``-``.

        Such a placeholder would be one group to resample and one value to match.
        """

        for field in fields(self):
            value = getattr(self, field.name)
            if value is None and field.name in _OPTIONAL_FIELDS:
                continue
            if not isinstance(value, str) or value.strip() in ("", "-"):
                raise ValueError(f"clip tag {field.name} has no valid value: {value!r}")


_COLUMNS = ("clip_id", *(field.name for field in fields(ClipTags)))


def write_clip_tags(catalog: Path | str, tags: Mapping[str, ClipTags]) -> None:
    """Add the tag table to an existing catalog, replacing an earlier one."""

    catalog = Path(catalog)
    if not catalog.is_file():
        raise FileNotFoundError(f"manifest catalog not found: {catalog}")
    conn = sqlite3.connect(str(catalog))
    try:
        with conn:
            # sqlite3 would otherwise commit the DROP at once, so a failed write
            # would leave an empty table.
            conn.execute("BEGIN")
            conn.execute(f"DROP TABLE IF EXISTS {TAGS_TABLE}")
            conn.execute(
                f"CREATE TABLE {TAGS_TABLE} (clip_id TEXT PRIMARY KEY, speaker_id TEXT NOT NULL, "
                "attack_id TEXT, source TEXT NOT NULL, codec TEXT NOT NULL, vocoder TEXT, "
                "source_recording TEXT)"
            )
            conn.executemany(
                f"INSERT INTO {TAGS_TABLE} ({', '.join(_COLUMNS)}) "
                f"VALUES ({', '.join('?' for _ in _COLUMNS)})",
                ((clip_id, *astuple(tag)) for clip_id, tag in tags.items()),
            )
    finally:
        conn.close()


def has_clip_tags(catalog: Path | str) -> bool:
    """Whether a manifest catalog holds a tag table, with rows or without."""

    conn = sqlite3.connect(str(catalog))
    try:
        query = "SELECT 1 FROM sqlite_master WHERE type='table' AND name = ?"
        return conn.execute(query, (TAGS_TABLE,)).fetchone() is not None
    finally:
        conn.close()


def read_clip_tags(catalog: Path | str) -> dict[str, ClipTags]:
    """Read every clip's tags from a manifest catalog."""

    catalog = Path(catalog)
    if not catalog.is_file():
        raise FileNotFoundError(f"manifest catalog not found: {catalog}")
    conn = sqlite3.connect(str(catalog))
    try:
        tables = {
            name for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        if TAGS_TABLE not in tables:
            raise ValueError(f"{catalog.name} has no {TAGS_TABLE} table")
        rows = conn.execute(f"SELECT {', '.join(_COLUMNS)} FROM {TAGS_TABLE}").fetchall()
    finally:
        conn.close()
    return {clip_id: ClipTags(*values) for clip_id, *values in rows}


def clip_tags_sha256(tags: Mapping[str, ClipTags]) -> str:
    """Hash of every clip's tags, independent of the order they were read in."""

    digest = hashlib.sha256()
    for clip_id in sorted(tags):
        line = json.dumps([clip_id, *astuple(tags[clip_id])], separators=(",", ":"))
        digest.update(line.encode("utf-8") + b"\n")
    return digest.hexdigest()
