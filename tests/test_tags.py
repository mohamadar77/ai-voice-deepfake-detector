"""Tests for the clip tags that report slices select on."""

from __future__ import annotations

import dataclasses
import sqlite3
from pathlib import Path

import pytest

from voice_detector.tags import ClipTags, clip_tags_sha256, read_clip_tags, write_clip_tags


def _tags() -> dict[str, ClipTags]:
    return {
        "DF_1": ClipTags("spk_a", None, "vcc2018", "nocodec", None, "rec_1"),
        "DF_2": ClipTags("spk_b", "A07", "asvspoof", "mp3_low", "traditional", None),
    }


def _catalog(tmp_path: Path) -> Path:
    path = tmp_path / "manifest.sqlite"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE clips (clip_id TEXT)")
    conn.commit()
    conn.close()
    return path


def test_tags_round_trip_through_the_catalog(tmp_path: Path):
    path = _catalog(tmp_path)
    write_clip_tags(path, {"old": _tags()["DF_1"]})
    write_clip_tags(path, _tags())

    assert read_clip_tags(path) == _tags()


def test_a_catalog_without_tags_is_refused(tmp_path: Path):
    with pytest.raises(ValueError, match="clip_tags"):
        read_clip_tags(_catalog(tmp_path))
    with pytest.raises(FileNotFoundError):
        read_clip_tags(tmp_path / "missing.sqlite")
    with pytest.raises(FileNotFoundError):
        write_clip_tags(tmp_path / "missing.sqlite", _tags())


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("speaker_id", None),
        ("source", ""),
        ("codec", "-"),
        ("source_recording", "-"),
        ("source_recording", "  "),
        ("vocoder", ""),
        ("attack_id", 7),
    ],
)
def test_a_placeholder_is_not_a_tag_value(field: str, value: object):
    with pytest.raises(ValueError, match=field):
        dataclasses.replace(_tags()["DF_1"], **{field: value})


def test_a_failed_write_keeps_the_earlier_tags(tmp_path: Path):
    path = _catalog(tmp_path)
    write_clip_tags(path, _tags())

    with pytest.raises(TypeError):
        write_clip_tags(path, {"DF_9": _tags()["DF_1"], "DF_10": "not tags"})

    assert read_clip_tags(path) == _tags()


def test_the_table_refuses_a_row_without_a_speaker(tmp_path: Path):
    path = _catalog(tmp_path)
    write_clip_tags(path, _tags())
    conn = sqlite3.connect(path)
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO clip_tags (clip_id, source, codec) VALUES ('x', 'a', 'b')")
    conn.close()


def test_hash_ignores_order_and_covers_every_field():
    tags = _tags()
    expected = clip_tags_sha256(tags)
    assert clip_tags_sha256(dict(reversed(list(tags.items())))) == expected

    for field in dataclasses.fields(ClipTags):
        changed = {**tags, "DF_1": dataclasses.replace(tags["DF_1"], **{field.name: "other"})}
        assert clip_tags_sha256(changed) != expected, field.name
    # A missing value and the text "None" are different tags.
    text_none = {**tags, "DF_1": dataclasses.replace(tags["DF_1"], attack_id="None")}
    assert clip_tags_sha256(text_none) != expected
    renamed = {"DF_3": tags["DF_1"], "DF_2": tags["DF_2"]}
    assert clip_tags_sha256(renamed) != expected
