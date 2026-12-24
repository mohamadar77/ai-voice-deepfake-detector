"""The bundle hash must not change: frozen records compare against it."""

from __future__ import annotations

from pathlib import Path

from voice_detector.hashing import hash_directory


def test_hash_directory_gives_a_known_digest(tmp_path: Path) -> None:
    """A change to the hashing scheme would refuse every frozen model bundle.

    The two names also tell path-component order (``a/c.txt`` first, as used)
    apart from plain string order (``a-b.txt`` first).
    """

    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "c.txt").write_bytes(b"two")
    (tmp_path / "a-b.txt").write_bytes(b"one")

    assert hash_directory(tmp_path) == (
        "418194f71d6dedda677005c938a3f6efeb938f7297d825f3518b349f3b265699"
    )
