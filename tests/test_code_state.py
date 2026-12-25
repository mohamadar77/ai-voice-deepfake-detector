"""The code and library state that evaluation stores pin."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from voice_detector import manifest as manifest_module
from voice_detector.manifest import code_state, tracked_files_clean
from voice_detector.runtime import scoring_library_versions


def _git(folder: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(folder), "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
        check=True,
        capture_output=True,
    )


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    folder = tmp_path / "repo"
    (folder / "src").mkdir(parents=True)
    (folder / "src" / "a.py").write_text("a = 1\n", encoding="utf-8")
    (folder / "b c.txt").write_text("x\n", encoding="utf-8")
    _git(folder, "init", "-q")
    _git(folder, "add", ".")
    _git(folder, "commit", "-q", "-m", "one")
    return folder


def test_a_clean_repository_has_a_commit_and_no_changes(repo: Path):
    state = code_state(repo / "src")

    assert len(state.commit) == 40
    assert state.changed == ()
    assert Path(state.root).resolve() == repo.resolve()
    assert tracked_files_clean(repo) is True


def test_changed_and_renamed_files_are_named_from_the_root(repo: Path):
    (repo / "src" / "a.py").write_text("a = 2\n", encoding="utf-8")
    _git(repo, "mv", "b c.txt", "d e.txt")
    (repo / "untracked.txt").write_text("new\n", encoding="utf-8")

    state = code_state(repo / "src")

    assert sorted(state.changed) == ["d e.txt", "src/a.py"]
    assert tracked_files_clean(repo) is False


def test_outside_a_repository_nothing_is_claimed(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    state = code_state(tmp_path)

    assert (state.commit, state.changed, state.root) == ("unknown", None, None)
    assert tracked_files_clean(tmp_path) is None


def test_the_default_is_the_repository_of_the_package(tmp_path: Path, monkeypatch):
    expected = code_state()
    monkeypatch.chdir(tmp_path)

    assert code_state() == expected


def test_scoring_versions_name_every_library_that_can_move_a_score():
    versions = scoring_library_versions()

    assert set(versions) == {
        "numpy", "scipy", "soxr", "soundfile", "librosa", "numba", "scikit-learn",
        "joblib", "torch", "torchaudio",
    }
    assert scoring_library_versions(ffmpeg="ffmpeg 7")["ffmpeg"] == "ffmpeg 7"


def test_an_installed_copy_inside_a_checkout_is_not_the_checkout(repo: Path, monkeypatch):
    """A non-editable install under ``.venv`` runs files that git does not track."""

    installed = repo / ".venv" / "voice_detector"
    installed.mkdir(parents=True)
    (installed / "manifest.py").write_text("", encoding="utf-8")
    monkeypatch.setattr(manifest_module, "__file__", str(installed / "manifest.py"))

    assert code_state() == manifest_module.CodeState("unknown", None, None)

    monkeypatch.setattr(manifest_module, "__file__", str(repo / "src" / "a.py"))
    assert len(code_state().commit) == 40
