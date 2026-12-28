"""Functional test of scripts/setup_linux-vm.sh with stub tools (nothing is installed)."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "setup_linux-vm.sh"
PROTOCOLS = [
    f"ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.{name}.txt"
    for name in ("train.trn", "dev.trl", "eval.trl")
]
FOLDERS = [f"ASVspoof2019_LA_{split}/flac" for split in ("train", "dev", "eval")]
# The only real tools the script may reach; the rest of PATH is stubs.
REAL_TOOLS = ["bash", "dirname", "grep", "head"]

pytestmark = pytest.mark.skipif(
    any(shutil.which(tool) is None for tool in REAL_TOOLS),
    reason="needs bash and the basic shell tools",
)


def _stub(bin_dir: Path, name: str, body: str = "") -> None:
    path = bin_dir / name
    path.write_text(
        f'#!{shutil.which("bash")}\necho "{name} $*" >> "$CALLS"\n{body}\n'
    )
    path.chmod(0o755)


def _host(root: Path) -> tuple[Path, Path]:
    bin_dir = root / "bin"
    bin_dir.mkdir()
    for tool in REAL_TOOLS:
        os.symlink(shutil.which(tool), bin_dir / tool)
    _stub(bin_dir, "dnf")
    _stub(bin_dir, "uv")
    _stub(
        bin_dir,
        "ffmpeg",
        'case "$*" in *-encoders*) echo " A..... libopus" ;; *) echo "ffmpeg version 0" ;; esac',
    )
    la_root = root / "LA"
    # Empty files: the script checks names, not contents.
    for protocol in PROTOCOLS:
        (la_root / protocol).parent.mkdir(parents=True, exist_ok=True)
        (la_root / protocol).touch()
    for folder in FOLDERS:
        (la_root / folder).mkdir(parents=True)
        (la_root / folder / "clip.flac").touch()
    return bin_dir, la_root


def _run(tmp_path: Path, bin_dir: Path, la_root: Path | None, cwd: Path | None = None):
    calls = tmp_path / "calls"
    calls.write_text("")
    env = {"PATH": str(bin_dir), "CALLS": str(calls)}
    if la_root is not None:
        env["VOICE_DETECTOR_LA_ROOT"] = str(la_root)
    result = subprocess.run(
        [shutil.which("bash"), str(SCRIPT)], env=env,
        capture_output=True, text=True, check=False, cwd=cwd,
    )
    return result, calls.read_text()


def _assert_stopped(result, calls: str, message: str) -> None:
    assert result.returncode != 0
    assert message in result.stderr
    assert "Setup complete" not in result.stdout
    assert "uv sync" not in calls


def test_complete_host_succeeds(tmp_path: Path) -> None:
    bin_dir, la_root = _host(tmp_path)
    result, calls = _run(tmp_path, bin_dir, la_root)
    assert result.returncode == 0, result.stderr
    assert "dnf install -y ffmpeg libsndfile" in calls
    assert "uv sync --frozen --all-groups" in calls
    assert "Setup complete" in result.stdout


def test_stops_without_la_root(tmp_path: Path) -> None:
    bin_dir, _ = _host(tmp_path)
    result, calls = _run(tmp_path, bin_dir, None)
    _assert_stopped(result, calls, "VOICE_DETECTOR_LA_ROOT is not set")
    assert "dnf" not in calls


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_stops_on_a_missing_protocol_file(tmp_path: Path, protocol: str) -> None:
    bin_dir, la_root = _host(tmp_path)
    (la_root / protocol).unlink()
    result, calls = _run(tmp_path, bin_dir, la_root)
    _assert_stopped(result, calls, f"{protocol} not found")
    assert "dnf" not in calls


@pytest.mark.parametrize("folder", FOLDERS)
def test_stops_on_a_folder_without_audio(tmp_path: Path, folder: str) -> None:
    bin_dir, la_root = _host(tmp_path)
    (la_root / folder / "clip.flac").unlink()
    result, calls = _run(tmp_path, bin_dir, la_root)
    _assert_stopped(result, calls, f"no .flac files in {la_root / folder}")
    assert "dnf" not in calls


def test_relative_root_is_read_from_the_repository(tmp_path: Path) -> None:
    bin_dir, la_root = _host(tmp_path)
    repo = SCRIPT.parents[1]
    result, calls = _run(tmp_path, bin_dir, Path("LA"), cwd=tmp_path)
    _assert_stopped(result, calls, f"relative paths start at {repo}")
    relative = Path(os.path.relpath(la_root.resolve(), repo))
    result, _ = _run(tmp_path, bin_dir, relative, cwd=tmp_path)
    assert result.returncode == 0, result.stderr


def test_stops_without_uv(tmp_path: Path) -> None:
    bin_dir, la_root = _host(tmp_path)
    (bin_dir / "uv").unlink()
    result, calls = _run(tmp_path, bin_dir, la_root)
    _assert_stopped(result, calls, "uv not found")
    assert "dnf" not in calls


def test_stops_without_ffmpeg(tmp_path: Path) -> None:
    bin_dir, la_root = _host(tmp_path)
    (bin_dir / "ffmpeg").unlink()
    result, calls = _run(tmp_path, bin_dir, la_root)
    _assert_stopped(result, calls, "ffmpeg not found")


def test_stops_without_libopus(tmp_path: Path) -> None:
    bin_dir, la_root = _host(tmp_path)
    _stub(bin_dir, "ffmpeg", 'echo "ffmpeg version 0"')
    result, calls = _run(tmp_path, bin_dir, la_root)
    _assert_stopped(result, calls, "no libopus encoder")


def test_stops_when_ffmpeg_does_not_start(tmp_path: Path) -> None:
    bin_dir, la_root = _host(tmp_path)
    _stub(bin_dir, "ffmpeg", 'echo "cannot load shared library" >&2; exit 127')
    result, calls = _run(tmp_path, bin_dir, la_root)
    _assert_stopped(result, calls, "does not start")
    assert "cannot load shared library" in result.stderr


@pytest.mark.parametrize("tool", ["dnf", "uv"])
def test_a_failing_step_is_not_reported_as_complete(tmp_path: Path, tool: str) -> None:
    bin_dir, la_root = _host(tmp_path)
    _stub(bin_dir, tool, "exit 1")
    result, calls = _run(tmp_path, bin_dir, la_root)
    assert result.returncode != 0
    assert f"{tool} " in calls
    assert "Setup complete" not in result.stdout


def test_uses_apt_get_without_dnf(tmp_path: Path) -> None:
    bin_dir, la_root = _host(tmp_path)
    (bin_dir / "dnf").unlink()
    _stub(bin_dir, "apt-get")
    result, calls = _run(tmp_path, bin_dir, la_root)
    assert result.returncode == 0, result.stderr
    assert "apt-get install -y ffmpeg libsndfile1" in calls


def test_warns_without_a_package_manager(tmp_path: Path) -> None:
    bin_dir, la_root = _host(tmp_path)
    (bin_dir / "dnf").unlink()
    result, _ = _run(tmp_path, bin_dir, la_root)
    assert result.returncode == 0, result.stderr
    assert "unknown package manager" in result.stdout


# --- Optional download (VOICE_DETECTOR_DOWNLOAD_LA=1) ---------------------------

LA_ZIP_SHA256 = "208a7e4e3913f8c75ae1afd19bf32a5b29ae68435e9e30e23e5e98b6a155e4ec"
# The download step also moves files, so these real tools join the stubs.
DOWNLOAD_TOOLS = ["mkdir", "mv", "rm", "cut"]

# Unpacks the layout of the real LA.zip (a top-level LA folder) into the -d folder.
_UNZIP_BODY = """
dest="${@: -1}"
for p in train.trn dev.trl eval.trl; do
  mkdir -p "$dest/LA/ASVspoof2019_LA_cm_protocols"
  : > "$dest/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.$p.txt"
done
for s in train dev eval; do
  mkdir -p "$dest/LA/ASVspoof2019_LA_$s/flac"
  : > "$dest/LA/ASVspoof2019_LA_$s/flac/clip.flac"
done
"""


def _download_host(root: Path, digest: str = LA_ZIP_SHA256) -> tuple[Path, Path]:
    bin_dir, _ = _host(root)
    for tool in DOWNLOAD_TOOLS:
        os.symlink(shutil.which(tool), bin_dir / tool)
    _stub(bin_dir, "curl", 'while [ $# -gt 0 ]; do [ "$1" = -o ] && : > "$2"; shift; done')
    _stub(bin_dir, "sha256sum", f'echo "{digest}  $1"')
    _stub(bin_dir, "unzip", _UNZIP_BODY)
    return bin_dir, root / "new" / "LA"


def _run_download(tmp_path: Path, bin_dir: Path, la_root: Path):
    calls = tmp_path / "calls"
    calls.write_text("")
    env = {
        "PATH": str(bin_dir),
        "CALLS": str(calls),
        "VOICE_DETECTOR_LA_ROOT": str(la_root),
        "VOICE_DETECTOR_DOWNLOAD_LA": "1",
    }
    result = subprocess.run(
        [shutil.which("bash"), str(SCRIPT)], env=env,
        capture_output=True, text=True, check=False,
    )
    return result, calls.read_text()


@pytest.mark.skipif(
    any(shutil.which(tool) is None for tool in DOWNLOAD_TOOLS),
    reason="needs the basic file tools",
)
class TestDownload:
    def test_downloads_checks_and_unpacks(self, tmp_path: Path) -> None:
        bin_dir, la_root = _download_host(tmp_path)
        result, calls = _run_download(tmp_path, bin_dir, la_root)
        assert result.returncode == 0, result.stderr
        assert "datashare.ed.ac.uk/bitstream/handle/10283/3336/LA.zip" in calls
        assert "-C -" in calls
        assert (la_root / PROTOCOLS[0]).is_file()
        assert (la_root / FOLDERS[0] / "clip.flac").is_file()
        assert (la_root.parent / "LA.zip").is_file()
        assert "Setup complete" in result.stdout

    def test_wrong_checksum_stops_before_unpacking(self, tmp_path: Path) -> None:
        bin_dir, la_root = _download_host(tmp_path, digest="0" * 64)
        result, calls = _run_download(tmp_path, bin_dir, la_root)
        _assert_stopped(result, calls, "does not match the SHA-256")
        assert "unzip" not in calls

    def test_stops_without_unzip(self, tmp_path: Path) -> None:
        bin_dir, la_root = _download_host(tmp_path)
        (bin_dir / "unzip").unlink()
        result, calls = _run_download(tmp_path, bin_dir, la_root)
        _assert_stopped(result, calls, "needs: unzip")
        assert "curl" not in calls

    def test_refuses_a_folder_that_holds_the_dataset(self, tmp_path: Path) -> None:
        bin_dir, la_root = _download_host(tmp_path)
        (la_root / "ASVspoof2019_LA_cm_protocols").mkdir(parents=True)
        result, calls = _run_download(tmp_path, bin_dir, la_root)
        _assert_stopped(result, calls, "already holds the dataset")
        assert "curl" not in calls


def test_nothing_is_downloaded_without_the_flag(tmp_path: Path) -> None:
    bin_dir, la_root = _host(tmp_path)
    _stub(bin_dir, "curl")
    result, calls = _run(tmp_path, bin_dir, la_root)
    assert result.returncode == 0, result.stderr
    assert "curl" not in calls
