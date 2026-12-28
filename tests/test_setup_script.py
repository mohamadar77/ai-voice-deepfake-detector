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
    assert "dnf install -y libsndfile tmux curl" in calls
    assert "dnf install -y ffmpeg\n" in calls
    assert "ffmpeg-free" not in calls
    assert "install.sh" not in calls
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


def test_stops_without_uv_and_curl(tmp_path: Path) -> None:
    bin_dir, la_root = _host(tmp_path)
    (bin_dir / "uv").unlink()
    result, calls = _run(tmp_path, bin_dir, la_root)
    _assert_stopped(result, calls, "uv not found, and curl is missing")
    assert "dnf install -y libsndfile tmux curl" in calls


def _uv_installer(bin_dir: Path, uv_dir: Path, body: str = "") -> None:
    """Stub curl and sh: the "installer" puts a uv stub in UV_UNMANAGED_INSTALL."""
    os.symlink(shutil.which("chmod"), bin_dir / "chmod")
    _stub(bin_dir, "curl")
    _stub(
        bin_dir,
        "sh",
        'echo "installer UV_UNMANAGED_INSTALL=$UV_UNMANAGED_INSTALL" >> "$CALLS"\n'
        + body
        + f'\nprintf \'#!{shutil.which("bash")}\\necho "uv $*" >> "$CALLS"\\n\' '
        '> "$UV_UNMANAGED_INSTALL/uv"\nchmod +x "$UV_UNMANAGED_INSTALL/uv"',
    )
    uv_dir.mkdir()


def _run_uv_install(tmp_path: Path, bin_dir: Path, la_root: Path, uv_dir: Path):
    calls = tmp_path / "calls"
    calls.write_text("")
    env = {
        "PATH": str(bin_dir),
        "CALLS": str(calls),
        "VOICE_DETECTOR_LA_ROOT": str(la_root),
        "VOICE_DETECTOR_UV_DIR": str(uv_dir),
    }
    result = subprocess.run(
        [shutil.which("bash"), str(SCRIPT)], env=env,
        capture_output=True, text=True, check=False,
    )
    return result, calls.read_text()


@pytest.mark.skipif(shutil.which("chmod") is None, reason="needs chmod")
def test_installs_the_pinned_uv_when_missing(tmp_path: Path) -> None:
    bin_dir, la_root = _host(tmp_path)
    (bin_dir / "uv").unlink()
    uv_dir = tmp_path / "uv-bin"
    _uv_installer(bin_dir, uv_dir)
    result, calls = _run_uv_install(tmp_path, bin_dir, la_root, uv_dir)
    assert result.returncode == 0, result.stderr
    assert "curl -LsSf https://astral.sh/uv/0.13.0/install.sh" in calls
    assert f"installer UV_UNMANAGED_INSTALL={uv_dir}" in calls
    assert "uv sync --frozen --all-groups" in calls
    assert "Setup complete" in result.stdout


@pytest.mark.skipif(shutil.which("chmod") is None, reason="needs chmod")
def test_a_failed_uv_install_stops(tmp_path: Path) -> None:
    bin_dir, la_root = _host(tmp_path)
    (bin_dir / "uv").unlink()
    uv_dir = tmp_path / "uv-bin"
    _uv_installer(bin_dir, uv_dir, body="exit 1")
    result, calls = _run_uv_install(tmp_path, bin_dir, la_root, uv_dir)
    _assert_stopped(result, calls, "uv install failed")


def test_falls_back_to_ffmpeg_free(tmp_path: Path) -> None:
    bin_dir, la_root = _host(tmp_path)
    _stub(bin_dir, "dnf", '[ "${@: -1}" = ffmpeg ] && exit 1; exit 0')
    result, calls = _run(tmp_path, bin_dir, la_root)
    assert result.returncode == 0, result.stderr
    assert "dnf install -y ffmpeg-free" in calls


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
    assert "apt-get install -y ffmpeg libsndfile1 tmux curl" in calls


def test_warns_without_a_package_manager(tmp_path: Path) -> None:
    bin_dir, la_root = _host(tmp_path)
    (bin_dir / "dnf").unlink()
    result, _ = _run(tmp_path, bin_dir, la_root)
    assert result.returncode == 0, result.stderr
    assert "unknown package manager" in result.stdout


# --- Optional download (VOICE_DETECTOR_DOWNLOAD_LA=1) ---------------------------

LA_ZIP_SHA256 = "208a7e4e3913f8c75ae1afd19bf32a5b29ae68435e9e30e23e5e98b6a155e4ec"
LA_ZIP_BYTES = 7_640_952_520
# The download step also moves files, so these real tools join the stubs.
DOWNLOAD_TOOLS = ["mkdir", "mv", "rm", "rmdir", "cut", "wc", "ls"]

# Unpacks the layout of the real LA.zip (a top-level LA folder) into the -d folder.
_UNZIP_BODY = """
dest="${@: -1}"
top="$dest/LA"
[ -n "${FLAT_ZIP:-}" ] && top="$dest"
for p in train.trn dev.trl eval.trl; do
  mkdir -p "$top/ASVspoof2019_LA_cm_protocols"
  : > "$top/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.$p.txt"
done
for s in train dev eval; do
  mkdir -p "$top/ASVspoof2019_LA_$s/flac"
  : > "$top/ASVspoof2019_LA_$s/flac/clip.flac"
done
"""


def _download_host(
    root: Path, digest: str = LA_ZIP_SHA256, unzip_body: str = _UNZIP_BODY
) -> tuple[Path, Path]:
    bin_dir, _ = _host(root)
    for tool in DOWNLOAD_TOOLS:
        os.symlink(shutil.which(tool), bin_dir / tool)
    _stub(bin_dir, "curl", 'while [ $# -gt 0 ]; do [ "$1" = -o ] && : > "$2"; shift; done')
    _stub(bin_dir, "sha256sum", f'echo "{digest}  -"')
    _stub(bin_dir, "unzip", unzip_body)
    return bin_dir, root / "new" / "LA"


def _run_download(
    tmp_path: Path, bin_dir: Path, la_root: Path | str, flag: str = "1", **extra: str
):
    calls = tmp_path / "calls"
    calls.write_text("")
    env = {
        "PATH": str(bin_dir),
        "CALLS": str(calls),
        "VOICE_DETECTOR_LA_ROOT": str(la_root),
        "VOICE_DETECTOR_DOWNLOAD_LA": flag,
        **extra,
    }
    result = subprocess.run(
        [shutil.which("bash"), str(SCRIPT)], env=env,
        capture_output=True, text=True, check=False,
    )
    return result, calls.read_text()


def _curl_ran(calls: str) -> bool:
    return any(line.startswith("curl ") for line in calls.splitlines())


@pytest.mark.skipif(
    any(shutil.which(tool) is None for tool in DOWNLOAD_TOOLS),
    reason="needs the basic file tools",
)
class TestDownload:
    def test_downloads_checks_and_unpacks(self, tmp_path: Path) -> None:
        bin_dir, la_root = _download_host(tmp_path)
        result, calls = _run_download(tmp_path, bin_dir, la_root)
        assert result.returncode == 0, result.stderr
        assert "bitstreams/a9f87c35-f055-4015-80e2-2fdff0d46269/download" in calls
        assert "-C -" in calls
        assert (la_root / PROTOCOLS[0]).is_file()
        assert (la_root / FOLDERS[0] / "clip.flac").is_file()
        assert (la_root.parent / "LA.zip").is_file()
        assert not (la_root.parent / ".LA.unpack").exists()
        assert "Setup complete" in result.stdout

    def test_unpacks_an_archive_without_a_top_level_folder(self, tmp_path: Path) -> None:
        bin_dir, la_root = _download_host(tmp_path)
        result, _ = _run_download(tmp_path, bin_dir, la_root, FLAT_ZIP="1")
        assert result.returncode == 0, result.stderr
        assert (la_root / PROTOCOLS[0]).is_file()
        assert not (la_root.parent / ".LA.unpack").exists()

    def test_fills_an_empty_target_folder(self, tmp_path: Path) -> None:
        bin_dir, la_root = _download_host(tmp_path)
        la_root.mkdir(parents=True)
        result, _ = _run_download(tmp_path, bin_dir, la_root)
        assert result.returncode == 0, result.stderr
        assert (la_root / PROTOCOLS[0]).is_file()

    def test_a_complete_archive_is_not_downloaded_again(self, tmp_path: Path) -> None:
        bin_dir, la_root = _download_host(tmp_path)
        la_root.parent.mkdir(parents=True)
        with open(la_root.parent / "LA.zip", "wb") as handle:
            handle.truncate(LA_ZIP_BYTES)  # sparse: takes no disk space
        result, calls = _run_download(tmp_path, bin_dir, la_root)
        assert result.returncode == 0, result.stderr
        assert "already complete" in result.stdout
        assert not _curl_ran(calls)

    def test_a_larger_archive_stops(self, tmp_path: Path) -> None:
        bin_dir, la_root = _download_host(tmp_path)
        la_root.parent.mkdir(parents=True)
        with open(la_root.parent / "LA.zip", "wb") as handle:
            handle.truncate(LA_ZIP_BYTES + 1)
        result, calls = _run_download(tmp_path, bin_dir, la_root)
        _assert_stopped(result, calls, "is larger than LA.zip")
        assert not _curl_ran(calls)

    def test_wrong_checksum_stops_before_unpacking(self, tmp_path: Path) -> None:
        bin_dir, la_root = _download_host(tmp_path, digest="0" * 64)
        result, calls = _run_download(tmp_path, bin_dir, la_root)
        _assert_stopped(result, calls, "does not match the SHA-256")
        assert not any(line.startswith("unzip ") for line in calls.splitlines())

    def test_a_failed_download_stops(self, tmp_path: Path) -> None:
        bin_dir, la_root = _download_host(tmp_path)
        _stub(bin_dir, "curl", "exit 56")
        result, calls = _run_download(tmp_path, bin_dir, la_root)
        _assert_stopped(result, calls, "download failed (curl exit 56)")
        assert not any(line.startswith("unzip ") for line in calls.splitlines())

    def test_a_failed_unzip_leaves_nothing_behind(self, tmp_path: Path) -> None:
        bin_dir, la_root = _download_host(tmp_path, unzip_body=_UNZIP_BODY + "exit 1")
        result, calls = _run_download(tmp_path, bin_dir, la_root)
        _assert_stopped(result, calls, "unzip failed")
        assert not (la_root.parent / ".LA.unpack").exists()
        assert not la_root.exists()

    def test_an_archive_without_protocols_stops(self, tmp_path: Path) -> None:
        bin_dir, la_root = _download_host(tmp_path, unzip_body="")
        result, calls = _run_download(tmp_path, bin_dir, la_root)
        _assert_stopped(result, calls, "does not contain ASVspoof2019_LA_cm_protocols")
        assert not (la_root.parent / ".LA.unpack").exists()

    def test_stops_without_unzip(self, tmp_path: Path) -> None:
        bin_dir, la_root = _download_host(tmp_path)
        (bin_dir / "unzip").unlink()
        result, calls = _run_download(tmp_path, bin_dir, la_root)
        _assert_stopped(result, calls, "needs: unzip")
        assert not _curl_ran(calls)

    def test_skips_the_download_when_the_dataset_is_there(self, tmp_path: Path) -> None:
        bin_dir, _ = _download_host(tmp_path)
        result, calls = _run_download(tmp_path, bin_dir, tmp_path / "LA")
        assert result.returncode == 0, result.stderr
        assert "download skipped" in result.stdout
        assert not _curl_ran(calls)
        assert "Setup complete" in result.stdout

    def test_refuses_a_folder_that_is_not_empty(self, tmp_path: Path) -> None:
        bin_dir, la_root = _download_host(tmp_path)
        (la_root / FOLDERS[0]).mkdir(parents=True)
        result, calls = _run_download(tmp_path, bin_dir, la_root)
        _assert_stopped(result, calls, "is not empty")
        assert not _curl_ran(calls)

    @pytest.mark.parametrize("target", ["LA", "scripts/LA"])
    def test_refuses_a_target_git_does_not_ignore(self, tmp_path: Path, target: str) -> None:
        bin_dir, _ = _download_host(tmp_path)
        result, calls = _run_download(tmp_path, bin_dir, target)
        _assert_stopped(result, calls, "where git does not ignore it")
        assert not _curl_ran(calls)
        assert not (SCRIPT.parents[1] / target).exists()

    def test_rejects_an_unknown_flag_value(self, tmp_path: Path) -> None:
        bin_dir, la_root = _download_host(tmp_path)
        result, calls = _run_download(tmp_path, bin_dir, la_root, flag="yes")
        _assert_stopped(result, calls, "must be 1 (download) or unset")
        assert "dnf" not in calls


def test_script_and_data_doc_record_the_same_checksum() -> None:
    docs = (SCRIPT.parents[1] / "docs" / "data.md").read_text(encoding="utf-8")
    assert f"`LA.zip`: `{LA_ZIP_SHA256}`" in docs
    script = SCRIPT.read_text(encoding="utf-8")
    assert f'LA_ZIP_SHA256="{LA_ZIP_SHA256}"' in script
    assert f"LA_ZIP_BYTES={LA_ZIP_BYTES:d}" in script


def test_nothing_is_downloaded_without_the_flag(tmp_path: Path) -> None:
    bin_dir, la_root = _host(tmp_path)
    _stub(bin_dir, "curl")
    result, calls = _run(tmp_path, bin_dir, la_root)
    assert result.returncode == 0, result.stderr
    assert not any(line.startswith("curl ") for line in calls.splitlines())
