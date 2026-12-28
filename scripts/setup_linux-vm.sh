#!/usr/bin/env bash
# Linux host setup: run once after cloning or pulling a new branch.
# Checks the dataset, installs system packages (ffmpeg, libsndfile, tmux, curl) and, if it is
# missing, uv at the version docs/environment.md names, then syncs the Python environment.
# It stops at the first thing that is missing or fails.
#
# Usage, from a root shell (system packages; plain `sudo` drops the variable):
#         export VOICE_DETECTOR_LA_ROOT=/path/to/LA
#         bash scripts/setup_linux-vm.sh
#
# To download ASVspoof 2019 LA as well (7.6 GB, from the official DataShare record), also
# set VOICE_DETECTOR_DOWNLOAD_LA=1, with VOICE_DETECTOR_LA_ROOT=data/raw/LA or a folder
# outside the repository that is absent or empty. LA.zip goes beside that folder and is
# kept; about 15.3 GB must be free there. It is unpacked only if its SHA-256 matches
# docs/data.md. A partial download resumes on the next run, a complete one is not fetched
# again, and once the dataset is in place the download is skipped. Run it inside tmux.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
# Later commands run from here, so a relative dataset path is checked from here too.
cd "$PROJECT_ROOT"

fail() {
    echo "ERROR: $*" >&2
    exit 1
}

has_flac() {
    set -- "$1"/*.flac
    [ -e "$1" ]
}

# --- Checks that need nothing installed --------------------------------------

LA_ROOT="${VOICE_DETECTOR_LA_ROOT:-}"
[ -n "$LA_ROOT" ] || fail "VOICE_DETECTOR_LA_ROOT is not set. Point it at the extracted ASVspoof 2019 LA directory."

hint="Is VOICE_DETECTOR_LA_ROOT the LA directory (relative paths start at $PROJECT_ROOT)?"

check_dataset() {
    local name file split folder
    for name in train.trn dev.trl eval.trl; do
        file="ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.$name.txt"
        [ -f "$LA_ROOT/$file" ] || fail "$LA_ROOT/$file not found. $hint"
    done
    # Only that the audio was extracted: build-manifest checks every file.
    for split in train dev eval; do
        folder="ASVspoof2019_LA_$split/flac"
        has_flac "$LA_ROOT/$folder" || fail "no .flac files in $LA_ROOT/$folder. $hint"
    done
}

DOWNLOAD="${VOICE_DETECTOR_DOWNLOAD_LA:-}"
case "$DOWNLOAD" in
    "" | 0) DOWNLOAD="" ;;
    1) ;;
    *) fail "VOICE_DETECTOR_DOWNLOAD_LA must be 1 (download) or unset, not '$DOWNLOAD'." ;;
esac

# Without the download, check the dataset before installing anything.
[ -n "$DOWNLOAD" ] || check_dataset

# --- System dependencies -----------------------------------------------------

echo "==> Installing system dependencies..."
if command -v dnf >/dev/null 2>&1; then
    dnf install -y libsndfile tmux curl unzip
    # Fedora's own repositories ship ffmpeg as ffmpeg-free; RPM Fusion ships ffmpeg.
    dnf install -y ffmpeg || dnf install -y ffmpeg-free
elif command -v apt-get >/dev/null 2>&1; then
    apt-get update -qq
    apt-get install -y ffmpeg libsndfile1 tmux curl unzip
else
    echo "WARN: unknown package manager; install ffmpeg, libsndfile, tmux, curl and unzip manually"
fi

command -v ffmpeg >/dev/null 2>&1 || fail "ffmpeg not found."
ffmpeg -version >/dev/null || fail "ffmpeg is installed but does not start."
# Not `grep -q`: it closes the pipe early, which pipefail can report as a failure.
ffmpeg -hide_banner -encoders 2>/dev/null | grep libopus >/dev/null \
    || fail "ffmpeg has no libopus encoder; the codec condition and augmented training need it."
echo "  OK  $(ffmpeg -version 2>&1 | head -n 1)"

# --- uv ----------------------------------------------------------------------

# The version docs/environment.md records; an existing uv is kept as it is.
UV_VERSION="0.13.0"
# Where to put it: VOICE_DETECTOR_UV_DIR, else /usr/local/bin.
UV_DIR="${VOICE_DETECTOR_UV_DIR:-/usr/local/bin}"
if ! command -v uv >/dev/null 2>&1; then
    command -v curl >/dev/null 2>&1 || fail "uv not found, and curl is missing to install it."
    echo "==> Installing uv $UV_VERSION to $UV_DIR ..."
    curl -LsSf "https://astral.sh/uv/$UV_VERSION/install.sh" \
        | UV_UNMANAGED_INSTALL="$UV_DIR" sh \
        || fail "uv install failed. See https://docs.astral.sh/uv/"
    PATH="$UV_DIR:$PATH"
    command -v uv >/dev/null 2>&1 || fail "uv not found on PATH after installing it to $UV_DIR."
fi
echo "  OK  $(uv --version)"

# --- Optional download of the dataset ----------------------------------------

# Linked from https://www.asvspoof.org/index2019.html (DataShare record 10283/3336)
LA_URL="https://datashare.ed.ac.uk/bitstreams/a9f87c35-f055-4015-80e2-2fdff0d46269/download"
# Size DataShare reports for it, and the SHA-256 of the bytes the project used (docs/data.md)
LA_ZIP_BYTES=7640952520
LA_ZIP_SHA256="208a7e4e3913f8c75ae1afd19bf32a5b29ae68435e9e30e23e5e98b6a155e4ec"

download_la() {
    local missing="" tool target parent zip size staging
    for tool in curl sha256sum unzip; do
        command -v "$tool" >/dev/null 2>&1 || missing="$missing $tool"
    done
    [ -z "$missing" ] || fail "VOICE_DETECTOR_DOWNLOAD_LA=1 needs:$missing"

    # Git ignores only data/ in the repository, so the dataset must not land elsewhere in it.
    case "$LA_ROOT" in /*) target="$LA_ROOT" ;; *) target="$PROJECT_ROOT/$LA_ROOT" ;; esac
    case "$target" in
        "$PROJECT_ROOT"/data/*) ;;
        "$PROJECT_ROOT" | "$PROJECT_ROOT"/*)
            fail "download into $target would leave the dataset where git does not ignore it; use data/raw/LA or a folder outside the repository." ;;
    esac
    if [ -d "$LA_ROOT" ] && [ -n "$(ls -A "$LA_ROOT")" ]; then
        fail "$LA_ROOT is not empty but holds no complete dataset; empty it or choose another folder."
    fi

    parent="$(dirname "$LA_ROOT")"
    mkdir -p "$parent"
    zip="$parent/LA.zip"
    size=0
    [ ! -f "$zip" ] || size=$(( $(wc -c < "$zip") ))
    if [ "$size" -gt "$LA_ZIP_BYTES" ]; then
        fail "$zip is larger than LA.zip ($LA_ZIP_BYTES bytes); delete it and run again."
    elif [ "$size" -eq "$LA_ZIP_BYTES" ]; then
        echo "==> $zip is already complete; not downloading it again."
    else
        echo "==> Downloading LA.zip ($LA_ZIP_BYTES bytes) to $zip; about 15.3 GB free is needed there ..."
        curl -L --fail --retry 5 --retry-delay 5 -C - -o "$zip" "$LA_URL" \
            || fail "download failed (curl exit $?); run again to resume it."
    fi
    echo "==> Checking its SHA-256 (takes a few minutes) ..."
    [ "$(sha256sum < "$zip" | cut -d' ' -f1)" = "$LA_ZIP_SHA256" ] \
        || fail "$zip does not match the SHA-256 in docs/data.md; delete it and run again."
    echo "  OK  SHA-256 matches docs/data.md"

    # Unpack beside the target, then move the dataset into place with one rename.
    staging="$parent/.LA.unpack"
    rm -rf "$staging"
    mkdir "$staging"
    echo "==> Unpacking (takes a few minutes) ..."
    if ! unzip -q "$zip" -d "$staging"; then
        rm -rf "$staging"
        fail "unzip failed; is the disk full? The partial unpack was removed."
    fi
    [ ! -d "$LA_ROOT" ] || rmdir "$LA_ROOT"
    if [ -d "$staging/LA/ASVspoof2019_LA_cm_protocols" ]; then
        mv "$staging/LA" "$LA_ROOT" || fail "could not move the dataset to $LA_ROOT."
        rm -rf "$staging"
    elif [ -d "$staging/ASVspoof2019_LA_cm_protocols" ]; then
        mv "$staging" "$LA_ROOT" || fail "could not move the dataset to $LA_ROOT."
    else
        rm -rf "$staging"
        fail "LA.zip does not contain ASVspoof2019_LA_cm_protocols."
    fi
    echo "  OK  unpacked to $LA_ROOT (LA.zip kept in $parent)"
}

if [ -n "$DOWNLOAD" ]; then
    if [ -e "$LA_ROOT/ASVspoof2019_LA_cm_protocols" ]; then
        echo "==> $LA_ROOT already holds the dataset; download skipped."
    else
        download_la
    fi
    check_dataset
fi

# --- Python environment ------------------------------------------------------

echo "==> Syncing Python environment..."
uv sync --frozen --all-groups

echo ""
echo "==> Setup complete. Keep VOICE_DETECTOR_LA_ROOT set in every shell that reads audio."
echo "    Next, in docs/reproduction.md: the rest of section 1 (smoke, ruff, pytest), then section 2."
