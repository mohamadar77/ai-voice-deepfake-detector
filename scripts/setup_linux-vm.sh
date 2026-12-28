#!/usr/bin/env bash
# Linux host setup: run once after cloning or pulling a new branch.
# Checks the dataset and uv, installs system packages and syncs the Python environment.
# It stops at the first thing that is missing.
#
# Usage, from a root shell (system packages; plain `sudo` drops the variable):
#         export VOICE_DETECTOR_LA_ROOT=/path/to/LA
#         bash scripts/setup_linux-vm.sh
#
# To download ASVspoof 2019 LA first (about 7.6 GB, from the official DataShare record),
# also set VOICE_DETECTOR_DOWNLOAD_LA=1. The folder VOICE_DETECTOR_LA_ROOT names must then
# not hold the dataset yet. The archive is checked against the SHA-256 in docs/data.md
# before it is unpacked, and a partial download resumes on the next run.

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

# --- Optional download of the dataset ----------------------------------------

LA_URL="https://datashare.ed.ac.uk/bitstream/handle/10283/3336/LA.zip?sequence=3&isAllowed=y"
# The bytes the project used (docs/data.md)
LA_ZIP_SHA256="208a7e4e3913f8c75ae1afd19bf32a5b29ae68435e9e30e23e5e98b6a155e4ec"

download_la() {
    local missing="" tool parent zip staging
    for tool in curl sha256sum unzip; do
        command -v "$tool" >/dev/null 2>&1 || missing="$missing $tool"
    done
    [ -z "$missing" ] || fail "VOICE_DETECTOR_DOWNLOAD_LA=1 needs:$missing"
    [ ! -e "$LA_ROOT/ASVspoof2019_LA_cm_protocols" ] \
        || fail "$LA_ROOT already holds the dataset; unset VOICE_DETECTOR_DOWNLOAD_LA."
    parent="$(dirname "$LA_ROOT")"
    mkdir -p "$parent"
    zip="$parent/LA.zip"
    echo "==> Downloading LA.zip (about 7.6 GB) to $zip ..."
    curl -L --fail --retry 5 --retry-delay 5 -C - -o "$zip" "$LA_URL" \
        || fail "download failed; run again to resume it."
    [ "$(sha256sum "$zip" | cut -d' ' -f1)" = "$LA_ZIP_SHA256" ] \
        || fail "$zip does not match the SHA-256 in docs/data.md; delete it and run again."
    echo "  OK  SHA-256 matches docs/data.md"
    # Unpack beside the target, then move it into place, whether or not the archive
    # has a top-level LA folder.
    staging="$parent/.LA.unpack-$$"
    rm -rf "$staging"
    mkdir "$staging"
    unzip -q "$zip" -d "$staging" || fail "unzip failed."
    if [ -d "$staging/LA/ASVspoof2019_LA_cm_protocols" ]; then
        mkdir -p "$LA_ROOT"
        mv "$staging"/LA/* "$LA_ROOT"/
    elif [ -d "$staging/ASVspoof2019_LA_cm_protocols" ]; then
        mkdir -p "$LA_ROOT"
        mv "$staging"/* "$LA_ROOT"/
    else
        fail "LA.zip does not contain ASVspoof2019_LA_cm_protocols; left unpacked in $staging."
    fi
    rm -rf "$staging"
    echo "  OK  unpacked to $LA_ROOT (LA.zip kept in $parent)"
}

if [ "${VOICE_DETECTOR_DOWNLOAD_LA:-}" = "1" ]; then
    download_la
fi

for name in train.trn dev.trl eval.trl; do
    file="ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.$name.txt"
    [ -f "$LA_ROOT/$file" ] || fail "$LA_ROOT/$file not found. $hint"
done

# Only that the audio was extracted: build-manifest checks every file.
for split in train dev eval; do
    folder="ASVspoof2019_LA_$split/flac"
    has_flac "$LA_ROOT/$folder" || fail "no .flac files in $LA_ROOT/$folder. $hint"
done

command -v uv >/dev/null 2>&1 || fail "uv not found on PATH. Install it first: https://docs.astral.sh/uv/"

# --- System dependencies -----------------------------------------------------

echo "==> Installing system dependencies..."
if command -v dnf >/dev/null 2>&1; then
    dnf install -y ffmpeg libsndfile
elif command -v apt-get >/dev/null 2>&1; then
    apt-get update -qq
    apt-get install -y ffmpeg libsndfile1
else
    echo "WARN: unknown package manager; install ffmpeg and libsndfile manually"
fi

command -v ffmpeg >/dev/null 2>&1 || fail "ffmpeg not found."
ffmpeg -version >/dev/null || fail "ffmpeg is installed but does not start."
# Not `grep -q`: it closes the pipe early, which pipefail can report as a failure.
ffmpeg -hide_banner -encoders 2>/dev/null | grep libopus >/dev/null \
    || fail "ffmpeg has no libopus encoder; the codec condition and augmented training need it."
echo "  OK  $(ffmpeg -version 2>&1 | head -n 1)"

# --- Python environment ------------------------------------------------------

echo "==> Syncing Python environment..."
uv sync --frozen --all-groups

echo ""
echo "==> Setup complete. Keep VOICE_DETECTOR_LA_ROOT set in every shell that reads audio."
echo "    Next, in docs/reproduction.md: the rest of section 1 (smoke, ruff, pytest), then section 2."
