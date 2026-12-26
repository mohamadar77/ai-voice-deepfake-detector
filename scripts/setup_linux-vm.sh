#!/usr/bin/env bash
# Linux host setup: run once after cloning or pulling a new branch.
# Checks the dataset and uv, installs system packages and syncs the Python environment.
# It stops at the first thing that is missing.
#
# Usage, from a root shell (system packages; plain `sudo` drops the variable):
#         export VOICE_DETECTOR_LA_ROOT=/path/to/LA
#         bash scripts/setup_linux-vm.sh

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
