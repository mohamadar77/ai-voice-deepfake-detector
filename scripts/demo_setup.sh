#!/usr/bin/env bash
# Demo setup. Run it directly on the Linux host that holds the model bundle and the
# demo clips: nothing is downloaded or copied from another machine.
#
# Prerequisites:
#   - Docker Engine running, and permission to use it
#   - The model bundle in artifacts/cnn_augmented_seed1 and the clips in demo_clips/
#
# WARNING: do not git pull or checkout in /root/ai-voice-deepfake-detector on Linux VM
# to update this script. That checkout holds the live REPORTED evaluation record. Use a
# detached worktree (docs/environment.md, "Second host") and point it at the files in
# the main checkout:
#   VOICE_DETECTOR_ARTIFACTS_DIR=/root/ai-voice-deepfake-detector/artifacts \
#   DEMO_CLIPS_DIR=/root/ai-voice-deepfake-detector/demo_clips \
#     bash scripts/demo_setup.sh
#
# The script is meant to be run step-by-step, not all at once.
# Read each section, then copy-paste the commands.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUNDLE_NAME="cnn_augmented_seed1"
DEMO_CLIPS_DIR="${DEMO_CLIPS_DIR:-demo_clips}"
# compose.yaml needs this variable for every command, including logs and down.
export VOICE_DETECTOR_BUNDLE_DIR="${VOICE_DETECTOR_BUNDLE_DIR:-${VOICE_DETECTOR_ARTIFACTS_DIR:-artifacts}/$BUNDLE_NAME}"
# Files that make up a CNN bundle (src/voice_detector/cnn_scoring.py). The service
# additionally verifies the whole-directory hash against the pin in configs/serving.yaml.
BUNDLE_FILES=(cnn_run_record.json cnn_checkpoint.pt cnn_norm_stats.pt)

cd "$REPO_ROOT"

bundle_complete() {
  local name
  for name in "${BUNDLE_FILES[@]}"; do
    [ -f "$VOICE_DETECTOR_BUNDLE_DIR/$name" ] || return 1
  done
}

cat <<'BANNER'
╔══════════════════════════════════════════════════════════════╗
║           AI Voice Deepfake Detector — Demo Setup           ║
║                   Presentation 5 Nov 2026                   ║
╚══════════════════════════════════════════════════════════════╝
BANNER

# ─────────────────────────────────────────────────────────────
# STEP 1: Verify Docker is running
# ─────────────────────────────────────────────────────────────
echo "=== Step 1: Checking Docker ==="
if ! docker info >/dev/null 2>&1; then
  echo "ERROR: cannot reach the Docker daemon."
  echo "  → Start it (sudo systemctl start docker) and check that your user may use it."
  exit 1
fi
echo "Docker is running."
echo "Engine OS/Arch: $(docker info --format '{{.OSType}}/{{.Architecture}}')"
case "$(docker info --format '{{.Architecture}}')" in
  aarch64|arm64)
    echo "NOTE: ARM64 engine. Step 4 builds a native ARM64 image whose torch wheel is a"
    echo "  different binary from the linux/amd64 one used for the locked evaluation and"
    echo "  the recorded container parity. Before relying on its scores, run"
    echo "  scripts/container_parity.py against this container (issue #108)."
    ;;
esac
echo

# ─────────────────────────────────────────────────────────────
# STEP 2: Check the model bundle
# ─────────────────────────────────────────────────────────────
echo "=== Step 2: Checking the model bundle ==="
if ! bundle_complete; then
  echo "ERROR: $VOICE_DETECTOR_BUNDLE_DIR is missing one of: ${BUNDLE_FILES[*]}"
  echo "  → Set VOICE_DETECTOR_ARTIFACTS_DIR to the artifacts directory that holds"
  echo "    $BUNDLE_NAME. The bundle is not in Git."
  exit 1
fi
VOICE_DETECTOR_BUNDLE_DIR="$(cd "$VOICE_DETECTOR_BUNDLE_DIR" && pwd)"
echo "Bundle contents:"
ls -lh "$VOICE_DETECTOR_BUNDLE_DIR/"
echo

# ─────────────────────────────────────────────────────────────
# STEP 3: Check the demo clips
# ─────────────────────────────────────────────────────────────
# The clips directory is produced by scripts/generate_demo_clips.py (synthetic, too-short,
# MP3 and digital-silence inputs) plus the presenter's own recording
# (human_speech.wav) and any other clips from the predeclared demo set.
echo "=== Step 3: Checking the demo clips ==="
if [ ! -f "$DEMO_CLIPS_DIR/human_speech.wav" ]; then
  echo "ERROR: $DEMO_CLIPS_DIR/human_speech.wav not found."
  echo "  → If the clips are elsewhere on this host, set DEMO_CLIPS_DIR."
  echo "  → Otherwise create the test inputs, then add your own recording as human_speech.wav:"
  echo "    uv run python scripts/generate_demo_clips.py --output-dir $DEMO_CLIPS_DIR"
  exit 1
fi
echo "Demo clips:"
ls -lh "$DEMO_CLIPS_DIR/"
echo

# ─────────────────────────────────────────────────────────────
# STEP 4: Build or reuse the Docker image
# ─────────────────────────────────────────────────────────────
echo "=== Step 4: Docker image ==="
if docker image inspect voice-detector:local >/dev/null 2>&1; then
  echo "Image voice-detector:local already exists — skipping build."
  echo "  To force a rebuild: docker rmi voice-detector:local && re-run this script."
  docker images --format '  {{.Repository}}:{{.Tag}}  {{.Size}}  ({{.ID}})' voice-detector:local
else
  echo "Image voice-detector:local not found — building."
  echo "The first build downloads the CPU torch wheel for this architecture and is slow"
  echo "(about 25 minutes was measured on Linux VM)."
  docker compose build
  echo "Build complete."
  docker images --format '  {{.Repository}}:{{.Tag}}  {{.Size}}  ({{.ID}})' voice-detector:local
fi
echo

# ─────────────────────────────────────────────────────────────
# STEP 5: Start the containers
# ─────────────────────────────────────────────────────────────
# --wait blocks until the compose health checks pass. The API check is /ready: the
# pinned bundle hash and threshold were verified and the warm-up scoring succeeded.
echo "=== Step 5: Starting containers ==="
if ! docker compose up -d --wait --wait-timeout 300; then
  echo "ERROR: the containers did not become healthy. Check logs:"
  echo "  VOICE_DETECTOR_BUNDLE_DIR=$VOICE_DETECTOR_BUNDLE_DIR docker compose logs api"
  exit 1
fi
echo

# ─────────────────────────────────────────────────────────────
# STEP 6: Readiness check
# ─────────────────────────────────────────────────────────────
echo "=== Step 6: Readiness check ==="
if curl -sf http://127.0.0.1:8000/ready >/dev/null; then
  echo "API is ready:"
  curl -s http://127.0.0.1:8000/ready
  echo
  echo "Model info (bundle hash and threshold should match configs/serving.yaml):"
  curl -s http://127.0.0.1:8000/model | python3 -c "import sys,json; r=json.load(sys.stdin); print(f'  model_id={r[\"model_id\"]}  threshold={r[\"threshold\"]}  bundle_hash={r[\"bundle_hash\"]}')" || true
else
  echo "ERROR: the API is not ready. Check logs:"
  echo "  VOICE_DETECTOR_BUNDLE_DIR=$VOICE_DETECTOR_BUNDLE_DIR docker compose logs api"
  exit 1
fi
echo

# ─────────────────────────────────────────────────────────────
# STEP 7: Smoke test every demo clip
# ─────────────────────────────────────────────────────────────
# Every WAV/FLAC/MP3 in the clips directory is sent, so no clip is skipped silently. The
# output is whatever the service returns; nothing here assumes a decision.
echo "=== Step 7: Smoke testing demo clips ==="
echo

shopt -s nullglob
clips=("$DEMO_CLIPS_DIR"/*.wav "$DEMO_CLIPS_DIR"/*.flac "$DEMO_CLIPS_DIR"/*.mp3)
shopt -u nullglob
if [ "${#clips[@]}" -eq 0 ]; then
  echo "ERROR: no .wav, .flac or .mp3 files in $DEMO_CLIPS_DIR/"
  exit 1
fi

for f in "${clips[@]}"; do
  name="$(basename "$f")"
  echo "--- $name ---"
  if ! response=$(curl -s -w "\n%{http_code}" -F "file=@$f" http://127.0.0.1:8000/predict); then
    echo "  curl failed (is the API reachable on 127.0.0.1:8000?)"
    echo
    continue
  fi
  http_code=$(echo "$response" | tail -1)
  body=$(echo "$response" | sed '$d')

  if [ "$http_code" = "200" ]; then
    score=$(echo "$body" | python3 -c "import sys,json; r=json.load(sys.stdin); print(f'score={r[\"score\"]:.4f}  decision={r[\"decision\"]}')" 2>/dev/null || echo "$body")
    echo "  HTTP 200 — $score"
  else
    detail=$(echo "$body" | python3 -c "import sys,json; r=json.load(sys.stdin); print(r.get('code','?'))" 2>/dev/null || echo "$body")
    echo "  HTTP $http_code — $detail"
  fi
  echo
done

# ─────────────────────────────────────────────────────────────
# STEP 8: Open the Streamlit UI
# ─────────────────────────────────────────────────────────────
# Both ports bind to localhost on this host, so another machine needs an SSH tunnel.
echo "=== Step 8: Open the Streamlit UI ==="
echo "  On this host:         http://localhost:8501"
echo "  From another machine: ssh -L 8501:localhost:8501 -L 8000:localhost:8000 <this host>"
echo "                        then open http://localhost:8501 there"
echo

cat <<'SUMMARY'
Demo setup complete.

  Streamlit UI:  http://localhost:8501
  FastAPI docs:  http://localhost:8000/docs
  Model info:    http://localhost:8000/model

Demo flow (slide 10). Scored clips: show the score and decision the service
returns, exactly as shown. Do not promise an outcome in advance:
  - flagged_spoof_like is not "fake"; not_flagged is not "real".
  - A real human recording can be flagged spoof-like (issue #103: both of the
    owner's two phone recordings were). Report n, show misses, and say the demo
    set is illustrative.
Inputs that must be rejected (tested behaviour of the service):
  Via the Streamlit UI (WAV/FLAC only):
  - too_short.wav (under 1 s)        → rejected, duration
  - digital_silence.wav              → rejected, silence
  Via curl only (the UI does not accept MP3):
  - invalid.mp3 / real.mp3           → rejected, format
Then show /model: bundle hash, threshold, limitations.
SUMMARY
cat <<COMMANDS

From $REPO_ROOT, to stop:
  VOICE_DETECTOR_BUNDLE_DIR=$VOICE_DETECTOR_BUNDLE_DIR docker compose down
To restart:
  VOICE_DETECTOR_BUNDLE_DIR=$VOICE_DETECTOR_BUNDLE_DIR docker compose up -d --wait
COMMANDS
