#!/usr/bin/env bash
# run.sh — Process all CCTV clips in dataset/clips/ and push events to API
#
# Usage:
#   ./pipeline/run.sh [--dataset ./dataset] [--api-url http://localhost:8000] [--live]
#
# Clip naming: {STORE_ID}__{CAMERA_ID}.mp4  e.g. ST1008__CAM_1.mp4
#              OR any .mp4 in the clips folder (store-id/camera-id inferred or passed via flags)
set -euo pipefail

DATASET_DIR="${DATASET_DIR:-./dataset}"
API_URL="${API_URL:-http://localhost:8000}"
LIVE_MODE=false
STORE_ID="${STORE_ID:-ST1008}"
OUTPUT_DIR="./events_output"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dataset)   DATASET_DIR="$2"; shift 2;;
    --api-url)   API_URL="$2";     shift 2;;
    --live)      LIVE_MODE=true;   shift;;
    --store-id)  STORE_ID="$2";    shift 2;;
    *) echo "Unknown arg: $1"; exit 1;;
  esac
done

mkdir -p "$OUTPUT_DIR"
LAYOUT="${DATASET_DIR}/store_layout.json"

echo "============================================="
echo " Store Intelligence Detection Pipeline"
echo "============================================="
echo " Dataset : $DATASET_DIR"
echo " Store   : $STORE_ID"
echo " API URL : $API_URL"
echo " Live    : $LIVE_MODE"
echo "============================================="
echo ""

# Wait for API to be ready
echo "Waiting for API at $API_URL ..."
for i in $(seq 1 20); do
  if curl -sf "$API_URL/health" > /dev/null 2>&1; then
    echo "API ready ✓"
    break
  fi
  echo "  Attempt $i/20 — retrying in 3s..."
  sleep 3
done

LIVE_FLAG=""
$LIVE_MODE && LIVE_FLAG="--live"

FOUND=0
for clip in "$DATASET_DIR/clips"/*.mp4 "$DATASET_DIR/clips"/*.avi 2>/dev/null; do
  [[ -f "$clip" ]] || continue
  FOUND=$((FOUND+1))

  basename=$(basename "$clip")
  stem="${basename%.*}"

  # Parse STORE_ID__CAMERA_ID from filename
  if [[ "$stem" == *"__"* ]]; then
    S_ID="${stem%%__*}"
    C_ID="${stem#*__}"
  else
    S_ID="$STORE_ID"
    C_ID="$stem"
  fi

  OUTPUT_FILE="${OUTPUT_DIR}/${stem}.jsonl"

  echo "→ Processing: $basename"
  echo "  store=$S_ID  camera=$C_ID  output=$(basename $OUTPUT_FILE)"

  python3 pipeline/detect.py \
    --clip       "$clip" \
    --store-id   "$S_ID" \
    --camera-id  "$C_ID" \
    --layout     "$LAYOUT" \
    --output     "$OUTPUT_FILE" \
    --api-url    "$API_URL" \
    $LIVE_FLAG

  echo "  ✓ Done: $OUTPUT_FILE"
  echo ""
done

if [[ $FOUND -eq 0 ]]; then
  echo "No .mp4 files found in $DATASET_DIR/clips/"
  echo "Add footage and re-run, or use:"
  echo "  python3 pipeline/detect.py --clip your_file.mp4 --store-id ST1008 --camera-id CAM_1 --layout $LAYOUT"
  exit 1
fi

# Replay batch if not live
if ! $LIVE_MODE; then
  echo "============================================="
  echo " Replaying events to API: $API_URL"
  echo "============================================="
  for jsonl in "$OUTPUT_DIR"/*.jsonl; do
    [[ -f "$jsonl" ]] || continue
    echo "→ Replaying: $(basename $jsonl)"
    python3 -c "
import sys; sys.path.insert(0,'pipeline')
from emit import replay_to_api
replay_to_api('$jsonl', '$API_URL')
"
  done
fi

# Auto-correlate POS for all stores
echo ""
echo "→ Correlating POS transactions..."
curl -sf -X POST "$API_URL/pos/correlate/$STORE_ID" | python3 -m json.tool 2>/dev/null || true

echo ""
echo "============================================="
echo " Pipeline complete"
echo "============================================="
echo " Events     : $OUTPUT_DIR/"
echo " Metrics    : $API_URL/stores/$STORE_ID/metrics"
echo " Dashboard  : http://localhost:3000"
echo "============================================="
