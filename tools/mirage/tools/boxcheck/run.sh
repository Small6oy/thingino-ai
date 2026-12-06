#!/bin/sh
# Usage: tools/boxcheck/run.sh
# Runs Mirage (release binary) on every snapshot from tools/snaps/snaps.sh and compares its boxes
# with Frigate's event boxes (tools/boxcheck/boxcheck.py). Runs on the Frigate host. Output in $SNAPS_DIR/../boxcheck.
set -eu
cd "$(dirname "$0")/../.."
DIR=${SNAPS_DIR:-$HOME/mirage-data/snaps}
OUT=$DIR/../boxcheck; mkdir -p "$OUT"
docker run --rm -u "$(id -u)" -v "$PWD":/src:ro -v "$DIR":/d:ro -e LD_LIBRARY_PATH=/src/vendor/cactus \
  -e MIRAGE_MODEL=/src/vendor/models/mirage.cact -e MIRAGE_THREADS="${MIRAGE_THREADS:-0}" -e RUST_LOG=warn debian:bookworm-slim \
  sh -c '/src/target/release/mirage-frigate describe --jsonl --options "{\"sections\":[\"objects\"],\"fields\":[\"bbox\",\"score\"]}" /d/*.jpg' > "$OUT/describe.jsonl"
python3 tools/boxcheck/boxcheck.py "$DIR/events.json" "$OUT/describe.jsonl" | tee "$OUT/report.txt"
