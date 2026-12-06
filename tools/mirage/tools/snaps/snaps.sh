#!/bin/sh
# Usage: tools/snaps/snaps.sh [limit]
# Pulls recent Frigate event snapshots (full frame, no box drawn) into $SNAPS_DIR for tests.
# Runs on the Frigate host. Settings: FRIGATE_CONTAINER (frigate), SNAPS_DIR (~/mirage-data/snaps).
set -eu
LIMIT=${1:-60}
FC=${FRIGATE_CONTAINER:-frigate}
DIR=${SNAPS_DIR:-$HOME/mirage-data/snaps}
mkdir -p "$DIR"
cd "$DIR"
docker exec "$FC" curl -sf "http://127.0.0.1:5000/api/events?limit=$LIMIT&has_snapshot=1" > events.json
python3 - <<'EOF' > ids.txt
import json
for x in json.load(open("events.json")):
    print(x["id"], x["camera"], x["label"])
EOF
n=0
while read -r id cam lab; do
  f="${cam}_${lab}_${id}.jpg"
  [ -s "$f" ] || docker exec "$FC" curl -sf "http://127.0.0.1:5000/api/events/$id/snapshot.jpg?bbox=0&crop=0" > "$f" || rm -f "$f"
  n=$((n+1))
done < ids.txt
echo "$n events, $(ls *.jpg 2>/dev/null | wc -l) snapshots in $DIR"
