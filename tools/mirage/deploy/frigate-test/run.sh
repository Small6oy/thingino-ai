#!/bin/sh
# Usage: deploy/frigate-test/run.sh [minutes]   (on the Frigate host, after tools/build.sh)
# TEST_RTSP = an RTSP URL of a sub stream (a restreamer, not the camera itself).
# Starts mirage-detector + a throwaway Frigate that uses it, waits, prints detector stats and the
# events found, then removes both containers. Data in $TEST_DIR (~/mirage-data/frigate-test).
set -eu
cd "$(dirname "$0")/../.."
MIN=${1:-15}
: "${TEST_RTSP:?set TEST_RTSP to an rtsp:// sub stream}"
export TEST_RTSP
export TEST_DIR=${TEST_DIR:-$HOME/mirage-data/frigate-test}
mkdir -p "$TEST_DIR/config" "$TEST_DIR/media"
cp deploy/frigate-test/config.yml "$TEST_DIR/config/config.yml"
docker run --rm mirage-frigate:local labelmap > "$TEST_DIR/config/labelmap.txt"
: > "$TEST_DIR/config/mirage.cact"
cleanup() {
  docker compose -f deploy/frigate-test/compose.yml down -t 20 >/dev/null 2>&1 || true
  docker compose -p mirage-frigate -f deploy/compose.yml --profile detector rm -sf mirage-detector >/dev/null 2>&1 || true
}
trap cleanup EXIT INT TERM
docker compose -p mirage-frigate -f deploy/compose.yml --profile detector up -d mirage-detector
docker compose -f deploy/frigate-test/compose.yml up -d
echo "running $MIN min ..."
sleep $((MIN * 60))
API=http://127.0.0.1:8601/api
echo "== detector stats (Frigate)"
curl -sf $API/stats | python3 -c 'import json,sys; s=json.load(sys.stdin); print(json.dumps(s.get("detectors"), indent=1)); c=s["cameras"]["test-cam"]; print({k: c.get(k) for k in ("camera_fps","detection_fps","process_fps","skipped_fps")})'
echo "== mirage-detector log"
docker logs mirage-detector 2>&1 | grep -E "stats|WARN|ERROR|ready" | tail -20
echo "== events"
curl -sf "$API/events?limit=100" | python3 -c 'import json,sys,collections; e=json.load(sys.stdin); print(len(e), collections.Counter(x["label"] for x in e)); [print(x["label"], round(x["top_score"] or 0,2), x["id"]) for x in e[:20]]'
mkdir -p "$TEST_DIR/report"
curl -sf "$API/events?limit=100" > "$TEST_DIR/report/events.json" || true
for id in $(python3 -c 'import json,sys; [print(x["id"]) for x in json.load(open(sys.argv[1]))[:12]]' "$TEST_DIR/report/events.json"); do
  curl -sf "$API/events/$id/snapshot.jpg?bbox=1" > "$TEST_DIR/report/$id.jpg" || true
done
echo "snapshots with boxes in $TEST_DIR/report"
