#!/bin/sh
# Usage: tools/build.sh   (on the build host) -> image mirage-frigate:local
# Fetches the pinned engine/weights if missing, runs the unit tests, builds the image.
set -eu
cd "$(dirname "$0")/.."
[ -s vendor/cactus/libcactus.so ] && [ -s vendor/models/mirage.cact ] || tools/engine/fetch.sh
tools/dev.sh test --release --locked -q
DOCKER_BUILDKIT=1 docker build -t mirage-frigate:local -t mirage-frigate:"$(git describe --always --dirty 2>/dev/null || echo dev)" .
docker run --rm mirage-frigate:local --version
