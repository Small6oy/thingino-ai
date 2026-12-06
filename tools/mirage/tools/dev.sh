#!/bin/sh
# Usage: tools/dev.sh <cargo args...>   e.g. tools/dev.sh test --release
# Runs cargo in a rust:1-bookworm container against this checkout (cached registry/target).
set -eu
cd "$(dirname "$0")/.."
exec docker run --rm -u "$(id -u):$(id -g)" -e CARGO_HOME=/cargo -e HOME=/tmp \
  -v mirage-dev-cargo:/cargo -v "$PWD":/src -w /src \
  -e CACTUS_LIB_DIR=/src/vendor/cactus rust:1-bookworm cargo "$@"
