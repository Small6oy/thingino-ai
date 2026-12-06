#!/bin/sh
# Usage: tools/engine/fetch.sh
# Downloads the pinned Cactus engine (libcactus.so + cactus.h, 4.2.2) and Mirage weights into
# vendor/, checking every file against the pins below (same pins as cactus-compute 4.3.1).
# vendor/ is not committed. Needs curl, python3, sha256sum.
set -eu
cd "$(dirname "$0")/../.."
ENGINE_REV=7a7cdaecce37d83bea9060a1b8be81daba02c00c
ENGINE_VER=4.2.2
MANIFEST_SHA=bf121e6c66e933b0a310d39e36606509aff1e1aa4ff63aa7544683ee32b5e1a7
MIRAGE_REV=76c1e9e53381aca8fc3843c636216c96ff220122
MIRAGE_SHA=4249a0f7515272ff76b9414bec17d7e7daf84b15b66c7fb4f17fce1e66f9f237
HF=https://huggingface.co
E=$HF/Cactus-Compute/cactus/resolve/$ENGINE_REV/releases/$ENGINE_VER
mkdir -p vendor/cactus vendor/models vendor/dl
check() { echo "$2  $1" | sha256sum -c --quiet - || { echo "checksum mismatch: $1" >&2; exit 1; }; }

curl -sSLf -o vendor/dl/manifest.json "$E/manifest.json"
check vendor/dl/manifest.json $MANIFEST_SHA
sha_of() { python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["files"][sys.argv[2]]["sha256"])' vendor/dl/manifest.json "$1"; }

WHL=python/cactus_runtime-$ENGINE_VER-py3-none-manylinux2014_x86_64.whl
[ -s vendor/dl/runtime.whl ] || curl -sSLf -o vendor/dl/runtime.whl "$E/$WHL"
check vendor/dl/runtime.whl "$(sha_of $WHL)"
python3 -c 'import zipfile,sys; open(sys.argv[2],"wb").write(zipfile.ZipFile(sys.argv[1]).read("cactus/libcactus.so"))' vendor/dl/runtime.whl vendor/cactus/libcactus.so

curl -sSLf -o vendor/cactus/cactus.h "$E/linux-x86_64/cactus.h"
check vendor/cactus/cactus.h "$(sha_of linux-x86_64/cactus.h)"

[ -s vendor/models/mirage.cact ] || curl -sSLf -o vendor/models/mirage.cact "$HF/Cactus-Compute/mirage/resolve/$MIRAGE_REV/mirage.cact"
check vendor/models/mirage.cact $MIRAGE_SHA
echo "engine $ENGINE_VER + mirage.cact ready in vendor/"
