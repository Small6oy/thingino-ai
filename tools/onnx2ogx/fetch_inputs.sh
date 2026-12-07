#!/bin/sh
# Copyright (C) 2026 Thingino Project
# SPDX-License-Identifier: MIT
# fetch_inputs.sh DIR: downloads and checks everything the full gate needs, then prints the environment to export for gate.sh.
# Safe to re-run (finished downloads are kept). Nothing here is committed: the models and the COCO images have their own licences and
# the QEMU source is GPL.
#   eval "$(tools/onnx2ogx/fetch_inputs.sh ~/ogxwork)" && tools/onnx2ogx/gate.sh full
set -eu
D=${1:?usage: fetch_inputs.sh DIR}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$D/models" "$D/data"

# $1 = url, $2 = sha256, $3 = destination
get() {
	if [ -f "$3" ] && [ "$(sha256sum "$3" | cut -d' ' -f1)" = "$2" ]; then return 0; fi
	curl -fsSL --retry 3 -o "$3.part" "$1"
	[ "$(sha256sum "$3.part" | cut -d' ' -f1)" = "$2" ] || { echo "fetch_inputs: $1 does not match its pinned sha256" >&2; exit 1; }
	mv "$3.part" "$3"
}
get https://github.com/dbro/frigate-detector-edgetpu-yolo9/releases/download/v2.2/yolov9-t-v22-best_320.onnx \
	31bb840430708cf0a9497fde6b1799e42923858fa4e969a94bf00d88c47d2366 "$D/models/yolov9-t-v22-best_320.onnx" >&2
get https://github.com/Small6oy/thingino-ai/releases/download/model-yoloxn-v1/yoloxn-v1_t41.onnx \
	6dac9b91a44d95572360ad0bbbfd199c3a63375412516382ada12ad96e9f27bd "$D/models/yoloxn-v1_t41.onnx" >&2
get https://github.com/Small6oy/thingino-ai/releases/download/model-yoloxn-v1/yoloxn-v1.conf \
	b216c89ea27024d18cb515c1f6ac58340175b7c189db9cad3c24783a6de24590 "$D/models/yoloxn-v1.conf" >&2

# the NNA oracle: only hw/misc/ingenic-nna.c of this QEMU fork, at the commit the oracle was validated against
QEMU_COMMIT=9654eb868ce052d17799284fa7a2e55a91b22662
if [ ! -f "$D/qemu/hw/misc/ingenic-nna.c" ] || [ "$(git -C "$D/qemu" rev-parse HEAD 2>/dev/null)" != "$QEMU_COMMIT" ]; then
	rm -rf "$D/qemu"; mkdir "$D/qemu"
	git -C "$D/qemu" init -q
	git -C "$D/qemu" remote add origin https://github.com/gtxaspec/qemu
	git -C "$D/qemu" sparse-checkout set hw/misc include/hw/misc
	git -C "$D/qemu" fetch -q --depth 1 --filter=blob:none origin "$QEMU_COMMIT" >&2
	git -C "$D/qemu" checkout -q FETCH_HEAD >&2
fi

# the calibration (100) and evaluation (1200) images, from the recipe in fetch_eval.py
[ -d "$D/data/cal100" ] && [ -d "$D/data/ev1200" ] || python3 "$HERE/fetch_eval.py" "$D/data" >&2

cat <<ENV
export YOLOV9=$D/models/yolov9-t-v22-best_320.onnx
export YOLOX=$D/models/yoloxn-v1_t41.onnx
export YOLOX_CONF=$D/models/yoloxn-v1.conf
export CAL=$D/data/cal100
export EVAL=$D/data/ev1200
export QEMU_NNA_C=$D/qemu/hw/misc/ingenic-nna.c
ENV
