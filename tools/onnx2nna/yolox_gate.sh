#!/bin/sh
# Copyright (C) 2026 Thingino Project
# SPDX-License-Identifier: MIT
# Regression gate for the yoloxn (ReLU / anchor-head) path: yolox_gate.sh model.onnx model.conf caldir evaldir
# convert --strict (clamp-chain fusion, ReLU/linear tables, pad_x, depthwise, ConvTranspose), C cpu and NNA oracle
# == golden, the C anchor decode == Python. Needs tools/onna/ogx built with ORACLE=1 (gate.sh does that).
set -eu
ONNX=$1; CONF=$2; CAL=$3; EVAL=$4
HERE=$(cd "$(dirname "$0")" && pwd)
ONNA=$HERE/../onna
W=$(mktemp -d)
echo "== yoloxn: convert --strict"
PYTHONHASHSEED=1 python3 "$HERE/convert.py" "$ONNX" "$W/y.ogx" --cal "$CAL" --eval "$EVAL" --scales "$W/s.json" --check 2 --strict | grep -E "worst conv|head convs|ops,"
PYTHONHASHSEED=12345 python3 "$HERE/convert.py" "$ONNX" "$W/y2.ogx" --cal "$CAL" --eval "$EVAL" --scales "$W/s2.json" >/dev/null
cmp "$W/y.ogx" "$W/y2.ogx" && cmp "$W/s.json" "$W/s2.json" || { echo "yoloxn converter is NOT deterministic"; exit 1; }
echo "deterministic: $(sha256sum < "$W/y.ogx" | cut -c1-16) (blob and scales, recalibrated)"
python3 - "$HERE" "$W" "$EVAL" "$ONNX" <<'PY'
import sys, onnx
sys.path.insert(0, sys.argv[1])
import quant
quant.set_input(onnx.load(sys.argv[4]))
quant.load_dir(sys.argv[3])[0].tofile(sys.argv[2] + '/img.rgb')
PY
for E in cpu oracle; do
	python3 -I "$HERE/ogx_cmp.py" -e $E "$W/y.ogx" "$ONNA/ogx" "$W/img.rgb" 2>&1 | grep -E "vs golden|rror"
done
"$ONNA/nntest" "$W/img.rgb" "$W/y.ogx" 2>&1 | tail -n 1 | grep -q "nntest ok" || { echo "nntest FAILED"; exit 1; }
echo "nntest ok (yoloxn)"
make -s -C "$ONNA" ogxdec5
python3 "$HERE/dec5_test.py" "$ONNX" "$CONF" "$EVAL" "$ONNA/ogxdec5" 20 | tail -n 2
rm -rf "$W"
echo "YOLOX GATE OK"
