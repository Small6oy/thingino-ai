#!/bin/sh
# Copyright (C) 2026 Thingino Project
# SPDX-License-Identifier: MIT
# Regression gate for the OGX path (run before every commit):
#   1. silu_table self-test and silu_cmp: Python == compiled nnacpu.c (PWL table and exact LUT)
#   2. for each --until cut: convert --strict (per-layer converter error, copy ops exact), then
#      ogx_cmp: C -e cpu == golden, C -e oracle -c (NNA engine) == golden
#   gate.sh model.onnx imgdir... [env: CUTS="t1 t2 ..." QEMU_NNA_C=... PYTHONPATH=dir-with-onnx,onnxruntime,PIL]
set -eu
ONNX=$1; shift
HERE=$(cd "$(dirname "$0")" && pwd)
ONNA=$HERE/../onna
CUTS=${CUTS:-"/m/model.0/act/Mul_output_0 /m/model.2/cv4/act/Mul_output_0 /m/model.3/cv1/act/Mul_output_0 /m/model.4/cv4/act/Mul_output_0"}
QNNA=${QEMU_NNA_C:-$HOME/gitprojects/qemu/hw/misc/ingenic-nna.c}
W=$(mktemp -d)
echo "== 1. silu_table, silu_cmp"
python3 -I "$HERE/silu_table.py" | tail -n 1
python3 -I "$HERE/silu_cmp.py" "$W" | tail -n 1
echo "== build ogx (oracle)"
make -s -C "$ONNA" ORACLE=1 QEMU_NNA_C="$QNNA" ogx
for U in $CUTS; do
	echo "== cut $U"
	python3 "$HERE/convert.py" "$ONNX" "$W/m.ogx" --until "$U" --images "$@" --check 2 --strict | grep -E "worst conv|SQNR|ops,"
	python3 - "$HERE" "$W" "$@" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
import quant
c, e = quant.load_images(sys.argv[3:], 100)
e[0].tofile(sys.argv[2] + '/img.rgb')
PY
	for E in cpu oracle; do
		python3 -I "$HERE/ogx_cmp.py" -e $E "$W/m.ogx" "$ONNA/ogx" "$W/img.rgb" 2>&1 | grep -E "vs golden|rror"
	done
done
rm -rf "$W"
echo "GATE OK"
