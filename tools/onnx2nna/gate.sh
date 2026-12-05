#!/bin/sh
# Copyright (C) 2026 Thingino Project
# SPDX-License-Identifier: MIT
# Regression gate for the OGX path (run before every commit):
#   1. silu_table self-test and silu_cmp: Python == compiled nnacpu.c (PWL table and exact LUT)
#   2. for each --until cut: convert --strict (per-layer converter error, copy ops exact), then
#      ogx_cmp: C -e cpu == golden, C -e oracle -c (NNA engine) == golden
#   FULL=1 adds the whole network with the six float head outputs (bitwise) and the C decode test.
#   gate.sh model.onnx caldir evaldir [env: CUTS="t1 t2 ..." ACT=pwl|lut SCALES=file QEMU_NNA_C=...
#                                         PYTHONPATH=dir-with-onnx,onnxruntime,PIL]
#   Calibrates once (scale table saved, shared by every cut and by evalsim.py --scales).
set -eu
ONNX=$1; CAL=$2; EVAL=$3
ACT=${ACT:-pwl}
HERE=$(cd "$(dirname "$0")" && pwd)
ONNA=$HERE/../onna
# a cut is one tensor or several joined with "+" (several model outputs)
CUTS=${CUTS:-"/m/model.0/act/Mul_output_0 /m/model.2/cv4/act/Mul_output_0 /m/model.3/cv1/act/Mul_output_0 /m/model.4/cv4/act/Mul_output_0 /m/model.22/cv5/act/Mul_output_0"}
QNNA=${QEMU_NNA_C:-$HOME/gitprojects/qemu/hw/misc/ingenic-nna.c}
W=$(mktemp -d)
SCALES=${SCALES:-$W/scales.json}
echo "== 1. silu_table, silu_cmp"
python3 -I "$HERE/silu_table.py" | tail -n 1
python3 -I "$HERE/silu_cmp.py" "$W" | tail -n 1
echo "== converter determinism (#2367: same inputs -> byte-identical blob; second run recalibrates from scratch)"
U1=$(echo "$CUTS" | cut -d' ' -f1)
PYTHONHASHSEED=1 python3 "$HERE/convert.py" "$ONNX" "$W/d1.ogx" --until $(echo "$U1" | tr "+" " ") --cal "$CAL" --eval "$EVAL" --scales "$W/d1.json" --act $ACT >/dev/null
PYTHONHASHSEED=12345 python3 "$HERE/convert.py" "$ONNX" "$W/d2.ogx" --until $(echo "$U1" | tr "+" " ") --cal "$CAL" --eval "$EVAL" --scales "$W/d2.json" --act $ACT >/dev/null
cmp "$W/d1.ogx" "$W/d2.ogx" || { echo "converter is NOT deterministic (blob)"; exit 1; }
cmp "$W/d1.json" "$W/d2.json" || { echo "calibration is NOT deterministic (scales)"; exit 1; }
echo "deterministic: $(sha256sum < "$W/d1.ogx" | cut -c1-16) (blob and scales)"
rm -f "$W"/d1.* "$W"/d2.*
echo "== build ogx (plain CPU build, as ogx.mips; then with the oracle)"
make -s -B -C "$ONNA" ogx ogxmulti
make -s -B -C "$ONNA" ORACLE=1 QEMU_NNA_C="$QNNA" ogx
for U in $CUTS; do
	echo "== cut $U"
	python3 "$HERE/convert.py" "$ONNX" "$W/m.ogx" --until $(echo "$U" | tr "+" " ") --cal "$CAL" --eval "$EVAL" --scales "$SCALES" --act $ACT --check 2 --strict | grep -E "worst conv|SQNR|ops,"
	python3 - "$HERE" "$W" "$EVAL" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
import quant
quant.load_dir(sys.argv[3])[0].tofile(sys.argv[2] + '/img.rgb')
PY
	for E in cpu mxu2-ref oracle; do
		python3 -I "$HERE/ogx_cmp.py" -e $E "$W/m.ogx" "$ONNA/ogx" "$W/img.rgb" 2>&1 | grep -E "vs golden|rror"
	done
done
echo "== op coverage on synthetic graphs (ReLU6 both Clip forms, Sigmoid, BatchNorm fold; named refusals)"
python3 "$HERE/synth_test.py" "$CAL" "$EVAL" "$ONNA/ogx" cpu,oracle | tail -n 18
if [ "${FULL:-0}" = 1 ]; then
	# the whole network: six raw float head outputs (A_HEAD) bitwise on both engines, then the C decode
	# against onnxruntime and the real integer pipeline end to end (set HEADS="six tensors" for other models)
	HEADS=${HEADS:-$(for L in 0 1 2; do printf "/m/model.29/cv2.$L/cv2.$L.2/Conv_output_0 /m/model.29/cv3.$L/cv3.$L.2/Conv_output_0 "; done)}
	echo "== full network heads"
	python3 "$HERE/convert.py" "$ONNX" "$W/full.ogx" --until $HEADS --cal "$CAL" --eval "$EVAL" --scales "$SCALES" --act $ACT --check 1 --strict | grep -E "worst conv|head convs|ops,"
	python3 - "$HERE" "$W" "$EVAL" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
import quant
quant.load_dir(sys.argv[3])[0].tofile(sys.argv[2] + '/img.rgb')
PY
	for E in cpu mxu2-ref oracle; do
		python3 -I "$HERE/ogx_cmp.py" -e $E "$W/full.ogx" "$ONNA/ogx" "$W/img.rgb" 2>&1 | grep -E "vs golden|rror"
	done
	PYTHONHASHSEED=777 python3 "$HERE/convert.py" "$ONNX" "$W/full2.ogx" --until $HEADS --cal "$CAL" --eval "$EVAL" --scales "$W/full2.json" --act $ACT >/dev/null
	cmp "$W/full.ogx" "$W/full2.ogx" || { echo "full-network blob is NOT deterministic"; exit 1; }
	echo "full network deterministic: $(sha256sum < "$W/full.ogx" | cut -c1-16)"
	make -s -C "$ONNA" ogxdec
	python3 "$HERE/dec_test.py" "$ONNX" "$EVAL" "$ONNA/ogxdec" 20 | tail -n 2
	# multi-model: the whole network + a cut in one process, interleaved, then 12 load/run/free cycles
	python3 "$HERE/convert.py" "$ONNX" "$W/cut.ogx" --until /m/model.22/cv5/act/Mul_output_0 --cal "$CAL" --eval "$EVAL" --scales "$SCALES" --act $ACT >/dev/null
	make -s -C "$ONNA" ORACLE=1 QEMU_NNA_C="$QNNA" ogxmulti
	for E in cpu oracle; do
		"$ONNA/ogxmulti" -e $E "$W/img.rgb" "$W/full.ogx" "$W/cut.ogx" 2>&1 | tail -n 2
		"$ONNA/ogxmulti" -e $E "$W/img.rgb" "$W/full.ogx" "$W/cut.ogx" 2>&1 | grep -q "interleaved x3: 0 outputs differ" || { echo "ogxmulti $E FAILED"; exit 1; }
	done
	# the nn_* API (nn.h): descriptions, outputs == ogx.h, bad input fails cleanly, interleaved, reloads
	make -s -B -C "$ONNA" ORACLE=1 QEMU_NNA_C="$QNNA" nntest
	for E in cpu mxu2-ref oracle; do
		"$ONNA/nntest" -e $E "$W/img.rgb" "$W/full.ogx" "$W/cut.ogx" 2>&1 | tail -n 1 | grep -q "nntest ok" || { echo "nntest $E FAILED"; exit 1; }
	done
	echo "nntest ok (cpu, oracle)"
	# corrupted blobs (truncations, bad magic, bit flips) under ASan + UBSan: refused or loaded, never a crash or a leak
	make -s -B -C "$ONNA" nntest-asan
	for E in cpu mxu2-ref; do
		"$ONNA/nntest-asan" -e $E -F "$W/img.rgb" "$W/cut.ogx" 2>&1 | grep -E "^fuzz:|nntest ok|ERROR|SUMMARY|FAIL" | tee "$W/fuzz.txt"
		grep -q "nntest ok" "$W/fuzz.txt" && ! grep -qE "ERROR|SUMMARY|FAIL" "$W/fuzz.txt" || { echo "nntest-asan $E FAILED"; exit 1; }
	done
fi
if [ -n "${YOLOX:-}" ]; then   # YOLOX="model.onnx model.conf": also the yoloxn path (yolox_gate.sh)
	set -- $YOLOX
	"$HERE/yolox_gate.sh" "$1" "$2" "$CAL" "$EVAL"
fi
rm -rf "$W"
echo "GATE OK"
