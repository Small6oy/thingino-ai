#!/usr/bin/env bash
# Copyright (C) 2026 Thingino Project
# SPDX-License-Identifier: MIT
#
# gate.sh: the regression gate of the OGX path (converter, runtime, nn_* API, package). Run it before every commit that
# touches tools/onnx2ogx or tools/ogx.
#
#   gate.sh list                    the stages and what each one proves
#   gate.sh quick                   no models, no datasets (a few minutes): what CI runs on every pull request
#   gate.sh full                    everything, on the real models and image sets (tens of minutes): what CI runs nightly
#   gate.sh STAGE [STAGE...]        just these stages, in the order given
#
# Inputs (environment; the quick stages need none):
#   YOLOV9=model.onnx               yolov9-t-v22-best_320.onnx            (stages yolov9-*, api, fuzz)
#   YOLOX=model.onnx YOLOX_CONF=model.conf   yoloxn-v1_t41.onnx + sidecar (stages yolox, package)
#   CAL=dir EVAL=dir                calibration / evaluation images (tools/onnx2ogx/fetch_eval.py makes cal100 / ev1200).
#                                   Unset: small synthetic images are generated, which is enough for the quick stages.
#   QEMU_NNA_C=.../hw/misc/ingenic-nna.c   GPL-licensed QEMU source for the NNA oracle (never committed; see README.md).
#                                   Without it the oracle engine is skipped and the gate says so.
#   PYTHONPATH=dir                  with onnx, onnxruntime, pillow, numpy
#   LICENSE_FILE                    licence text for the yoloxn package (default: the system's Apache-2.0)
#
# Every stage runs in its own process, so one failure does not hide the others; the summary at the end lists them all and the
# exit status is non-zero if any failed. Each step inside a stage must itself fail the stage (pipefail, explicit checks).
set -eu
set -o pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
OGX=$HERE/../ogx

# ---------------------------------------------------------------------------------------------------------------- stages
STAGES_QUICK="build tables synth mx2test"
STAGES_FULL="$STAGES_QUICK yolov9-cuts yolov9-full api fuzz yolox package"

describe() {
	case $1 in
	build)       echo "the host binaries build with -Werror: plain CPU build, then the oracle build when QEMU_NNA_C is set" ;;
	tables)      echo "the SiLU table generator (Python) gives the same bytes as the compiled nnacpu.c, for the fitted table and the exact LUT" ;;
	synth)       echo "op coverage on synthetic graphs: ReLU / ReLU6 (QSUM), Sigmoid, BatchNorm folding and bias-less convs convert --strict and match the golden on every engine; unsupported ops are refused by name; bad QSUM blobs are refused at load" ;;
	mx2test)     echo "the T31 conv algorithm (im2col, the 128*sum(w) fold, padding, requant, pools) equals a naive conv on random and extreme cases (the SIMD kernel itself runs on the board)" ;;
	yolov9-cuts) echo "yolov9-t: the converter is deterministic (blob and scales byte-identical across runs and hash seeds); five graph cuts convert --strict and equal the golden on cpu, mxu2-ref and the oracle" ;;
	yolov9-full) echo "yolov9-t: the whole 208-op network gives bitwise-identical float heads on every engine, is deterministic, and the C decoder matches onnxruntime" ;;
	api)         echo "the nn_* API and multi-model contexts: nntest and ogxmulti (descriptions, bad input, interleaving, reloads, threads) on every engine" ;;
	fuzz)        echo "corrupted blobs (truncated, bad magic, bit flips) are refused or loaded, never a crash or leak, under ASan and UBSan" ;;
	yolox)       echo "yoloxn: convert --strict (QSUM default), deterministic, cpu / mxu2-ref / oracle equal the golden; nntest + fuzz" ;;
	package)     echo "yoloxn model package: build, verify (checksums, byte-identical rebuild, golden through nn_load), a tampered blob is refused, the anchor decoder matches Python" ;;
	*) return 1 ;;
	esac
}

# ---------------------------------------------------------------------------------------------------------------- helpers
QNNA=${QEMU_NNA_C:-}
if [ -n "$QNNA" ] && [ ! -f "$QNNA" ]; then
	echo "gate: QEMU_NNA_C=$QNNA does not exist" >&2
	exit 2
fi
if [ -n "$QNNA" ]; then ENGINES="cpu mxu2-ref oracle"; else ENGINES="cpu mxu2-ref"; fi

say() { echo "== $1"; }
need_var() { # the stage needs an input the caller did not give
	eval "v=\${$1:-}"
	[ -n "$v" ] || { echo "gate: $2 needs $1 (see the header of gate.sh)" >&2; return 1; }
}
need_images() {
	if [ -z "${CAL:-}" ] || [ -z "${EVAL:-}" ]; then
		[ -d "$W/synthetic/cal" ] || python3 - "$W/synthetic" <<'PY'
# small structured images (upsampled noise: edges at several scales), two disjoint seeded sets
import sys, os
import numpy as np
from PIL import Image
root = sys.argv[1]
for name, seed, n in (('cal', 1, 8), ('eval', 2, 6)):
    os.makedirs(f'{root}/{name}')
    rng = np.random.default_rng(seed)
    for i in range(n):
        img = sum(np.kron(rng.random((s, s, 3)), np.ones((128 // s, 128 // s, 1))) for s in (4, 8, 16, 32)) / 4
        Image.fromarray((img * 255).astype(np.uint8)).save(f'{root}/{name}/{i:02d}.png')
PY
		CAL=$W/synthetic/cal; EVAL=$W/synthetic/eval
	fi
}
# convert.py wrapper: fails the stage on any error; $1 = in.onnx, $2 = out.ogx, rest to convert.py
convert() { _in=$1; _out=$2; shift 2; python3 "$HERE/convert.py" "$_in" "$_out" --cal "$CAL" --eval "$EVAL" "$@"; }
# compare two files that must be byte-identical (determinism) or fail with $3
same() { cmp "$1" "$2" || { echo "$3"; return 1; }; }
# the model input image: first evaluation image, as the model wants it (one .rgb file)
make_image() { # $1 = out.rgb, $2 = optional model.onnx (sets the input size)
	python3 - "$HERE" "$1" "$EVAL" "${2:-}" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
import quant
if sys.argv[4]:
    import onnx
    quant.set_input(onnx.load(sys.argv[4]))
quant.load_dir(sys.argv[3])[0].tofile(sys.argv[2])
PY
}
# ogx_cmp.py: the C engine's tensors against the NumPy golden, "0 of N differ" per tensor
cmp_engines() { # $1 = blob, $2 = image
	for E in $ENGINES; do
		python3 -I "$HERE/ogx_cmp.py" -e "$E" "$1" "$OGX/ogx" "$2" 2>&1 | grep -E "vs golden|rror"
	done
}
# a binary's last line must contain $2, else the stage fails with "$3"
expect_last() { tail -n 1 | grep "$1" >/dev/null || { echo "$2"; return 1; }; }
build_ogx() { # make in tools/ogx, with the oracle when it is available
	if [ -n "$QNNA" ]; then make -s -C "$OGX" ORACLE=1 QEMU_NNA_C="$QNNA" "$@"; else make -s -C "$OGX" "$@"; fi
}

# yolov9-t profile: the five cuts of the body and the six raw head tensors (all names of the one model this gate knows)
Y9_CUTS="/m/model.0/act/Mul_output_0 /m/model.2/cv4/act/Mul_output_0 /m/model.3/cv1/act/Mul_output_0 /m/model.4/cv4/act/Mul_output_0 /m/model.22/cv5/act/Mul_output_0"
Y9_HEADS=$(for L in 0 1 2; do printf "/m/model.29/cv2.$L/cv2.$L.2/Conv_output_0 /m/model.29/cv3.$L/cv3.$L.2/Conv_output_0 "; done)
Y9_ACT=pwl

# the whole yolov9 network and one cut, converted once per gate run and shared by the stages that need them
y9_blobs() {
	[ -f "$W/full.ogx" ] && return 0
	need_var YOLOV9 "yolov9 stages"
	need_images
	say "yolov9-t whole network (heads) and the multi-model cut"
	convert "$YOLOV9" "$W/full.ogx" --until $Y9_HEADS --scales "$W/y9_scales.json" --act $Y9_ACT --check 1 --strict | grep -E "worst conv|head convs|ops,"
	convert "$YOLOV9" "$W/cut.ogx" --until /m/model.22/cv5/act/Mul_output_0 --scales "$W/y9_scales.json" --act $Y9_ACT >/dev/null
	make_image "$W/img.rgb"
}

# ---------------------------------------------------------------------------------------------------------------- stage bodies
stage_build() {
	say "plain CPU build (as ogx.mips)"
	make -s -B -C "$OGX" ogx ogxmulti
	if [ -n "$QNNA" ]; then
		say "oracle build"
		make -s -B -C "$OGX" ORACLE=1 QEMU_NNA_C="$QNNA" ogx
	else
		echo "skipped: oracle build (QEMU_NNA_C not set)"
	fi
}

stage_tables() {
	python3 -I "$HERE/silu_table.py" | tail -n 1
	python3 -I "$HERE/silu_cmp.py" "$W" | tail -n 1
}

stage_synth() {
	need_images
	build_ogx ogx
	python3 "$HERE/synth_test.py" "$CAL" "$EVAL" "$OGX/ogx" "$(echo "$ENGINES" | tr ' ' ',' | sed 's/mxu2-ref,\{0,1\}//; s/,$//')" | tail -n 18
	make -s -C "$OGX" ogxdec
	python3 "$HERE/decl_test.py" "$OGX/ogxdec" | tail -n 2
	python3 "$HERE/rv_test.py" "$OGX/ogx" | tail -n 2
}

stage_mx2test() {
	make -s -B -C "$OGX" mx2test
	"$OGX/mx2test" 1500 | grep " 0 differ" >/dev/null || { echo "mx2test FAILED"; return 1; }
	echo "mx2test ok (portable)"
}

stage_yolov9_cuts() {
	need_var YOLOV9 "yolov9 stages"; need_images
	build_ogx ogx
	say "converter determinism (same inputs -> byte-identical blob; the second run recalibrates from scratch)"
	U1=$(echo "$Y9_CUTS" | cut -d' ' -f1)
	PYTHONHASHSEED=1 convert "$YOLOV9" "$W/d1.ogx" --until $U1 --scales "$W/d1.json" --act $Y9_ACT >/dev/null
	PYTHONHASHSEED=12345 convert "$YOLOV9" "$W/d2.ogx" --until $U1 --scales "$W/d2.json" --act $Y9_ACT >/dev/null
	same "$W/d1.ogx" "$W/d2.ogx" "converter is NOT deterministic (blob)"
	same "$W/d1.json" "$W/d2.json" "calibration is NOT deterministic (scales)"
	echo "deterministic: $(sha256sum < "$W/d1.ogx" | cut -c1-16) (blob and scales)"
	for U in $Y9_CUTS; do
		say "cut $U"
		convert "$YOLOV9" "$W/m.ogx" --until $U --scales "$W/y9_scales.json" --act $Y9_ACT --check 2 --strict | grep -E "worst conv|SQNR|ops,"
		make_image "$W/img.rgb"
		cmp_engines "$W/m.ogx" "$W/img.rgb"
	done
}

stage_yolov9_full() {
	y9_blobs
	cmp_engines "$W/full.ogx" "$W/img.rgb"
	PYTHONHASHSEED=777 convert "$YOLOV9" "$W/full2.ogx" --until $Y9_HEADS --scales "$W/full2.json" --act $Y9_ACT >/dev/null
	same "$W/full.ogx" "$W/full2.ogx" "full-network blob is NOT deterministic"
	echo "full network deterministic: $(sha256sum < "$W/full.ogx" | cut -c1-16)"
	make -s -C "$OGX" ogxdec
	python3 "$HERE/dec_test.py" "$YOLOV9" "$EVAL" "$OGX/ogxdec" 20 | tail -n 2
}

stage_api() {
	y9_blobs
	build_ogx ogxmulti
	for E in $ENGINES; do
		[ "$E" = mxu2-ref ] && continue
		"$OGX/ogxmulti" -e "$E" "$W/img.rgb" "$W/full.ogx" "$W/cut.ogx" 2>&1 | tail -n 2
		"$OGX/ogxmulti" -e "$E" "$W/img.rgb" "$W/full.ogx" "$W/cut.ogx" 2>&1 | grep "interleaved x3: 0 outputs differ" >/dev/null || { echo "ogxmulti $E FAILED"; return 1; }
	done
	build_ogx -B nntest
	for E in $ENGINES; do
		"$OGX/nntest" -e "$E" "$W/img.rgb" "$W/full.ogx" "$W/cut.ogx" 2>&1 | expect_last "nntest ok" "nntest $E FAILED"
	done
	echo "nntest ok ($ENGINES)"
}

stage_fuzz() {
	y9_blobs
	make -s -B -C "$OGX" nntest-asan
	for E in cpu mxu2-ref; do
		"$OGX/nntest-asan" -e "$E" -F "$W/img.rgb" "$W/cut.ogx" 2>&1 | grep -E "^fuzz:|nntest ok|ERROR|SUMMARY|FAIL" | tee "$W/fuzz.txt"
		grep -q "nntest ok" "$W/fuzz.txt" && ! grep -qE "ERROR|SUMMARY|FAIL" "$W/fuzz.txt" || { echo "nntest-asan $E FAILED"; return 1; }
	done
}

stage_yolox() {
	need_var YOLOX "yolox stages"; need_images
	build_ogx ogx
	say "yoloxn: convert --strict (QSUM act 6 for ReLU / linear convs)"
	PYTHONHASHSEED=1 convert "$YOLOX" "$W/y.ogx" --scales "$W/s.json" --check 2 --strict | grep -E "qsum:|worst conv|head convs|ops,"
	PYTHONHASHSEED=12345 convert "$YOLOX" "$W/y2.ogx" --scales "$W/s2.json" >/dev/null
	same "$W/y.ogx" "$W/y2.ogx" "yoloxn converter is NOT deterministic (blob)"
	same "$W/s.json" "$W/s2.json" "yoloxn converter is NOT deterministic (scales)"
	echo "deterministic: $(sha256sum < "$W/y.ogx" | cut -c1-16) (blob and scales, recalibrated)"
	make_image "$W/img.rgb" "$YOLOX"
	cmp_engines "$W/y.ogx" "$W/img.rgb"
	make -s -C "$OGX" nntest
	for E in cpu mxu2-ref; do
		"$OGX/nntest" -e "$E" "$W/img.rgb" "$W/y.ogx" 2>&1 | expect_last "nntest ok" "nntest $E FAILED"
	done
	echo "nntest ok (yoloxn: cpu, mxu2-ref)"
	"$OGX/nntest" -e cpu -F "$W/img.rgb" "$W/y.ogx" 2>&1 | grep -E "fuzz:|no crash" | sed -n 1p
}

stage_package() {
	need_var YOLOX "package stage"; need_var YOLOX_CONF "package stage"; need_images
	LICENSE_FILE=${LICENSE_FILE:-/usr/share/common-licenses/Apache-2.0}
	make -s -C "$OGX" nntest ogxdec
	python3 "$HERE/mkpackage.py" build --onnx "$YOLOX" --conf "$YOLOX_CONF" --cal "$CAL" --eval "$EVAL" --license "$LICENSE_FILE" --out "$W/pkg" | tail -n 1
	python3 "$HERE/mkpackage.py" verify "$W/pkg" --cal "$CAL" --nntest "$OGX/nntest" | tail -n 1
	# a tampered blob must be caught even with SHA256SUMS regenerated to match: that is what the byte-identical rebuild is for
	cp -r "$W/pkg" "$W/pkg2"
	printf '\001' | dd of="$W/pkg2/targets/ogx/model.ogx" bs=1 seek=100000 conv=notrunc 2>/dev/null
	(cd "$W/pkg2" && find . -type f ! -name SHA256SUMS | sed 's|^\./||' | sort | xargs sha256sum > SHA256SUMS)
	if python3 "$HERE/mkpackage.py" verify "$W/pkg2" --cal "$CAL" --nntest "$OGX/nntest" >/dev/null 2>&1; then echo "tampered package passed verify"; return 1; fi
	echo "tampered package refused"
	python3 "$HERE/dec5_test.py" "$YOLOX" "$YOLOX_CONF" "$EVAL" "$OGX/ogxdec" 20 | tail -n 2
}

# ---------------------------------------------------------------------------------------------------------------- driver
if [ "${GATE_STAGE:-}" ]; then	# child: run one stage in this process (set -e is active here, which it would not be inside `if stage`)
	W=$GATE_W
	"stage_$(echo "$GATE_STAGE" | tr - _)"
	exit 0
fi

case ${1:-} in
list|"")
	for s in $STAGES_FULL; do printf '%-12s %s\n' "$s" "$(describe "$s")"; done
	echo; echo "quick = $STAGES_QUICK"; echo "full  = $STAGES_FULL"
	exit 0 ;;
quick) set -- $STAGES_QUICK ;;
full)  set -- $STAGES_FULL ;;
esac
for s in "$@"; do describe "$s" >/dev/null || { echo "gate: unknown stage '$s' (gate.sh list)" >&2; exit 2; }; done

W=$(mktemp -d)
trap 'rm -rf "$W"' EXIT
export GATE_W=$W
SUMMARY=""
RC=0
for s in "$@"; do
	echo; echo "######## $s: $(describe "$s")"
	T0=$(date +%s)
	if GATE_STAGE=$s CAL="${CAL:-}" EVAL="${EVAL:-}" bash "$0"; then R=PASS; else R=FAIL; RC=1; fi
	SUMMARY="$SUMMARY$(printf '\n  %-4s %-12s %4ds' "$R" "$s" $(( $(date +%s) - T0 )))"
done
echo; echo "######## summary$SUMMARY"
[ "$RC" = 0 ] && echo "GATE OK" || echo "GATE FAILED"
exit $RC
