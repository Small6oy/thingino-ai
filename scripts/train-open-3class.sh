#!/usr/bin/env bash
# Fine-tune the openly licensed detectors for three classes: person, pet, vehicle (no package).
# For a GPU machine. Every model it makes starts from Apache-2.0 or MIT weights and open data only,
# so the results can be published.
#
# Usage: scripts/train-open-3class.sh [yoloxn|yoloxt|yolov9t|yolov9n|mnv4n|both] [extra build_model.py options...]
#   yoloxn  YOLOX-Nano (Megvii, Apache-2.0), the default and first choice
#   yoloxt  YOLOX-Tiny (Megvii, Apache-2.0; width 0.375, dense 3x3, T41-oriented). Its T41 model is
#           exported from the float stage (--t41-from float, docs/pretrained.md) unless you pass
#           --t41-from yourself
#   yolov9t YOLOv9-T (WongKinYiu / MultimediaTechLab YOLO, MIT; float ONNX -> .ogx for T31 + T41)
#   yolov9n native YOLOv9-style (GELAN, DFL) ReLU net sized for the T31 (0.94M params; from scratch, so
#           use DISTILL=yolov9_m): float -> ONNX -> OGX with --target t31 (6-bit QSUM path)
#   mnv4n   MobileNetV4-conv-small-0.5 (timm, Apache-2.0) + YOLOX-Nano neck/heads
#   both    yoloxn, then mnv4n
# e.g.  scripts/train-open-3class.sh
#       scripts/train-open-3class.sh both --coco-root /data/coco2017 --device cuda
#       SKIP_QUICK=1 scripts/train-open-3class.sh yoloxn --epochs 40
#       INPUT=384x224 scripts/train-open-3class.sh yoloxn   # 16:9 input, ~40 % faster on the T31
#       DISTILL=yolox_s scripts/train-open-3class.sh yoloxn  # learn from a bigger YOLOX (docs/distillation.md)
#       DISTILL=float scripts/train-open-3class.sh yoloxn    # the float net teaches its quantised self
#       DISTILL=yolov9_m scripts/train-open-3class.sh yolov9t  # learn from MIT YOLOv9-M (or yolov9_s / yolov9_c)
#       INPUT=448x256 DISTILL=yolov9_m TAG=r3 scripts/train-open-3class.sh yoloxn  # YOLOv9-M teaches the T31 yoloxn
#         (add --teacher-ckpt PATH/teacher_best.pt to reuse a YOLOv9-M already fine-tuned on our classes)
#
# Run names: open3-<arch>[-<INPUT>][-kd-<DISTILL>]-<TAG> (TAG default r2 = round 2, 2026-11-26), so a new
# round never resumes an older run of the same name. Set TAG=... for another round.
#
# For each model it runs build_model.py --quick first (~10 min: catches setup problems before the
# long run), then the full build: a float fine-tune re-learns around the T31 changes
# (ReLU, 3x3 stem, no SPP; 80 epochs since round 2: 20 stopped while still improving), then
# quantisation-aware training (30 epochs), then both exports. With DISTILL=yolox_*: a teacher stage first.
# Untrained, these models score AP50 ~0 on the camera: the fine-tune is what makes them work.
# Same command again = resume. Results: train/out/<run>/ (model_t31.bin, model_t41.onnx,
# model_t41.bin when Docker on x86-64 is available, report.json, log.txt, checkpoint.pt).
set -euo pipefail

here=$(cd "$(dirname "$0")/.." && pwd)
which=${1:-yoloxn}
[ $# -gt 0 ] && shift
case "$which" in
  yoloxn) archs=(yoloxn) ;;
  yoloxt) archs=(yoloxt) ;;
  yolov9t) archs=(yolov9t) ;;
  yolov9n) archs=(yolov9n) ;;
  mnv4n) archs=(mnv4n) ;;
  both) archs=(yoloxn mnv4n) ;;
  *) echo "usage: $0 [yoloxn|yoloxt|yolov9t|yolov9n|mnv4n|both] [build_model.py options...]" >&2; exit 2 ;;
esac

classes=person,pet,vehicle
size=()
suffix=
if [ -n "${INPUT:-}" ]; then
  size=(--input "$INPUT")
  suffix=-$INPUT
fi
kd=()
if [ -n "${DISTILL:-}" ] && [ "$DISTILL" != none ]; then
  kd=(--distill "$DISTILL")
  suffix=$suffix-kd-$DISTILL
fi
suffix=$suffix-${TAG:-r2}
py=${PYTHON:-python3}
cd "$here/train"

for arch in "${archs[@]}"; do
  name=open3-$arch$suffix
  t41=()
  if [ "$arch" = yoloxt ] && [[ " $* " != *" --t41-from "* ]]; then
    t41=(--t41-from float)
  fi
  if [ -z "${SKIP_QUICK:-}" ] && [ ! -f "out/$name/report.json" ] && [ ! -f "out/$name-quick/report.json" ]; then
    echo "=== $arch: quick smoke test ($classes)"
    "$py" build_model.py --quick --arch "$arch" --classes "$classes" ${size[@]+"${size[@]}"} ${kd[@]+"${kd[@]}"} ${t41[@]+"${t41[@]}"} --name "$name-quick" "$@"
  fi
  echo "=== $arch: full build ($classes)"
  "$py" build_model.py --arch "$arch" --classes "$classes" ${size[@]+"${size[@]}"} ${kd[@]+"${kd[@]}"} ${t41[@]+"${t41[@]}"} --name "$name" "$@"
  if [ "$arch" = yolov9t ] || [ "$arch" = yolov9n ]; then
    echo "=== $arch: done. Send us train/out/$name/ (model.onnx, model.ogx, model.conf, report.json, log.txt, checkpoint.pt)"
  else
    echo "=== $arch: done. Send us train/out/$name/ (model_t31.bin, model_t41.onnx, model_t41.bin, report.json, log.txt, checkpoint.pt)"
  fi
done
