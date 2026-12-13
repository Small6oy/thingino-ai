# Training guide: which model, which chip, which command

Start here to pick what to train. Numbers live in [`models/catalog.json`](../models/catalog.json) (accuracy, size, md5) and
[ogx-results.md](ogx-results.md) (timing); this page only routes you to them. Every command below is
`scripts/train-open-3class.sh <arch>` with environment variables, run on a GPU machine
(flags: [train/README.md](../train/README.md), distillation: [distillation.md](distillation.md)).

## 1. Pick by chip

| You want | Train | Why | Runtime / file |
|---|---|---|---|
| **T31** (Wyze Cam v3), shipping default | `yoloxn` | bit-exact JZDL `.bin`, ~94 ms | `ojzdl`, `model_t31.bin` |
| **T31**, one format with the T41, or a GELAN net | `yolov9n` (needs a teacher) | ReLU, so the 6-bit `--target t31` path; ~93 ms | `ogx -e mxu2`, `model.ogx` |
| **T41** (Wyze Cam v4), shipping default | `yoloxt` | shipping T41 default; `--t41-from float` export | `onna` / venus, `model_t41.bin` |
| **T41**, OGX | `yolov9n` (~41 ms) or `yolov9t` r4 `pwl` (54-71 ms) | open runtime, same `.ogx` as the T31 | `ogx -e nna`, `model.ogx` |
| T41 only, highest accuracy | `yolov9t` | SiLU + DFL; too heavy for the T31 (270-470 ms) | `ogx -e nna` |

## 2. Variants

| `--arch` | Head | Activation | Export | Fits | Start weights | Teacher |
|---|---|---|---|---|---|---|
| `yoloxn` | anchor (YOLOX) | ReLU | JZDL `.bin` (T31) + ONNX → venus (T41) | T31 | Megvii COCO | optional (`yolox_*`, `yolov9_*`) |
| `yoloxt` | anchor | ReLU | float ONNX → venus (T41) | T41 | Megvii COCO | optional |
| `mnv4n` | anchor | ReLU | as `yoloxn` | T31 (slow) | timm ImageNet | optional (not trained yet) |
| `yolov9n` | DFL | **ReLU** | `.ogx` with `--target t31` (QSUM) | T31 + T41 | scratch | **required**: `DISTILL=yolov9_m` |
| `yolov9t` | DFL | **SiLU** | `.ogx`, `--ogx-act lut` (7.4 MB, exact) or `pwl` (2.2 MB) | T41 (T31 too slow) | MIT COCO | recommended: `yolov9_m` |

Rules of thumb that decide most choices:
- **ReLU nets can use the T31's 6-bit path (`--target t31`); SiLU nets cannot.** The int16 accumulation only exists for
  ReLU / linear convs, so `--target t31` on `yolov9t` only costs accuracy ([ogx-results.md](ogx-results.md)).
  `build_model.py` picks it automatically for a ReLU net.
- **`pwl` vs `lut` only matters for SiLU.** Without distillation `pwl` loses 20-30 AP50 points; with it, `pwl` is usable and ~2x faster on the T41.
- **A teacher is cheap to reuse.** Pass `--teacher-ckpt PATH/teacher_best.pt` (e.g. a `yolov9_m` already fine-tuned on our classes) to skip the ~9.5 h teacher stage.
- **`--input 384x224`** keeps 16:9 for ~65 % of the 416x320 compute. `yolov9n` and `yolov9t` r4 use it.

## 3. Commands

```sh
scripts/train-open-3class.sh yoloxn                                                         # T31 default
scripts/train-open-3class.sh yoloxt                                                         # T41 default
INPUT=384x224 DISTILL=yolov9_m TAG=r1 scripts/train-open-3class.sh yolov9n                  # T31 + T41, OGX, ReLU
INPUT=384x224 DISTILL=yolov9_m TAG=r4 scripts/train-open-3class.sh yolov9t --ogx-act pwl    # T41, OGX, SiLU
SKIP_QUICK=1 INPUT=384x224 DISTILL=yolov9_m TAG=r2 scripts/train-open-3class.sh yolov9n --qat --qat-from train/out/<r1 run>/checkpoint.pt   # QAT round (yolov9n only)
python3 train/eval_full.py --model-dir train/out/<run>                                               # AP50 on the whole val split
```

Runs are named `open3-<arch>[-<INPUT>][-kd-<DISTILL>]-<TAG>`; a new `TAG` never resumes an old run. Outputs land in
`train/out/<run>/` (`model.ogx`, `model.onnx`, `model.conf`, `report.json`, `log.txt`, `checkpoint.pt`; the JZDL / venus
archs write `model_t31.bin`, `model_t41.onnx`, `model_t41.bin` instead).

## 4. After training

1. `report.json` has the float and host-int8 AP50 on 600 frames; run `eval_full.py` for the whole val split.
2. Time it on the camera (`ogx-t31.mips -e mxu2` / `ogx-nna.mips -e nna`, [tools/ogx/README.md](../tools/ogx/README.md)) and add the row to [ogx-results.md](ogx-results.md).
3. Add the model to `models/catalog.json` with the right `status` (defined in [models/README.md](../models/README.md): `candidate` = verified, not yet run live; `default` = what a camera should load).
4. Run `scripts/catalog_table.py --write` to refresh the table below. Put round-by-round notes in `docs/experiments/<arch>.md`, not in the reference docs.

## 5. Current models

Generated from the catalog by `scripts/catalog_table.py` (deprecated models omitted). Do not edit by hand;
`scripts/catalog_table.py --check` fails when it is stale.

<!-- catalog:begin -->
<!-- catalog:end -->
