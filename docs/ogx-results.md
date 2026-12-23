# OGX: measurements and limits

What was measured, on which board and model, and how to repeat it. Everything here is bit-exact against the host
`-e cpu` run unless a row says otherwise; times are milliseconds per frame with the camera's own NN user stopped (two NNA
users wedge the chip; stop the camera daemons first and restore them afterwards, see `tools/ogx/ogxrun.sh`). Numbers
come from the PR #105 test runs on a T110 board and on Wyze Cam v3 (T31) and v4 (T41) units.

## Models
| Model | Source | Licence | Notes |
|---|---|---|---|
| yoloxn v1 | release `model-yoloxn-v1` (float ONNX, 416x320, 0.354 GMAC, 4 classes, anchor heads) | Apache-2.0 | the reference package |
| yoloxt v1 | `model-yoloxt-t41-v1` (float ONNX, ReLU) | not checked here | converts as is with `--strict` (84 convs) |
| yolov9-t (208-op fixture) | `dbro/frigate-detector-edgetpu-yolo9` v2.2, 320x320 (SiLU, DFL decode) | unverified | test model for the SiLU path and the kernel history below (the "yolov9-t" 281 ms / 95.7% recall figures); not shipped, not a Thingino model, replaced by the trained yolov9t rows |
| yolov9t r2 / r3 / r4 | our trained `--arch yolov9t`, person / pet / vehicle, 280 ops, 7.4 MB (`lut`) or 2.2 MB (`pwl`); r2 / r3 at 416x320, r3 and r4 distilled from YOLOv9-M, r4 at 384x224 (0.80 GMAC) ([pretrained.md](pretrained.md)) | MIT | `ogx/detect-yolov9t-person-pet-vehicle-416x320/v1` (r2), `/v2` (r3), `ogx/detect-yolov9t-person-pet-vehicle-384x224/v1` (r4) |
| rv_e90 v1 | dense 3x3 ReLU net with two anchor-free heads, trained outside this repository; 384x224 and 224x128, 1.41M weights, 301 MMAC at 384x224, 31 ops, 1.4 MB ([experiments/rv.md](experiments/rv.md)) | CC BY-NC-SA 4.0 | T31 only: `-e nna` refuses the 4x4 first conv |

## T41 (NNA), network time
Repeat: `tools/ogx/ogxrun.sh` / `yoloxrun.sh` (`ogx-nna.mips -e nna -T -n 20`; `-c` checks every fused requant against the CPU one); the whole chain in one process with `pipeline.mips -e nna -d dfl` (DFL heads) or `-d anchor` (yoloxn heads), `--conf` for the score threshold.

| Model | Board | OGX (ms) | Prior `act 3` (ms) | onnaq on the venus `.bin` |
|---|---|---|---|---|
| yoloxn v1 | T110 | **32.2** | 50.2 | 55.4 avg |
| yoloxn v1 | Wyze Cam v4 | — | 50.1 | 55.4 avg (44.5 best) |
| yoloxt v1 | Wyze Cam v4 | **57.3** | 86.2 | 100.6 avg (67.1 best) |
| yolov9t r3, `lut` (trained, 416x320) | Wyze Cam v4 | **236–252** (185–288 across runs) | — | no `.bin` |
| yolov9t r2, `pwl` (trained, 416x320) | Wyze Cam v4 | **82–124** | — | no `.bin` (loses 20-30 AP50, see [pretrained.md](pretrained.md)) |
| yolov9t r3, `pwl` (distilled, 416x320; re-exported from the r3 ONNX) | Wyze Cam v4 | **84–118** (three runs, 84.5 / 84.3 / 117.6) | — | no `.bin` |
| yolov9t r4, `pwl` (distilled, 384x224, 0.80 GMAC) | Wyze Cam v4 | **54–71** (three runs, 54.1 / 56.1 / 71.5, interleaved with r3 `pwl`) | — | no `.bin` |
| yolov9t r4, `lut` (distilled, 384x224) | Wyze Cam v4 | **125–157** (two runs, same session as `yoloxn` 69–72 and r2 `lut` 214–241) | — | no `.bin` |
| yolov9n r2 QAT (384x224, 129 convs, `lut`) | Wyze Cam v4 | **36.8 ms** mean (`-T -n 12`); full chain `pipeline -e nna -d dfl` **40.9 ms** median (nn_run 36.9, resize 3.7, decode 0.3) | — | no `.bin` |

One process, yoloxn on the T110 (`pipeline -e nna`: NV12 640x360 -> RGB 416x320 `ojzdl_resize_nv12` 3.3 ms + `nn_run` + decode 2.1 ms, measured before the decoder skipped below-threshold anchors, see [experiments/ogx-kernels.md](experiments/ogx-kernels.md)):
**37.5 ms median per frame** (was 55.5 ms before QSUM became the default).

ReLU and linear convs now always emit QSUM (`act 6`, [ogx-format.md](ogx-format.md)), letting the T41 NNA requantize inside the engine
like the venus runtime (and vectorized via exact reciprocals on the T31 MXU2).

## T31 (MXU2), Wyze Cam v3
Repeat: `ogx-t31.mips -e mxu2 -T -n 12 model.ogx input.rgb out` (`-TT` per op) against `ojzdlrun.mips -n 20 [-t] model.bin input.rgb out`, same minute, `/etc/init.d/S31raptor stop` first.

| Model | OGX `-e mxu2` | ojzdl on the shipped `.bin` | Ratio |
|---|---|---|---|
| yoloxn v1 (`--target t31`, 6-bit PTQ) | **95.7–96.9 ms mean** (96.3 ms min steady; 133.4 ms w/ `OGX_NODADDS=1`) | **93.7 min / 94.7 avg** | **1.01–1.02x** |
| yoloxn v1 (QSUM, 8-bit) | **134.1–135.2 ms mean** (133.2 ms min steady; 136.3 ms w/o concat alias) | **93.7 min / 94.7 avg** (was 101.3 / 102.8) | **1.42–1.43x** |
| yoloxn v1 (`act 3`, 8-bit) | **139.5 ms mean** (142.0 ms w/o concat alias) | | |
| yolov9t r3 / r2, `lut` (trained, 416x320, 280 ops) | **469–471 ms mean** (r3 470.3–479.1, r2 469.1–471.8; `pwl` 431–435) | not measured | **3.5x** `yoloxn` QSUM (133.0–133.8 ms, same minute) |
| yolov9t r4 (distilled, 384x224, 0.80 GMAC) | `pwl` **271–273 ms mean** (three runs, interleaved with r3 `pwl` 429–432); `lut` **299–300 ms** (r2 `lut` 471–472, `yoloxn` 139–140, same session) | not measured | **1.95x** `yoloxn` (`pwl`), so no yolov9t reaches 100 ms on the T31 |
| yolov9-t 208-op fixture (SiLU; kernel benchmark, not a Thingino model) | **280.9–284.1 ms mean** (A/B concat alias `282.7–284.1` vs `280.7–282.8 ms`; concat `5.17 -> 4.08 ms`, arena `800 -> 772 KB`) | not measured (whether ojzdl can run it is unverified) | |
| yolov9n r1 / r2 QAT (native ReLU, 384x224, `--target t31` 6-bit; r1 and r2 are the same graph) | **92.5–93.9 ms mean** (`-n 12`, 4 and 12 runs; conv 92 %, concat 3.1 ms; arena 672 KB); with the dense 3x3 kernel of 2026-12-23 **81.0 ms median** on a T31N with the streamer running, 101.8 before ([ogx-kernels.md](experiments/ogx-kernels.md)) | not applicable (no `.bin`) | |
| rv_e90 v1 (ReLU, 384x224, `--target t31` 6-bit) | **55.9 ms median**, 50.5 min (90 runs, **streamer running**, not stopped as in the rows above); 98.0 median before the dense 3x3 kernel; `pipeline -d ltrb` 60.3 ms median from NV12 to boxes, 59.5 with the YUV file | not applicable (no `.bin`) | |
| rv_e90 v1 at 224x128 | **20.4 ms median**, 15.5 min (120 runs, streamer running) | not applicable (no `.bin`) | |

*(Unvectorized QSUM ran 350–400 ms before `qs_fit_rcp`.)*

Run-by-run notes for the rows above (live-camera conditions, one-process pipeline runs, the 60-minute soak) are in
[experiments/ogx-timing-runs.md](experiments/ogx-timing-runs.md). How the T31 times fell (776 ms to ~95 ms for `yoloxn`;
kernel by kernel), the T31N board and every optimization that did not pay off: [experiments/ogx-kernels.md](experiments/ogx-kernels.md).
Per-model training rounds: [experiments/yolov9n.md](experiments/yolov9n.md).

## Accuracy
- **yolov9-t**: 95.7% recall against the float model's own detections (300 COCO images, t = 0.6); a second host measured 95.2% [91.6, 97.3].
- **yoloxn** (labelled AP50 on 1,200 COCO val2017 images, person / pet / vehicle mean; boxes scaled to the 416x320 stretch): float 22.5 (NV12 22.3), OGX 8-bit 22.7 (prior `act 3`: 23.0 RGB, 22.8 NV12), `onnaq` 23.1, `ojzdl` (5-bit QAT `.bin`) 22.1 (30.4 / 18.4 / 17.6), OGX `--target t31` 6-bit PTQ 23.2 (30.2 / 21.1 / 18.3; 110/111 QSUM convs = 95.7% MACs within int16 accumulator budget), OGX 5-bit PTQ 20.4 (27.7 / 17.2 / 16.3). Prior `act 3` paired bootstrap of OGX minus onnaq gave -0.2 points, 95% [-1.2, +0.8]; COCO is not the model's domain, so the absolute values are low.
- **yoloxt**, in-domain calibration (the 100 frames the venus `.bin` was calibrated on), 1,500 val frames, person / pet / vehicle AP50: float .661 / .840 / .622, onnaq .649 / .824 / .607, OGX .662 / .830 / .622 (prior `act 3`: .659 / .831 / .622). On 999 own-camera frames, person AP50: float .732, onnaq .701, OGX .718 (prior `act 3`: .728). With COCO calibration instead the head SQNR is about 4.5 dB lower, so calibrate on in-domain frames.
- **yolov9n** (distilled from `yolov9_m`, 384x224, full 6,223-image val, person / pet / vehicle AP50): r2 QAT float 0.572 / 0.823 / 0.508 (mean **0.634**), OGX int8 0.568 / 0.798 / 0.501 (mean **0.622**, cos vs float 0.989–0.999); r1 (no QAT) float 0.625, int8 `--target t31` 0.593, so QAT recovered the int8 loss. Per-class and 600-frame figures: `models/catalog.json`. Not measured: AP50 on the camera.
- OGX scores track the float model; the venus `.bin` scores run about 0.06 lower. Thresholds tuned for one runtime must be retuned for the other.

## Exactness (what `tools/onnx2ogx/gate.sh` checks; `gate.sh list` names every stage)
Every graph cut and the whole 208-op yolov9-t network give bitwise-identical outputs on `cpu`, `mxu2-ref` and the NNA oracle against
the NumPy golden; the SiLU table generator matches the compiled `nnacpu.c` on 2.88 million values; the C decoder matches
onnxruntime (boxes within 1.6e-4 px); repeated conversions are byte-identical across hash seeds; 593 corrupted blobs run through
ASan and UBSan without a crash or leak; the package rebuilds byte-identically and its golden passes through `nn_load`.

## Limits
- Determinism: the converter calibrates through float onnxruntime, so hashes are only comparable with the pinned package versions (`tools/onnx2ogx/requirements.txt`). Two hosts have produced identical blobs and package hashes.
- The yoloxn package's `class_thresholds` are the legacy values and need retuning; the `package` class is untested (COCO has none) and there is no in-domain AP50 for yoloxn.
- Converter coverage: no Pad, Reshape, Transpose or multi-input models (refused by name).
- One backend (engine) per process.
- The oracle (`-e oracle`) needs GPL-licensed QEMU source and exists only on a developer host.
