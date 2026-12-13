# Open pretrained starting points

All model types side by side, with runtime support: [model-types.md](model-types.md).

Ingenic-based starts (`--init persondet`, and `--arch yolon`) give models we can't publish. These
starts are openly licensed, so a model trained from them (on open data) can ship as a Thingino default.

Fetch them with `python3 train/data/fetch_pretrained.py OUT`. Every file is pinned by sha256, and the
upstream licence is saved next to it.

| Name | What | Licence | Status |
|---|---|---|---|
| `yolov9_t` | YOLOv9-T COCO detector (WongKinYiu / MultimediaTechLab YOLO, release `v1.0-alpha`; 2.0M params) | MIT | **wired in:** `--arch yolov9t --init yolov9` (float ONNX -> `.ogx`) |
| `yolov9_s`, `yolov9_m`, `yolov9_c` | YOLOv9-S / M / C COCO detectors (MultimediaTechLab YOLO, release `v1.0-alpha`) | MIT | **wired in:** `--distill yolov9_s|yolov9_m|yolov9_c` (teachers for `--arch yolov9t`) |
| `yolox_nano` | YOLOX-Nano COCO detector (Megvii, release 0.1.1rc0) | Apache-2.0 | **wired in:** `--arch yoloxn --init yolox` |
| `yolox_tiny` | YOLOX-Tiny COCO detector (5.06M params) | Apache-2.0 | **wired in:** `--arch yoloxt --init yolox` (T41-dedicated) |
| `mnv4_small_050` | MobileNetV4 conv-small 0.5x, ImageNet-1k (timm) | Apache-2.0 | **wired in:** `--arch mnv4n --init mnv4` (+ YOLOX-Nano neck/heads) |
| `mnv4_small` | MobileNetV4 conv-small 1x | Apache-2.0 | fetched only |
| `nanodet_plus_m_416` | NanoDet-Plus-m COCO detector (ShuffleNetV2) | Apache-2.0 | fetched only: no T31 port (see below) |

The weights carry their own licence, but they were trained on COCO or ImageNet, which have their own
terms. Check those before shipping a model as a default.

## YOLOX-Nano on the T31 (`train/qat/yoloxn.py`)

The graph keeps YOLOX-Nano's backbone and neck, with these T31 changes:

- **ReLU** instead of SiLU: the T31 has unsigned activation codes only.
- **Stem:** Focus + 3x3 is exactly a 6x6 stride-2 conv (`stem='focus6'`). On the T31 that costs ~57M
  MACs on the slow type 46 path, and the int16 accumulator bound leaves ~3-bit weights. The default is a
  3x3 stride-2 stem (`conv3`, ~14M MACs), started from the 6x6's centre taps.
- **No SPP pools:** the T31 has no stride-1 max pool, so the 5/9/13 pools become identity (conv2's
  four input groups are summed).
- **Stride-2 depthwise padding** is bottom/right only (as Ingenic's graphs), not YOLOX's 1 on every
  side, so pretrained stride-2 layers see a one-pixel shift until fine-tuned.
- **Heads:** ours, YOLOv5-style anchors on strides 8/16/32, so raptor-hal's decode is unchanged. They
  are fed by YOLOX's cls and reg branches. Objectness and class rows start from YOLOX's predictions
  (vehicle = car, motorcycle, bus, truck; pet = cat, dog); box rows start at the anchors.
- **Residual adds:** libjzdl's type 78 stores the mean of its inputs. The loader folds the factor 2
  into the following layers, so the float graph equals YOLOX (with the changes above) exactly:
  `python3 train/qat/yoloxn.py WEIGHTS --check`.

Input: Megvii's checkpoints take BGR pixels 0..255 without normalisation (checked: person recall
0.82 on our validation images, against 0.01 for ImageNet-normalised RGB). The first conv absorbs it.

Training: a float stage (default 80 epochs since round 2, BatchNorm on) re-learns around the changes,
then BatchNorm folding, activation calibration and quantisation-aware training, as `--init scratch`
does. Adding a bigger teacher with `--distill yolox_s` or `yolox_m` ([distillation.md](distillation.md))
lifts 3-class T31 exact mean AP50 from ~0.46 to ~0.58.

Cost: ~341M MACs per 416x320 frame with the 3x3 stem, most of it in 1x1 convs (302M).

## YOLOX-Tiny for the T41 (`train/qat/yoloxn.py`, `--arch yoloxt`)

Same YOLOX backbone/neck/heads as `yoloxn`, widened to `width=0.375` (`24 -> 48 -> 96 -> 192 -> 384`)
with standard dense 3x3 convolutions (`type 46`, `signed46=True`) instead of depthwise-separable blocks:
127 layers, ~2.36 GMACs per 416x320 frame (`python3 train/qat/yoloxn.py WEIGHTS --check` matches Megvii's
float graph to ~2e-6). Too heavy for the T31 CPU, but well matched to the T41 NNA.

### Skip T31 QAT for T41-dedicated dense models

With dense 3x3 layers up to `K=1728` inputs per output channel, T31's `int16` accumulator ceiling
(`ACC_LIMIT=32000`) compresses the widest layers to ~2-bit weights (~29% zeros) during QAT, and the
T31 upper-clamp emulation (`x - relu(x - t)`) triples the ONNA op count (`330` ops / `234` W blocks vs
`112` ops / `86` W blocks). Exporting the Phase 1 float checkpoint (`float_last.pt`) directly with plain
ReLU (`export_t41(..., clip=False, feature_method='MSE')`) is both much more accurate and `1.66x` faster
on T41 silicon. `build_model.py --t41-from float` does this (the T31 model still comes from QAT), and
`scripts/train-open-3class.sh yoloxt` passes it by default. For a finished run, the same command with
`--t41-from float` added re-exports only: training resumes at its end.

3-class (`person,pet,vehicle`, 416x320, `--distill yolox_m`, `open3-yoloxt-kd-yolox_m-r2`) results:

| Build | Val AP50 (P / Pet / V -> mean) | 600-val T41 int8 `mgkrun` AP50 (P / Pet / V -> mean) | T41 `.bin` | ONNA ops (folded) | Wyze Cam v4 NNA (`onnaq`) |
|---|---|---|---|---|---|
| `yoloxn3` (`yoloxn` QAT, T31 default; T41 default until 2026-11-30) | 0.523 / 0.751 / 0.460 -> **0.578** (full val) | 0.561 / 0.734 / 0.490 -> **0.595** | 1.22 MB | — | 57.0 ms in `rvd` (53.3 ms net) |
| `yoloxt` QAT (`best.pt`, `clip='add'`) | 0.585 / 0.788 / 0.549 -> **0.641** (3k val) | 0.609 / 0.814 / 0.602 -> **0.675** | 5.1 MB | 330 (231) | 80.9 ms best / 147.3 ms avg |
| **`yoloxt` float (`float_last.pt`, `clip=False`), T41 default since 2026-11-30** | 0.629 / 0.824 / 0.586 -> **0.680** (3k val) | 0.646 / 0.875 / 0.639 -> **0.720** | **4.9 MB** | **112 (9)** | **71.7 ms best / 88.8 ms avg** |

- **Exactness:** on T41 NNA silicon (`raptor-hal#25` `2a8f52b`, `ONNA=1`, `0 B` `nmem`), `onnaq` matches
  `mgkrun` byte-for-byte on all three heads for both `yoloxt` builds. The float `t41` export holds
  int8-vs-float head cosines of `0.9980 / 0.9964 / 0.9976` (FP32 600-val mean `0.733` -> int8 `0.720`).
- **Live `rvd` on Wyze Cam v4** (`ONNA=1`, `detect_interval_ms=1000`, dual streams 2560x1440@15 + 640x360@15):
  `95.6 ms` mean of 100 (`resize 3.4 ms + network 92.0 ms + decode 0.2 ms`), `6.2%` of 2 cores (`12.4%` of
  1 core; `+9.4%` of 1 core over detection-off `3.0%`), flat `18.5 MiB` `VmRSS`, `35.6 MiB` `MemAvailable`
  (~`40.5 MiB` off-tmpfs), `0 B` `nmem`, zero stream drops.
- **Deployment notes:** at `4.9 MB`, `yoloxt` is intended for `/overlay` or SD card rather than stock T41
  squashfs flash. The plain-ReLU (`clip=False`) export emits a `Normalize` op after ReLU convs and
  requires `raptor-hal#25` `>= 2a8f52b`.

## MobileNetV4 backbone on the T31 (`train/qat/mnv4.py`, `--arch mnv4n`)

MobileNetV4-conv-small-0.5 (timm) as the backbone, then three new 1x1 adapters (random start) into
YOLOX-Nano's neck and heads (Megvii's weights). Features: stride 8 (32 ch), 16 (48 ch), 32 (480 ch).

- **5x5 depthwise** kernels become their centre 3x3 (the T31 has 3x3 depthwise only).
- **Linear layers** (UIR `dw_start`, `pw_proj`, and so the residual stream) can be negative; T31
  activations are unsigned. They store value + a per-channel offset, measured on 32 training images
  with the T31's padding (stored 0 = true -offset at the borders), with a 1.5x margin. The next
  layer's bias takes the offset back out (`train/qat/mapweights.py`).
- **Re-centring:** offsets would add up along the residual stream (to hundreds), leaving its 5-bit
  codes almost all offset and breaking the requant limit downstream. Each residual add is followed by
  a 3x3 depthwise layer with only its centre tap (a per-channel scale + bias, ~0.2M MACs a block) that
  resets the stream to its own offset. Clipping the stream at 0 instead loses the pretraining
  (feature cosine 0.07 at stride 32); with re-centring it is 0.98-1.00 on validation images.
- One channel of block 2.5 reaches about -860 (median offsets ~13). It sets that tensor's scale;
  the float stage and QAT have to tame it.
- Check: `python3 train/qat/mnv4.py MNV4.safetensors YOLOX.pth` (float graph == MobileNetV4 with the
  changes above, worst error 4e-6). The T31 export is bit-exact.

**Cost:** ~380M MACs per frame, of which 81.5M are dense 3x3 convs (stem, blocks 0.0 and 1.0) on the
T31's slow type 46 path (~0.6 GMAC/s, so ~135 ms for those alone). Expect it to be slower than YOLO-N
on the T31; it suits the T41's NNA better.

## YOLOv9-N for OGX (`train/qat/yolov9.py`, `--arch yolov9n`)

`yolov9n` (GELAN + `RepNCSPELAN` + `AConv` + `SPPELAN`, 0.94M params, 129 OGX convs), native ReLU so every conv takes the
QSUM path, 384x224, 3 classes (person / pet / vehicle). Trained from scratch, distilled from `yolov9_m`
(`DISTILL=yolov9_m scripts/train-open-3class.sh yolov9n`), then a 30-epoch QAT round (`TAG=r2 --qat`). Exported with
`--target t31` (6-bit) and passes `--strict`.

Result, full 6,223-image val (`train/eval_full.py`), mean AP50: float **0.634**, OGX int8 **0.622** (r1 without QAT: 0.625 / 0.593).
Time per frame: T31 ~93 ms, T41 ~41 ms through `pipeline -e nna -d dfl`, about 1.4x faster than the r4 yolov9t `pwl`.
Per-class numbers, cosines and md5 are in [`models/catalog.json`](../models/catalog.json); timing and the kernel work behind it in
[ogx-results.md](ogx-results.md); the round-by-round log in [experiments/yolov9n.md](experiments/yolov9n.md).

## YOLOv9-T for OGX (`train/qat/yolov9.py`, `--arch yolov9t`)

MIT-licensed `MultimediaTechLab/YOLO` `v9-t` architecture (2.02M eval params, 1.25 GMACs at
416x320, 280 OGX ops; GELAN + `RepNCSPELAN` + `AConv` + `SPPELAN`, 3 anchor-free DFL heads at
strides 8/16/32 with `reg_max=16`), replacing the unverified `dbro` OGX proof-of-concept fixture
once a trained release is published. Trains in float with ModelEMA (disable with `--no-ema`), PGI
auxiliary supervision (`0.25x` aux weight), Task-Aligned
Assigner + CIoU + DFL + BCE loss, and optional DFL KL + class BCE distillation from
`--distill yolov9_s|yolov9_m|yolov9_c` ([distillation.md](distillation.md)). Fuses `RepConv` + `BatchNorm`
into single `3x3` SiLU convs and exports directly to float ONNX and universal `.ogx` via
`tools/onnx2ogx/convert.py` (no JZDL/magik QAT; decoded by `tools/ogx/ogxdec.c -m dfl`).

**First trained model** (`open3-yolov9t-r2`, 3 classes, 80 epochs, EMA, no distillation, RTX 3060, 9 h 50 m): float AP50 0.724 / 0.894 / 0.690 (person / pet / vehicle, mean 0.769, the 3,000-frame val subset at the best epoch, 72). Host int8 OGX on 600 val frames: with `--ogx-act lut` 0.666 / 0.834 / 0.586 (8-14 points below float on the same 600 frames, 7.4 MB, passes `--strict`); with `pwl` (formerly the default) 0.417 / 0.591 / 0.484 (2.2 MB, exceeds the 1.05 LSB bound and loses 20-30 points). `lut` is now the default.

**Distilled round** (`open3-yolov9t-kd-yolov9_m-r3`, same recipe plus `DISTILL=yolov9_m`: 30-epoch teacher stage, AP50 0.782 (0.739 / 0.901 / 0.705), then 80 student epochs, best epoch 58; RTX 3060, 23 h 17 m): float AP50 0.718 / 0.895 / 0.686 (mean 0.770, 3k val), int8 OGX `lut` 0.734 / 0.846 / 0.672 (mean 0.751, 600 val, 7.4 MB, passes `--strict`, int8-vs-float cosine 0.996-0.999). Float is the same as plain (0.769 -> 0.770); the int8 score rises 0.695 -> 0.751. On the same 600 frames the float score is 0.735 / 0.932 / 0.728 (mean 0.799), so the int8 loss shrinks from 11.1 points (plain: float 0.806 -> 0.695) to 4.8; it is not the 1.5 points that comparing against the 3k-val float number suggests. An independent rerun on a different 600-frame sample gives int8 0.718 vs float 0.781 (plain: 0.686 vs 0.770) and shows calibration-set size, `--kmax`, `--wclip` and grayscale calibration frames change nothing beyond noise (+-0.01). Catalogued as `ogx/detect-yolov9t-person-pet-vehicle-416x320/v1` (plain) and `/v2` (distilled); `/v1` (r2) is `deprecated` (superseded by r3: same graph, int8 0.695 -> 0.751) and `/v2` (r3) is `experimental` since the 384x224 r4 (`candidate`) is the model to try first: no live `rvd` run of any of them yet. **Timing** (2026-12-10, Wyze Cam v3 and v4, same ops for r2 and r3): ~470 ms per inference on the T31 (`yoloxn` 133 ms) and ~236–252 ms on the T41 with `lut` (~82–114 ms with `pwl`; `yoloxn` 32–68 ms), all bit-exact against the CPU executor on the cameras. On an independent 600-frame sample the distilled r3 scores 0.714 with `--ogx-act pwl` against 0.718 with `lut` (the plain r2 drops from 0.69 to 0.50), so with distillation `pwl` (2.2 MB, ~2.2x faster on the T41) is usable; it still fails `convert.py --strict` by a hair (worst conv 1.63 LSB in `h32.c1`, bound 1.05) ([ogx-results.md](ogx-results.md)).

**384x224 round** (`open3-yolov9t-384x224-kd-yolov9_m-r4`, `INPUT=384x224 DISTILL=yolov9_m TAG=r4 ... --ogx-act pwl`, 0.80 GMAC; the r3 `yolov9_m` teacher is reused, not retrained; 80 student epochs, best epoch 75; RTX 3060, 8 h 25 m): float AP50 0.688 / 0.881 / 0.647 (mean 0.739, 3k val) and 0.697 / 0.933 / 0.688 (mean 0.773) on the 600 int8-evaluation frames. Host int8 OGX on those 600 frames: `pwl` 0.696 / 0.867 / 0.643 (mean **0.735**, 2.2 MB, fails `--strict`, 1.05 LSB bound) and `lut` 0.693 / 0.845 / 0.639 (mean 0.725, 7.4 MB, passes `--strict`), from the same checkpoint; here `pwl` is the better export, so the distilled pwl model loses ~3.8 points to float (`lut` 4.7). The smaller input costs ~2.5-3 points against r3 (float 0.770 on 3k val; int8 `lut` 0.751), but `pwl` is +1.4 over r3 `pwl` (0.714). The r3 and r4 600-frame sets were not confirmed identical. **Timing** (2026-12-10, same session, `ogx-*.mips -T -n 12`, camera daemons stopped): `pwl` 54-71 ms on the Wyze Cam v4 and 271-273 ms on the v3 against r3 `pwl` 84-118 / 429-432 ms (about 1.55x faster, the MAC ratio) and `yoloxn` 69-72 ms / 139-140 ms on the same OGX runner; `lut` 125-157 / 299 ms. r4 `pwl` is the first yolov9t under 100 ms on the T41; the T31 stays far above it ([ogx-results.md](ogx-results.md)). Catalogued as `ogx/detect-yolov9t-person-pet-vehicle-384x224/v1` (`pwl`, with the `lut` export as an alternate); a candidate: no `rvd` run yet.

## NanoDet-Plus: no T31 port

ShuffleNetV2 splits each tensor into two channel halves, works on one, then concatenates and
shuffles. The T31's graph has no channel slice: a split (type 33) copies the whole tensor. The halves
can be emulated exactly with 1x1 convs (0/1 weights for the selection, zero weights for the unused
half), but that adds about C^2 x 3/4 MACs per unit: ~84M (stage 2) + ~168M (stage 3) + ~84M (stage 4),
~340M MACs on top of the network itself, which is more than YOLOX-Nano costs in total. It also uses
LeakyReLU (needs a swap) and a GFL head (distribution box decode, not ours). Its weights stay fetched
for a possible T41-only model later.

## Before training: what the starts score (`train/eval_start.py`)

`THINGINO_AI_CLASSES=person,pet,vehicle python3 train/eval_start.py WORK/dataset` scores each start on
the validation set with the training code's own AP@0.5, step by step. v2 validation set, 6,223 images,
classes person / pet / vehicle:

| Variant | person | pet | vehicle | mean |
|---|---|---|---|---|
| YOLOX-Nano as released (SiLU, SPP, its own head and decode) | 0.657 | 0.662 | 0.556 | **0.625** |
| + the T31 graph changes (ReLU, no SPP, bottom/right stride-2 pads, 3x3 stem), its own head | 0.000 | 0.000 | 0.000 | 0.000 |
| `yoloxn` float start / BatchNorm re-measured / int8 QAT start | 0.000 | 0.001 | 0.000 | ~0 |
| `mnv4n` float start / BatchNorm re-measured | 0.000 | 0.000 | 0.000 | 0 |

On 64 images, each T31 change alone: bottom/right pads 0.28 mean, no SPP 0.05, 3x3 stem 0.11, ReLU 0.00.
So the starts carry YOLOX's features, but on the T31 graph they only work after the float fine-tune.
An untrained `.bin` on a camera is good for timing only. For comparison, the trained models on the same
three classes: YOLO-N 0.465, persondet v2 0.421 (mean AP50, full validation set).

## Three classes: person, pet, vehicle

`build_model.py --classes person,pet,vehicle` trains a subset of the manifest's classes, in that order.
Boxes of the other classes are dropped when labels load (their images stay, as background). For a GPU
machine, `scripts/train-open-3class.sh [yoloxn|mnv4n|both]` runs the quick smoke test, then the full
build, for the open starts with these three classes. Results: `train/out/open3-<arch>/`.

## Input size: 384x224 for the T31 (`--input WxH`, yoloxn / mnv4n)

The camera's detection frame is 640x360 (16:9). At 416x320 every frame is stretched vertically; at
384x224 or 448x256 it keeps its shape. YOLOX-Nano as released, 1,500 validation images, mean AP50
(person / pet / vehicle):

| Input | person | pet | vehicle | mean | compute | yoloxn on the v3 (ojzdl) |
|---|---|---|---|---|---|---|
| 416x320 (stretched) | 0.652 | 0.644 | 0.586 | 0.627 | 100 % | 126 ms standalone, 131 ms in rvd |
| **384x224** (16:9) | 0.645 | 0.679 | 0.593 | **0.639** | 65 % | **75 ms** standalone, 85 ms in rvd |
| 448x256 (16:9) | 0.658 | 0.706 | 0.594 | 0.652 | 86 % | not timed |

384x224 is faster than persondet v2 (93 ms in rvd) and, before training, at least as accurate as
416x320. rvd scales 640x360 to the model's input itself (`640x360 -> 384x224`). On a GPU machine:
`INPUT=384x224 scripts/train-open-3class.sh yoloxn` (run name `open3-yoloxn-384x224`).

## Requant guard

`calib.fit_requant()` runs after activation calibration (QAT start and self-test). Where a layer's
weight step would exceed its output scale (libjzdl's requant shift would go negative and the export
fails; new random layers can start there), it raises that output scale just enough.
