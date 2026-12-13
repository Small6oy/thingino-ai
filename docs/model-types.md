# Model types

> Choosing what to train for a chip? Start at [training-guide.md](training-guide.md). This page compares the building blocks.
> Not in the columns below: `yolov9n` (`--arch yolov9n`, `train/qat/yolov9.py`), a native-ReLU GELAN net with DFL heads for the T31 and T41 via OGX; see [pretrained.md](pretrained.md).

The detector graphs we train (`train/build_model.py --arch ...`), how they differ, and what runs them.
All are single-pass detectors: a backbone that shrinks the image, a short neck that mixes scales, and
heads that predict boxes on a grid. They differ in their building blocks and in how many scales they
look at. That decides both accuracy and which runtimes can run them. Input: 416x320 RGB.

## Architectures

| | persondet | YOLO-N | YOLOX-Nano | YOLOX-Tiny (T41) | MobileNetV4 + YOLOX neck | YOLOv9-T (OGX) |
|---|---|---|---|---|---|---|
| `--arch` | `persondet` | `yolon` | `yoloxn` | `yoloxt` | `mnv4n` | `yolov9t` |
| Origin | Ingenic's person detector | Ingenic's YOLOv5 sample | Megvii YOLOX-Nano | Megvii YOLOX-Tiny | timm MobileNetV4-conv-small-0.5 + Megvii YOLOX-Nano neck/heads | WongKinYiu / MultimediaTechLab YOLO `v9-t` |
| Starting weights (`--init`) | Ingenic (`persondet`) or random (`scratch`) | Ingenic (`persondet`) | Megvii COCO (`yolox`) or `scratch` | Megvii COCO (`yolox`) or `scratch` | timm ImageNet + Megvii COCO (`mnv4`) or `scratch` | MultimediaTechLab COCO (`yolov9`) or `scratch` |
| Weights licence | Ingenic: **private** (scratch: ours) | Ingenic: **private** | Apache-2.0: **publishable** | Apache-2.0: **publishable** | Apache-2.0: **publishable** | MIT: **publishable** |
| Building blocks | 3x3 stride-2 image conv, 3x3 depthwise, 1x1, 2x2 max-pool, zero-insert upsample, concat | as persondet, plus **residual adds**, nearest upsample, stride-2 depthwise | as YOLO-N (CSP blocks), SPP pools removed | as YOLOX-Nano, widened (`width=0.375`) with **dense 3x3 convs** (`type 46`) | as YOLOX-Nano, plus **dense 3x3 convs inside the graph**, linear bottlenecks with offsets, a re-centring layer after each residual | SiLU convs, `ELAN`, `RepNCSPELAN` (fused `RepConv`), `AConv` (`AvgPool2d`), `SPPELAN`, `Slice`, nearest `Resize` |
| Heads (strides) | 2 (16, 32) | 3 (8, 16, 32) | 3 (8, 16, 32) | 3 (8, 16, 32) | 3 (8, 16, 32) | 3 DFL anchor-free (`box`/`cls`, 8, 16, 32) |
| Multiply-adds per frame | 202M | 483M | 341M | ~2.36G (T41 NNA target) | 380M (81.5M on the T31's slow dense-conv path) | ~0.96G at 320x320 / 1.25G at 416x320 (2.02M eval params, 280 OGX ops) |
| T31 (Wyze Cam v3) speed | ~104 ms, +7 % CPU at 1 Hz (measured); 93 ms per inference in rvd with ojzdl | ~200 ms, +15 % CPU (measured) | 131 ms per inference in rvd with ojzdl (measured, 3-class build) | T41-dedicated (too heavy for T31 CPU; 95.6 ms in `rvd` on Wyze Cam v4 NNA) | likely slower than YOLO-N (estimate) | **~470 ms** per inference via OGX `-e mxu2` on a Wyze Cam v3 (`lut`; `pwl` ~432 ms; `yoloxn` 133 ms same minute: 3.5x), [ogx-results.md](ogx-results.md); the distilled 384x224 r4: ~272 ms `pwl` / ~299 ms `lut` (`yoloxn` ~139 ms in the same session) |
| Strength | cheapest; proven live | small and distant objects (stride-8 head) | stride-8 head at ~70 % of YOLO-N's cost; publishable | **0.720** 600-val T41 int8 AP50 (`+0.125` over `yoloxn3`), `6.2%` 2-core CPU at 1 fps on T41; publishable | strong ImageNet backbone; publishable | SiLU + DFL accuracy, runs on both T41 NNA and T31 MXU2 (the trained 416x320 graph: ~240 ms `lut` / ~80-120 ms `pwl` on the T41; the distilled 384x224 r4: 125-157 ms `lut` / 54-71 ms `pwl`) via OGX; publishable; the 384x224 r4 `pwl` runs in 54-71 ms on the T41 (`yoloxn` 69-72 ms on the same OGX runner), under 100 ms |
| Weak spot | small objects (no stride-8 head: small-person AP50 0.07) | twice persondet's CPU | lower capacity than dense T41 models | `4.9 MB` (for `/overlay` or SD card, not stock T41 flash); float export needs `raptor-hal#25 >= 2a8f52b` | slow on the T31; outlier channel in block 2.5 | OGX only (JZDL/venus do not run SiLU / Slice / AvgPool); **slow**: ~470 ms on the T31, ~240 ms (`lut`) / ~80-115 ms (`pwl`) on the T41, against 133 ms / 32-68 ms for `yoloxn` |
| Best result so far (AP50) | v2: mean 0.463 (person .440, pet .556, package .592, vehicle .266, full val) | 4-class helper build: mean 0.490 (.477 / .558 / .564 / .360, full val) | `yoloxn3`: 0.578 full val / 0.595 600-val T41 int8 | `yoloxt` float-T41 (`clip=False`): **0.680** 3k val / **0.720** 600-val T41 int8 (person .646, pet .875, vehicle .639) | waiting for a training run | float **0.769** 3k val (person .724, pet .894, vehicle .690; compare `yoloxt` 0.680 on the same 3k set); OGX int8 (exact SiLU LUTs) **0.695** 600-val (.666 / .834 / .586), `7.4 MB`; the old default `pwl` activations lose ~20-30 points (.417 / .591 / .484). **Distilled from YOLOv9-M (`v2`):** float **0.770**, OGX int8 **0.751** 600-val (.734 / .846 / .672); **384x224, distilled (`r4`):** float 0.739 3k val (.688 / .881 / .647) / 0.773 on the 600 int8 frames, OGX int8 `pwl` **0.735** 600-val (.696 / .867 / .643, 2.2 MB), `lut` 0.725 (.693 / .845 / .639) |
| Code | `train/qat/net.py`, `skeleton.py` | `train/qat/graphnet.py` (Ingenic's graph) | `train/qat/yoloxn.py` | `train/qat/yoloxn.py` (`variant='tiny'`) | `train/qat/mnv4.py` | `train/qat/yolov9.py` |

Not in the list:
- **NanoDet-Plus** (Apache-2.0, weights fetched): its ShuffleNet channel split and shuffle have no T31
  layer; emulating them adds ~340M multiply-adds per frame. A candidate for a T41-only model.
- **TinyDet:** removed (too slow on the T31: 317-834 ms; weights' terms unconfirmed).

Each model ships its detection settings (classes, anchors, thresholds) in [model.conf](model-conf.md).

Details of the open-weight starts (what was changed for the T31 and why): [pretrained.md](pretrained.md).

## Runtime support

T31 (Wyze Cam v3) runs JZDL models on the CPU: Ingenic's `libjzdl` or our open `ojzdl`
(`tools/ojzdl`). T41 (Wyze Cam v4) runs NNA models: Ingenic's converter (magik) makes the `.bin`,
run by Ingenic's `venus` or our open `onna` (`tools/onna`).

| | persondet | YOLO-N | YOLOX-Nano | YOLOX-Tiny (T41) | MobileNetV4 + YOLOX neck | YOLOv9-T (OGX) |
|---|---|---|---|---|---|---|
| T31 export == our integer reference | yes | yes | yes | yes (QAT, `bit_exact`) | yes | no (uses OGX) |
| T31 `libjzdl` (bit-exact gate) | yes | yes | yes | not targeted | yes (since PR #43) | no |
| T31 `ojzdl` (bit-exact gate) | yes | yes | yes | not targeted | yes (since PR #43) | no |
| T41 export converts (magik) | yes | yes | yes | yes (QAT & `clip=False` float) | yes | no (uses OGX) |
| T41 `onna` (byte-identical to Ingenic's PC executor) | yes | yes | yes | yes (host & Wyze Cam v4 NNA, `raptor-hal#25 >= 2a8f52b`) | yes | no |
| OGX (`tools/ogx/`, T41 NNA & T31 MXU2) | — | — | yes | yes | — | yes (native 8-bit) |

Status 2026-11-25. "Bit-exact gate": `tools/ojzdl/gate.sh` runs Ingenic's libjzdl (QEMU), ojzdl (MIPS under QEMU and
native) and our integer reference (`tools/jzdl/jzdl_ref.py`) on six frames; every output must be
identical. onna results are on the host (CPU engine and the NNA oracle, heads byte-identical to the PC executor
on one frame); not yet on a v4. Stride-2 and x64-requant convs run on the CPU for now.

PR #43 fixed two mismatches found with mnv4n: libjzdl takes the int16 requant shift modulo 16
(the exporter now caps it at 15), and ojzdl's dense 3x3 conv inside the graph used the image's
padding. See [jzdl-format.md](jzdl-format.md) "Arithmetic".
