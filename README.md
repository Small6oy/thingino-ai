# thingino-ai

On-camera AI detection for [Thingino](https://thingino.com/) cameras: **person, pet, package and vehicle**
(sound later), detected locally and turned into HomeKit events, on-screen boxes and MQTT, with a web
UI to switch each one on or off. No cloud. Open architectures, trained on open data.

This repo is the home for the AI work: the training pipeline, the tools, the design and the camera
integration. The integration code is developed on the upstream Thingino/raptor forks (so it can be
contributed back) and **mirrored** here as patches; see [camera/BRANCHES.md](camera/BRANCHES.md).

## Where it stands

Open-weights **person / pet / vehicle** detectors (416×320, distilled from YOLOX-M, same classes,
anchors and decode) running on both camera generations on our own MIT-licensed runtimes: `yoloxn3`
(YOLOX-Nano) on T31, and `yoloxt` (YOLOX-Tiny) as the T41 default since 2026-11-30 (`yoloxn3` stays
the smaller, faster T41 option):

| | T31 (e.g. Wyze Cam v3) | T41 (e.g. Wyze Cam v4, Noorio T110) |
|---|---|---|
| Runs on | CPU (MXU2), **ojzdl** (default; or **ogx** `-e mxu2`, or Ingenic JZDL) | NNA (int8), **onna** or **ogx** `-e nna` (or Ingenic venus) |
| Time per frame | ~131 ms in `rvd` (~93 ms for `persondet` v2); standalone `ojzdl` `yoloxn3` forward **93.7 min / 94.7 ms avg** (`ogx` `yoloxn`: **95.7–96.9 ms** w/ `--target t31` 6-bit PTQ, **134.1–135.2 ms** 8-bit) | ~96 ms in `rvd` on Wyze Cam v4 (`yoloxn3`: ~57 ms; ~67 ms on Noorio T110); standalone `ogx` **57.3 ms** `yoloxt` / **32.2 ms** `yoloxn` |
| CPU at 1 fps | ~8.4 % for `persondet` (single core; not yet measured for `yoloxn3`) | ~6.2 % of 2 cores, whole `rvd` (`yoloxn3`: ~4.8–5.1 %) |
| Model file / memory | 0.86 MB (2.5 MB RSS in `ojzdl`; `ogx` 0.88–0.90 MB, 3.9–4.7 MB RSS) | 5.06 MB (`0 B` `nmem`, ~18.5 MB `rvd` RSS in `onna`; `yoloxn3`: 1.22 MB, ~13.0 MB; `ogx` `yoloxt`: 8.6–10 MB RSS) |
| Exactness on the camera | bit-identical to PyTorch and `libjzdl` (`ogx` bit-identical to `-e cpu` / NumPy golden) | bit-identical to Ingenic's PC int8 executor and `venus` (`ogx` bit-identical to `-e cpu` / NumPy golden) |
| AP50 person / pet / vehicle | 0.523 / 0.751 / 0.460 (full val, mean 0.578) | 0.649 / 0.824 / 0.607 (int8, mean 0.693; `yoloxn3` on the same 1,500 frames: 0.561 / 0.734 / 0.490, mean 0.595) |

For comparison, Ingenic's stock `persondet` scores 0.250 on person only, and our first 3-class
`persondet` v1 model scored 0.341 mean AP50 across the full validation set. Full catalog numbers are
in [models/catalog.json](models/catalog.json).

Live T41 `yoloxt` numbers: contributor run for the `model-yoloxt-t41-v1` release (Wyze Cam v4, 1 fps,
dual streams: 92.0 ms network, 3.4 ms resize, 0.2 ms decode, 6.2 % of 2 cores, 18.5 MiB RSS); on
own-camera frames `yoloxt` scores person AP50 0.701 vs 0.455 for `yoloxn3`. See
[docs/pretrained.md](docs/pretrained.md).

Live T41 `yoloxn3` 1 fps numbers were measured by a contributor
([#94](https://github.com/Small6oy/thingino-ai/pull/94), recorded in [docs/done.md](docs/done.md))
in `rvd` (`detect_interval_ms = 1000`, `ONNA=1`, dual streams active: 2560×1440 @ 15–18 fps +
640×360 @ 15 fps) on both a Wyze Cam v4 (53.3 ms network, 3.5 ms resize, 0.2 ms decode, 4.8 % total
CPU / 9.8 % of 1 core for all of `rvd`, 13.0 MiB RSS) and a Noorio T110 (63.4 ms network, 3.4 ms
resize, 0.3 ms decode, 5.1 % total CPU / 10.2 % of 1 core for all of `rvd`, 12.9 MiB RSS).

Both open runtimes are wired into `rvd` via open upstream `raptor-hal` PRs
([#22](https://github.com/gtxaspec/raptor-hal/pull/22) `OJZDL=1`,
[#25](https://github.com/gtxaspec/raptor-hal/pull/25) `ONNA=1`,
[#26](https://github.com/gtxaspec/raptor-hal/pull/26) shared YOLO decode + per-class thresholds).
Package detection is still held back by training data; the current default ships person / pet /
vehicle (`models/catalog.json`).

## Each detection setup has three parts

| Part | What it does | T31 (e.g. Wyze Cam v3), CPU | T41 (e.g. Wyze Cam v4), NNA |
|---|---|---|---|
| **Converter** | turns a trained PyTorch/ONNX model into the file the camera loads | **ours**, built from scratch ([tools/jzdl/](tools/jzdl/), [train/qat/](train/qat/), or [tools/onnx2ogx/](tools/onnx2ogx/) for `.ogx`) | **ours** ([tools/onnx2ogx/](tools/onnx2ogx/) for `.ogx`, no vendor tools), or Ingenic's `magik-transform-tools` 2.0.4 (Docker: [train/t41/](train/t41/)) |
| **Runtime** | the library on the camera that loads the file and runs the network | **ours**, [ojzdl](tools/ojzdl/) (bit-identical, faster than `libjzdl`) or [ogx](tools/ogx/) (sharing T31 MXU2 kernels in `tools/ojzdl/`), or Ingenic's `libjzdl.m.so` | **ours**, [onna](tools/onna/) or [ogx](tools/ogx/) (no `venus` or `nmem`, bit-identical / faster on `yoloxn` & `yoloxt`), or Ingenic's `libvenus.so` |
| **Hardware** | where the arithmetic happens | the CPU's MXU2 vector unit | the NNA chip, driven from CPU0 |

Both cameras now have open, MIT-licensed runtimes with no Ingenic vendor libraries or `libstdc++`:
- **T31 ([ojzdl](docs/jzdl-runtime.md)):** C99 with MXU2 vector kernels, bit-identical to `libjzdl`
  and faster on a Wyze Cam v3 (`yoloxn` forward 93.7–94.7 ms, `persondet` 84–90 ms vs `libjzdl`'s 89–96 ms), running
  `persondet`, `yolon`, `yoloxn`, `mnv4n`, and upstream's `yolov5` sample (`raptor-hal` PR `#22`).
- **T41 ([onna](docs/nna-runtime.md)):** C99 driving the T41 NNA directly via MXU3 NN instructions
  with `0 B` `nmem` and stock 256 KiB L2, bit-identical to `venus` for `persondet`, `yolon`,
  `yoloxn` and Ingenic's `yolov5n` (`raptor-hal` PR `#25`).
- **Cross-SoC ONNX ([ogx](docs/ogx.md)):** [tools/onnx2ogx/](tools/onnx2ogx/) converts float ONNX directly to one `.ogx` blob without Ingenic's closed toolchain, running byte-identically on T41 NNA (reusing `tools/onna/`, beating `onnaq` on `yoloxn` and `yoloxt`), T31 MXU2 (sharing `tools/ojzdl/` core kernels, plus SiLU/Resize/Slice support for models like YOLOv9-t), and portable C (`docs/ogx-results.md`).

## The starter network (`persondet`)

The original starter detector kept the topology of Ingenic's public `persondet` model, so it runs on the JZDL runtime
that already ships for the T31, and starts from its trained weights (the current defaults `yoloxn3` on T31 and `yoloxt` on T41 use 3-head YOLOX graphs at strides 8/16/32):

- **Input:** 416x320 RGB. The camera's 640x360 sub stream is stretched to that size (no letterbox).
- **Backbone:** a 3x3 stride-2 conv, then depthwise 3x3 + pointwise 1x1 blocks with 2x2 max pools,
  widths 16 → 32 → 64 → 128 → 256 → 512.
- **Two YOLO-style heads:** stride 32 (10x13 grid) and stride 16 (20x26 grid, fed by a 2x upsample
  of the deep features concatenated with the stride-16 backbone features). 3 anchors per cell, each
  predicting box, objectness and 3 class scores (24 channels per head). Anchors: stride 32
  81x82 · 135x169 · 344x319; stride 16 10x14 · 23x27 · 37x58.
- **Decode:** YOLOv5 formula (sigmoid, `(2s - 0.5 + cell) * stride`, `(2s)^2 * anchor`),
  score = objectness × class, per-class NMS at IoU 0.45.

**Quantisation-aware training for the T31.** JZDL runs this graph in integers: 8-bit input,
4–5-bit activations, int16 accumulators, a per-channel requantise. The training graph
([train/qat/net.py](train/qat/net.py)) reproduces that arithmetic exactly, so the PyTorch model,
the exported `.bin`, our NumPy reference runtime and the camera give the same numbers, bit for bit.

**One model, two exports.** The same trained weights become a JZDL `.bin` for the T31, and a float
ONNX that Ingenic's magik-transform-tools converts to an int8 NNA model for the T41. The ONNX uses
only ops the converter accepts (the activation clamp is built from Relu + 1x1 depthwise convs, the
upsample is a ConvTranspose). Details: [docs/one-model-two-exports.md](docs/one-model-two-exports.md).

## Training: `train/build_model.py`

One command downloads everything, trains, and exports both models:

```
cd train
python build_model.py --quick     # ~5-10 min smoke test
python build_model.py             # the full build
```

It checks the machine, downloads the persondet starting weights (md5-checked) and the dataset,
self-tests the integer arithmetic, trains 30 epochs with a live status line, then exports and
verifies both models. It is resumable at every step. Full guide, install notes per GPU and
troubleshooting: [train/README.md](train/README.md).

It runs on NVIDIA (CUDA), Intel Arc (XPU), Apple Silicon (MPS) and the CPU. Full builds by the
community so far, all with the same settings and all bit-exact:

| Machine | Training speed | Total build | Best mean AP50 |
|---|---|---|---|
| Intel Arc Pro B70 | ~307 img/s | 1 h 05 m | 0.341 |
| NVIDIA Tesla V100 16 GB | ~267 img/s | 1 h 26 m | 0.321 |
| NVIDIA DGX Spark (GB10) | ~134 img/s | 2 h 26 m | 0.329 |
| Apple M2 (batch 16) | ~28 img/s | ~10 h | – |

The AP differences between machines are run-to-run noise (each run moves about ±0.02 from epoch to
epoch); the GPU sets the speed, not the accuracy.

The T41 conversion needs Docker on an x86-64 machine (Ingenic's converter is an x86-64 program).
Elsewhere the build stops at `model_t41.onnx` plus `checkpoint.pt`, which is all that's needed to
convert later.

## Data

Dataset v2: ~76,000 images, all open data, listed in [train/manifest/](train/manifest/) (image id +
boxes, classes in `classes.json`). COCO and Open Images images are downloaded from their original
hosts at build time; the Roboflow Universe images come as one pinned bundle on this repo's
[releases](https://github.com/Small6oy/thingino-ai/releases/tag/data-roboflow-v1), so nobody needs a
Roboflow account.

| Class | Sources |
|---|---|
| person | COCO 2017, Open Images, CatoCam (home CCTV) |
| pet (cat + dog) | COCO 2017, Open Images (many outdoor), CatoCam (home CCTV, top-down, IR night) |
| package | Open Images "Box", Roboflow Universe parcel sets (doorsteps, porches, deliveries, conveyors) |
| vehicle (car, truck, bus, van, motorcycle) | COCO 2017, Open Images, a security-camera packages + vehicles set |

69,854 training and 6,223 validation images. Every image is labelled for all four classes wherever
its source annotates them; for Roboflow sets that label one class only, the missing classes were
filled in by a large COCO detector (torchvision Faster R-CNN, score >= 0.7; see
[train/data/](train/data/)). Licences: COCO and Open Images annotations CC BY 4.0; the Roboflow sets
public domain, CC BY 4.0 or MIT (list with authors in the release's `ATTRIBUTION.md`). Images keep
their own licences.

Dataset v1 (person / pet / package, 37,600 images) is in git history; its models are the current
`v1` in the model library.

**Still weak:** packages and pets seen small, from above and at night are under-represented, and none
of the data comes from our own cameras yet. Labelled frames from real Thingino cameras are the next
step after v2.

## Models

Trained models are **not published**: they are fine-tuned from Ingenic's persondet weights. They
live in a private library; [models/](models/) describes its layout and lists what exists in
[models/catalog.json](models/catalog.json). Anyone can rebuild them with `train/build_model.py`.

## Pipeline (planned)

```
frame / audio → backend (JZDL · NNA · audio CNN) → NMS + tracking gate
   → event {class, box, score} → rmd (per-class region, mask, cooldown)
      → split, per class and independent:  notify (MQTT)  ·  record (HomeKit Secure Video)
         → rhkd HomeKit sensors  +  on-screen boxes
```

Two rules borrowed from a shipping commercial camera on the same T31 silicon (the Aqara G100): a
per-object **tracking gate** before any report, and **detect / notify / record** as three independent
per-class decisions.

## Layout

```
train/        build_model.py: dataset, QAT training, T31 + T41 export (qat/, t41/, manifest/)
tools/        ojzdl/ (T31 JZDL runtime + shared MXU2 kernels), onna/ (T41 NNA runtime),
              ogx/ (cross-SoC OGX runtime + nn_* API), onnx2ogx/ (ONNX -> OGX converter & gates),
              jzdl/, nna/, nnaop/, aitest/
models/       model library layout + catalog (model files live in a private companion repo)
camera/       thingino integration, MIRRORED from the forks: patches/ + BRANCHES.md
docs/         design & specs: ai.md, tasks.md, done.md, jzdl-runtime.md, nna-runtime.md, ogx*.md,
              benchmark.md, one-model-two-exports.md, aqara-g100-detections.md
data/         benchmark / calibration frame sets
```

## Public-safe

This repo is public. It contains **no IP addresses, host names, local paths or household details**,
**no Ingenic vendor binaries** (runtime libraries or model templates; tools take them by path) and
**no trained models**. `scripts/check-public-safe.sh` rejects all three; run it before every PR.
Changes go through pull requests.

## Status and roadmap

Done: open-weights default detectors (person / pet / vehicle, distilled from YOLOX-M): `yoloxn3`
(bit-exact T31 export) and the higher-capacity T41 `yoloxt` (MSE-calibrated int8, T41 default since
2026-11-30), open MIT runtimes for both SoCs (`ojzdl` for T31,
`onna` for T41 with `0 B` `nmem`, and `ogx` + `onnx2ogx` for open ONNX -> T41/T31 without
Ingenic's converter), and live `rvd` integration on both camera generations (upstream
`raptor-hal` PRs `#22`, `#25`, `#26`). Next: upstream merges, `rmd` / HomeKit / WebUI event wiring,
stronger package and real-camera data. Roadmap and gates:
[docs/tasks.md](docs/tasks.md).

## License

Code: MIT ([LICENSE](LICENSE)), Copyright (C) 2026 Thingino Project. A file's own
`SPDX-License-Identifier` line wins where it says otherwise (`tools/nna/t41l2/t41l2.c`, a Linux
kernel module, is GPL-2.0). The runtimes (`tools/ojzdl/`, `tools/onna/`, `tools/ogx/`) are MIT
file by file, like raptor-hal's own sources. Models are released separately with their own licence
(thingino-ai-models); datasets keep theirs (see above).
