# train: build the person / pet / package model

One command builds the detector for Thingino cameras: **one model, two exports**
([docs/one-model-two-exports.md](../docs/one-model-two-exports.md)).

- **T31** (e.g. Wyze Cam v3): a ~0.9 MB JZDL `.bin` for the camera CPU. Training is
  quantisation-aware and bit-exact: the PyTorch model, the `.bin` and the camera give identical numbers.
- **T41** (e.g. Wyze Cam v4): the same trained model as a float ONNX, converted by Ingenic's tool
  into an NNA `.bin` (automatic when Docker runs on an x86-64 machine).

```
python build_model.py --quick     # ~5-10 min smoke test: run this first
python build_model.py             # the full build
```

## What it does

| Step | What | Time (RTX 5080, estimate) |
|---|---|---|
| 1 | Checks Python, PyTorch, the GPU and free disk | seconds |
| 2 | Downloads Ingenic's public persondet model (starting weights + graph) from [gtxaspec/magik_models](https://github.com/gtxaspec/magik_models), checks its md5 | seconds |
| 3 | Downloads ~76,000 images listed in `manifest/`: COCO + Open Images from their hosts, plus one pinned bundle of open Roboflow Universe images (714 MB) from this repo's releases; resized to ≤ 640 px, ~5.5 GB | 30-60 min, depends on your connection |
| 4 | Self-test: export → `.bin` → integer reference must equal PyTorch bit for bit; GPU must match CPU | ~1 min |
| 5 | Trains 30 epochs, evaluating AP50 per class after each one and keeping the best | ~1 h (the script shows its own ETA after a minute) |
| 6 | T31 export: re-checks the best model bit for bit | ~1 min |
| 7 | T41 export: ONNX + converter config + calibration frames, float accuracy check; with Docker on x86-64 also the NNA conversion and an int8 simulation check (AP50 of T31 vs T41 float vs T41 int8 on 600 frames) | ~5-10 min (+ a one-time ~1 GB converter image) |

For comparison, the same training takes about 10 hours on an Apple M2.

Everything is resumable. If it stops (Ctrl-C, reboot, lost connection), run the same command again:
downloaded images are kept and training continues from the last finished epoch.

## Requirements

- Python 3.10 or newer
- Optional, for the T41 conversion: Docker on an x86-64 machine
- An NVIDIA GPU with a recent driver (RTX 50xx: driver 570 or newer; a DGX Spark works as it
  comes), an Intel Arc GPU with the Intel XPU PyTorch build, or Apple Silicon (MPS). The CPU
  works, just much more slowly.
- ~4 GB free disk, an internet connection

## Install

Linux / macOS:

```
git clone https://github.com/Small6oy/thingino-ai.git
cd thingino-ai/train
python3 -m venv venv
source venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # NVIDIA (CUDA 12.8)
pip install -r requirements.txt
```

Windows (PowerShell):

```
git clone https://github.com/Small6oy/thingino-ai.git
cd thingino-ai\train
py -m venv venv
venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

RTX 50xx cards (Blackwell, `sm_120`) need a PyTorch build for CUDA 12.8 or newer, which is what the
`cu128` index gives you. On a Mac use plain `pip install torch torchvision`.

Intel Arc (XPU), using Python 3.13:

```
python3.13 -m venv venv
source venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/xpu
pip install -r requirements.txt
```

This needs the Intel GPU kernel driver and the Level Zero runtime, and the user must be able to
open the render device (`/dev/dri/renderD*`). The first XPU is used by default; `--device xpu:N`
picks another when an integrated GPU is also visible.

NVIDIA DGX Spark (GB10, ARM64, CUDA 13): same Linux steps, but install PyTorch from the `cu130` index:

```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
```

If that gives you trouble, NVIDIA's PyTorch container works too: start
`nvcr.io/nvidia/pytorch` (any recent tag) with `--gpus all` and this folder mounted, then run
`pip install -r requirements.txt` and `python build_model.py` inside it.

## Run

```
python build_model.py --quick
python build_model.py
```

While it runs you get a live status line:

```
  epoch 7/30  it 310/536  640 img/s  loss 0.214  9m12s  ETA 41m05s  AP50 person 0.45 pet 0.31 package 0.22
```

The same information (stage, epoch, speed, ETA, accuracy history) is in
`work/runs/full/status.json`, updated every few seconds, so you can check it from another window.

Options: `--epochs N`, `--bs N`, `--lr X`, `--workers N` (data-loading processes),
`--device cuda|xpu|mps|cpu`, `--jobs N` (parallel downloads), `--name NAME` (separate run),
`--work DIR` (put the ~5.5 GB dataset elsewhere), `--calib DIR` (T41 calibration frames from
your camera), `--coco-root DIR` (local COCO 2017 store, or set `COCO_ROOT`; otherwise images
are fetched per URL), `--t41-convert` (try the converter on a non-x86-64 machine), `--ogx-act pwl|lut` (SiLU
activation mode for `yolov9t` OGX export; default `lut`: on the first trained model `lut` lost 8-14 AP50 points against float on the same 600 frames at 7.4 MB, while `pwl` (2.2 MB) failed the converter's `--strict` bound and lost 20-30), `--ogx-eval N` (number of
val frames for host int8 OGX AP50 evaluation when `--arch yolov9t`; default `600`,
`0` to skip), `--no-ema` (disable `ModelEMA` for `yolov9t`). Defaults on CUDA and
XPU: batch 64, lr 1e-3. `--bs 16 --lr 5e-4` reproduces the original Mac run. On an Arc Pro B70
the full build is CPU-bound on image decode, so raise `--workers` before changing the batch size.

## Two ways to start: from persondet, or from scratch

| | `--init persondet` (default) | `--init scratch` |
|---|---|---|
| Starting weights | Ingenic's public persondet model | random |
| Training | 30 epochs of quantisation-aware training | 120 epochs in float (with BatchNorm), then BatchNorm folding + activation calibration, then the same 30 QAT epochs |
| Time | ~1x | roughly 4-5x |
| The models | derived from Ingenic's weights: **keep private** | open data only: **can be shared** |
| Default run name | `full` | `full-scratch` |

```
python build_model.py --init scratch            # --float-epochs N to change the float phase
```

Both use the same data, network and exports; the T31 model is bit-exact either way. Neither needs
persondet's file to write the `.bin`: the graph is built from the network definition
(`qat/skeleton.py`), so a from-scratch model contains nothing of Ingenic's.

## Architectures: `--arch persondet` or `--arch yolon`

| | `--arch persondet` (default) | `--arch yolon` |
|---|---|---|
| Network | Ingenic persondet topology, 2 heads (stride 32/16) | Ingenic's JZDL YOLOv5 sample (a YOLOv5n-style net: depthwise blocks, residuals, 3 heads at stride 8/16/32) |
| Starting weights | persondet, or `--init scratch` | the YOLOv5 sample (person and car carry over; pet and package are new) |
| T31 cost | ~100 ms per frame | ~200 ms per frame (Ingenic's sample on a Wyze v3) |
| Models | private (Ingenic-derived), unless `--init scratch` | private (Ingenic-derived) |
| Default run name | `full` | `full-yolon` |

`--arch yolon` uses `qat/graphnet.py`, a trainable twin of any JZDL graph. It is bit-exact against
the integer reference, and Ingenic's own libjzdl runs its exports bit-identically.

Not sure which architecture fits your chip? See [docs/training-guide.md](../docs/training-guide.md).

For **publishable open models** (no Ingenic weights), use `--arch yoloxn` (YOLOX-Nano, Apache-2.0),
`--arch yoloxt` (YOLOX-Tiny, Apache-2.0), `--arch mnv4n` (MobileNetV4-small-0.5 + YOLOX-Nano neck/heads,
Apache-2.0), `--arch yolov9t` (YOLOv9-T, MIT, float ONNX -> `.ogx` via `tools/onnx2ogx/convert.py`
instead of JZDL/magik QAT), or `--arch yolov9n` (small native-ReLU YOLOv9-style net for the T31; train it distilled with
`DISTILL=yolov9_m`, then `--qat` for the QAT round) — see [docs/pretrained.md](../docs/pretrained.md) and
`scripts/train-open-3class.sh`. For knowledge distillation from a larger YOLOX teacher
(`--distill yolox_s|yolox_m|float`, anchor architectures) or YOLOv9 teacher
(`--distill yolov9_s|yolov9_m|yolov9_c`, for `yolov9t`, `yolov9n` and the anchor architectures; `--teacher-ckpt` reuses an already fine-tuned teacher), see [docs/distillation.md](../docs/distillation.md).

## When it finishes

It prints the folder with the results, `out/full/`:

| File | What |
|---|---|
| `model_t31.bin` | the T31 model (JZDL) |
| `model_t41.onnx` | the T41 model before conversion (float) |
| `model_t41.bin` | the T41 NNA model, only if the converter ran (Docker on x86-64) |
| `report.json` | machine, settings, per-epoch accuracy, the bit-exact checks, T41 float accuracy, md5s |
| `log.txt` | the training log |
| `checkpoint.pt` | the trained PyTorch weights (best epoch). Both exports are made from it, so with it we can re-export later (e.g. the T41 model if your machine couldn't convert) |
| `t41/` | converter input (`magik_t41.cfg`, `calib/`), `convert.log`, and `model_t41_quant.mgk` (the int8 model for Ingenic's PC executor) |

When running `--arch yolov9t` or `yolov9n`, `out/full/` produces `model.onnx` (float export),
`model.ogx` (quantized OGX model via `tools/onnx2ogx/convert.py`), `model.conf`
(`decode = dfl`), `report.json`, `log.txt`, `checkpoint.pt`, and `ogx/`
(calibration/eval frames in `calib/` and `eval/`, plus `scales.json`).

Send `model_t31.bin`, `model_t41.onnx`, `model_t41.bin` (if present), `report.json`, `log.txt` and
`checkpoint.pt` back to the person who asked you to run this (about 9 MB). For `--arch yolov9t` / `yolov9n`
send `model.onnx`, `model.ogx`, `model.conf`, `report.json`, `log.txt` and `checkpoint.pt` instead
(the run prints this list at the end).
**Don't publish the models or the checkpoint** (no commit, release or upload): they are derived from Ingenic's
persondet weights.

## Troubleshooting

| Message | Fix |
|---|---|
| `missing Python package` | activate the venv, then repeat the two `pip install` lines |
| `torch.cuda.is_available() is False` | you got a CPU-only PyTorch: `pip uninstall torch torchvision`, then install again with the `cu128` index |
| `torch.xpu.is_available() is False` | install the XPU build from the `xpu` index, and check the Intel GPU driver, Level Zero and `/dev/dri/renderD*` access |
| wrong Intel GPU | `--device xpu:N` (the first XPU is used by default) |
| `no kernels for sm_120` / `sm_121` | PyTorch is too old for the RTX 50xx / DGX Spark: install from the `cu128` (Spark: `cu130`) index |
| `downloads failed (> 3%)` | a server or the connection hiccupped: run again, it only fetches what's missing |
| `GPU forward does not match the CPU one` | send us the output. `--device cpu` works but is very slow |
| out of GPU memory | `--bs 32` |
| slow (`img/s` low, GPU mostly idle) | the CPU can't decode images fast enough: raise `--workers` |

## Files

| Path | What |
|---|---|
| `build_model.py` | the end-to-end build described above |
| `sources.json` | public download URLs and the persondet md5 |
| `manifest/{train,val}.tsv.gz` | the dataset: image id + YOLO boxes; `classes.json` lists the classes (v2: 0 person (Open Images Person and its subcategories Man, Woman, Boy, Girl), 1 pet = cat/dog, 2 package = Open Images "Box", 3 vehicle = car/truck/bus/van/motorcycle, plus OI Limousine). Built by `data/build_manifest.py` and `data/fill_oi.py` |
| `qat/net.py` | the persondet graph in PyTorch, with fake quantisation that matches libjzdl's integer arithmetic exactly |
| `qat/train.py` | data loading, YOLO loss, AP50 evaluation, the training loop |
| `qat/export.py` | T31 export: trained model → JZDL `.bin` |
| `qat/export_t41.py` | T41 export: trained model → float ONNX for Ingenic's converter |
| `qat/yolov9.py` | YOLOv9-T and YOLOv9-N (`--arch yolov9t` / `yolov9n`): float model, DFL/TAL loss, the YOLOv9 teacher, and OGX-ready ONNX export |
| `qat/qsum.py` | T31 6-bit QSUM fake quantisation (mirrors `convert.py --target t31`) for the QAT round of the ReLU `yolov9n` |
| `eval_full.py` | AP50 over the whole val split for a finished `yolov9n` run: float and OGX int8 (writes `full_val_eval.json`) |
| `t41/Dockerfile` | the converter image (downloads Ingenic's converter and PC executor from the public magik-toolkit mirror, md5-pinned) |
| `t41/mgkrun.cc` | batch runner on Ingenic's PC executor: int8 simulation of the converted model |
| `qat/init_persondet.py` | starting weights from persondet, with the heads widened from 1 class to the manifest's classes |
| `qat/calib.py` | BatchNorm folding and activation calibration helpers |
| `qat/data_prep.py` | how the manifest's images were picked (not needed for a build) |
| `../tools/jzdl/` | the `.bin` parser/writer and the bit-exact NumPy reference runtime |

## Data and licences

Images are downloaded from their original hosts and are not redistributed here.
The boxes in `manifest/` come from [COCO 2017](https://cocodataset.org/) (annotations © COCO
Consortium, CC BY 4.0) and [Open Images V6](https://storage.googleapis.com/openimages/web/index.html)
(annotations by Google, CC BY 4.0). The images keep their own licences.

## Rebuilding the dataset (maintainers)

`train/data/` holds the tools that produce `manifest/` and the Roboflow bundle. Helpers never need
them.

| Tool | What |
|---|---|
| `data/build_manifest.py SRC` | COCO + Open Images rows for every class, from the public annotation files |
| `data/oi_coverage.py SRC` | how many Open Images candidates have every class we train boxed or verified absent (OI boxes are only exhaustive for the classes a human verified on the image, #120); also checks that `OI_MAP` holds every subcategory in the OI class hierarchy |
| `data/fill_oi.py apply SRC WORK` | run after `build_manifest.py`: adds people, pets and vehicles that nobody verified on an Open Images image, from torchvision's COCO Faster R-CNN at 0.7 (#120). OI's own boxes stay as they are. The detections are in `data/oi_dets/`, so no detector run is needed; `fill_oi.py detect WORK` remakes them for a changed manifest. Counts are in `manifest/oi_fill.json` |
| `data/fetch_roboflow.py OUT` | downloads the Roboflow Universe sets in its list. It needs a Roboflow API key (in `~/.config/roboflow/key`), checks each licence live, and keeps only public domain, CC0, CC BY or MIT. It maps class names and writes `ATTRIBUTION.md`. |
| `data/fill_labels.py OUT` | fills in the classes a Roboflow set doesn't annotate, using torchvision's COCO Faster R-CNN |

After that, append the bundle rows to `manifest/`, publish the images as a release asset, and pin its
URL and md5 in `sources.json` (`bundles`).
