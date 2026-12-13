# yolov9n experiment log

Round-by-round notes for `--arch yolov9n` (native ReLU, 384x224, distilled from `yolov9_m`). Reference numbers live in
[`models/catalog.json`](../../models/catalog.json) and [ogx-results.md](../ogx-results.md); this file keeps the history.

## Training rounds
- **r1** (`open3-yolov9n-384x224-kd-yolov9_m-r1`): 40 epochs, float. 3k val float 0.565 / 0.799 / 0.512 (0.625). Full val float 0.560 / 0.820 / 0.494 (0.625); int8 `--target t31` 0.553 / 0.739 / 0.486 (0.593). On the 600-frame int8 check: float 0.585 / 0.853 / 0.547 (0.662), int8 0.585 / 0.776 / 0.539 (0.633).
- **r2** (`...-r2`): `--qat --qat-from` r1, 30 epochs, lr 5e-4, EMA, bs 16, 16 calibration batches, Apple MPS, 16 h 49 m, best epoch 28. 3k val float 0.580 / 0.796 / 0.521 (0.632). 600-frame check: float 0.611 / 0.843 / 0.577 (0.677), OGX int8 `lut` 0.616 / 0.824 / 0.568 (**0.669**, below float as expected). Full val (`train/eval_full.py`): float 0.572 / 0.823 / 0.508 (0.634; small 0.264 / 0.408 / 0.305, medium-large 0.738 / 0.846 / 0.709), int8 0.568 / 0.798 / 0.501 (0.622). Better than r1 on float (+0.009) and int8 (+0.029). 816,960 B, passes `--strict`.

## Timing (2026-12-13, raptor daemons / `rvd` stopped, `-T -n 12`)
- T31 (Wyze Cam v3): 92.5–93.9 ms mean, same as r1; conv 85.5 ms = 92.3 %, concat 3.1 ms.
- T41 (Wyze Cam v4): 36.8 ms direct; `pipeline -e nna -d dfl -n 30` 40.9 ms total median (p95 42.4). Six heads bit-identical to the host `-e cpu` run on both cameras; every `-c` check 0 differ.
- Not measured: a same-session `yoloxn` timing.

T31 kernel work for this model (fused head convs, pools, concat) is in [ogx-kernels.md](ogx-kernels.md).
