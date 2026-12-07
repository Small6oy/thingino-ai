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
| yolov9-t | `dbro/frigate-detector-edgetpu-yolo9` v2.2, 320x320 (SiLU, DFL decode) | unverified | test model for the SiLU path, not shipped |

## T41 (NNA), network time
Repeat: `tools/ogx/ogxrun.sh` / `yoloxrun.sh` (`ogx-nna.mips -e nna -T -n 20`; `-c` checks every fused requant against the CPU one).

| Model | Board | OGX (ms) | Prior `act 3` (ms) | onnaq on the venus `.bin` |
|---|---|---|---|---|
| yoloxn v1 | T110 | **32.2** | 50.2 | 55.4 avg |
| yoloxn v1 | Wyze Cam v4 | — | 50.1 | 55.4 avg (44.5 best) |
| yoloxt v1 | Wyze Cam v4 | **57.3** | 86.2 | 100.6 avg (67.1 best) |
| yolov9-t | T110 | **51.8** | — | no `.bin` (the venus toolchain does not convert it) |

One process, yoloxn on the T110 (`pipeline -e nna`: NV12 640x360 -> RGB 416x320 `ojzdl_resize_nv12` 3.3 ms + `nn_run` + decode 2.1 ms):
**37.5 ms median per frame** (was 55.5 ms before QSUM became the default).

ReLU and linear convs now always emit QSUM (`act 6`, [ogx-format.md](ogx-format.md)), letting the T41 NNA requantize inside the engine
like the venus runtime (and vectorized via exact reciprocals on the T31 MXU2).

Soak: yoloxt (QSUM) for 60 minutes beside a live, streaming `rvd` (its own detector off) on a Wyze Cam v4,
`pipeline -e nna -r 2`: 7,200 frames, `nn_run` median 95 ms (p95 123, worst 400 once in the first five minutes), whole frame
median 105.5 ms, no NNA reset in `dmesg`, both streams held 25 fps. `nn_run` is slower than the 57.3 ms with the camera stopped
because the CPU is shared with the stream. Peak RSS of yoloxt (QSUM) is 8.6-10 MB (14.3 MB before raw weights were released after their first NNA run).
Not tested: sustained ISP load at night (IR), more than one model at once.

## T31 (MXU2), Wyze Cam v3
Repeat: `ogx-t31.mips -e mxu2 -T -n 12 model.ogx input.rgb out` (`-TT` per op) against `ojzdlrun.mips -n 20 [-t] model.bin input.rgb out`, same minute, `/etc/init.d/S31raptor stop` first.

| Model | OGX `-e mxu2` | ojzdl on the shipped `.bin` | Ratio |
|---|---|---|---|
| yoloxn v1 (QSUM) | **139.2 ms mean** (136.3–137.1 ms steady) | 101.3 min / 102.8 avg | **1.33–1.35x** |
| yolov9-t (SiLU) | **285.7 ms mean** (280.8–283.9 ms steady; A/B 281.9 ms) | not measured (whether ojzdl can run it is unverified) | |

*(Prior `act 3` table `yoloxn` ran 142.5–146.2 ms; unvectorized QSUM ran 350–400 ms before `qs_fit_rcp`.)*

The T31 numbers fell from 776 ms to 215 ms, then 146 ms, and now **139.2 ms mean** (136.3–137.1 ms steady) on yoloxn and from 364.3 ms to **285.7 ms mean** (280.8–283.9 ms steady) on yolov9-t through:
- vector `T_ADD` (`AVERU.b` / `DOTPS.w` + `V_TRUNC`), 3-row ring-buffered `3x3`/`1x1` depthwise and `3x3`/stem kernels (`LU1Q`/`SU1Q` pack for `ic == 24`),
- an owned L1-tiled `mx2_dot4x4` with 2-pixel pipelined requant, an exact vector 32-segment `nna_silu` path (which drops the 32 KB per-op LUTs), and small-`ic` (`<= 32`) `int16`-weight fused `1x1` kernels (`mx2_pw_i16_silu`, `mx2_pw_i16_qs`),
- a monotonicity-verified zero-correction vector QSUM path (`qs_fit_rcp`, exact over `m = 1..hi` on 7,999 of 8,000 channels / 110 of 111 ops in `yoloxn`, with an L1-tiled integer fallback for the remaining op) plus vectorized QSUM depthwise (`dw3x3_qs_fit`, `dw1x1_qs_fit`) — speeding up QSUM `yoloxn` by **2.52x** (`350.4 -> 139.2 ms`),
- MXU2 vector `A_HEAD` float requant (`mx2_head`, `5.00 -> 1.38 ms` on `yolov9-t`) and MXU2 strided row copy (`mx2_copy_rows`) for `T_SLICE` (`1.77 -> 1.15 ms`) and `T_CONCAT` (`5.94 -> 5.60 ms`, `5.25 ms` steady).

Every step kept all heads MD5-identical to `-e cpu` and `mx2test` at 0 differences on the board (`-c` 0 differ on all 114 ops of `yoloxn` and 139 convs of `yolov9-t`). Peak RSS (`VmHWM`) is **3.9 MB** for OGX `yoloxn` (against 3.0–3.4 MB for `ojzdl`) and **5.2 MB** for `yolov9-t` (down from 10.4 MB). Exact int32 sums still cost more instructions per MAC than ojzdl's int16 accumulation, so 1x parity is not expected.

## Accuracy
- **yolov9-t**: 95.7% recall against the float model's own detections (300 COCO images, t = 0.6); a second host measured 95.2% [91.6, 97.3].
- **yoloxn** (labelled AP50 on 1,200 COCO val2017 images, person / pet / vehicle mean; boxes scaled to the 416x320 stretch): float 22.5 (NV12 22.3), OGX 22.7 (prior `act 3`: 23.0 RGB, 22.8 NV12), onnaq 23.1. Prior `act 3` paired bootstrap of OGX minus onnaq gave -0.2 points, 95% [-1.2, +0.8]; COCO is not the model's domain, so the absolute values are low.
- **yoloxt**, in-domain calibration (the 100 frames the venus `.bin` was calibrated on), 1,500 val frames, person / pet / vehicle AP50: float .661 / .840 / .622, onnaq .649 / .824 / .607, OGX .662 / .830 / .622 (prior `act 3`: .659 / .831 / .622). On 999 own-camera frames, person AP50: float .732, onnaq .701, OGX .718 (prior `act 3`: .728). With COCO calibration instead the head SQNR is about 4.5 dB lower, so calibrate on in-domain frames.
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

## Tried and dropped (all bit-exact, none worth keeping)
- T41 stem im2col in 4-row bands, and a CPU byte table for the 1x1 depthwise ops: within noise or slower.
- T31 scalar integer requant (64-bit fixed point with a proven error bound and a float fallback near ties): bit-exact, but 59 against 49 ns per element for the float clamp plus `cvt.w.s`, because the 64-bit multiply costs more than this FPU's convert. The fix was SIMD, not a different scalar formulation.
- T31 int16 accumulation across channel pairs (ojzdl's trick): ruled out by the exact weight bound, since a halfword span needs 128 * sum|w| <= 32767 per output channel and the largest span that holds is 1-2 channels on yoloxn.
- T31 strip sizes of 16 and 64 (32 is best once the weights are kept in L1).
- T31 `4x2` `DADDS.h` `3x3/1` kernel (`mx2_dot4x2_3x3_s1`): bit-exact (`0 differ`), but `13.1 ms` slower on `yolov9-t` (`295.1` vs `281.9 ms`) because halving output pixel reuse (`4x2` vs `4x4`) plus the inner-loop variant switch outweighed saving half the `4x4` zero-padded boundary adds.
