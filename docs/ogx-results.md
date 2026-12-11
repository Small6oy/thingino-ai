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
| yolov9t r2 / r3 / r4 | our trained `--arch yolov9t`, person / pet / vehicle, 280 ops, 7.4 MB (`lut`) or 2.2 MB (`pwl`); r2 / r3 at 416x320, r3 and r4 distilled from YOLOv9-M, r4 at 384x224 (0.80 GMAC) ([pretrained.md](pretrained.md)) | MIT | `ogx/detect-yolov9t-person-pet-vehicle-416x320/v1` (r2), `/v2` (r3), `ogx/detect-yolov9t-person-pet-vehicle-384x224/v1` (r4) |

## T41 (NNA), network time
Repeat: `tools/ogx/ogxrun.sh` / `yoloxrun.sh` (`ogx-nna.mips -e nna -T -n 20`; `-c` checks every fused requant against the CPU one).

| Model | Board | OGX (ms) | Prior `act 3` (ms) | onnaq on the venus `.bin` |
|---|---|---|---|---|
| yoloxn v1 | T110 | **32.2** | 50.2 | 55.4 avg |
| yoloxn v1 | Wyze Cam v4 | — | 50.1 | 55.4 avg (44.5 best) |
| yoloxt v1 | Wyze Cam v4 | **57.3** | 86.2 | 100.6 avg (67.1 best) |
| yolov9-t | T110 | **51.8** | — | no `.bin` (the venus toolchain does not convert it) |
| yolov9t r3, `lut` (trained, 416x320) | Wyze Cam v4 | **236–252** (185–288 across runs) | — | no `.bin` |
| yolov9-t (dbro), `pwl`, 320x320 | Wyze Cam v4 | **51.3–69.7** (0.79 GMAC; the 51.8 ms row above) | — | no `.bin` |
| yolov9-t (dbro), `lut`, 320x320 | Wyze Cam v4 | **122.8–161.5** | — | no `.bin` |
| yolov9t r2, `pwl` (trained, 416x320) | Wyze Cam v4 | **82–124** | — | no `.bin` (loses 20-30 AP50, see [pretrained.md](pretrained.md)) |
| yolov9t r3, `pwl` (distilled, 416x320; re-exported from the r3 ONNX) | Wyze Cam v4 | **84–118** (three runs, 84.5 / 84.3 / 117.6) | — | no `.bin` |
| yolov9t r4, `pwl` (distilled, 384x224, 0.80 GMAC) | Wyze Cam v4 | **54–71** (three runs, 54.1 / 56.1 / 71.5, interleaved with r3 `pwl`) | — | no `.bin` |
| yolov9t r4, `lut` (distilled, 384x224) | Wyze Cam v4 | **125–157** (two runs, same session as `yoloxn` 69–72 and r2 `lut` 214–241) | — | no `.bin` |

The trained yolov9t rows ran on a live Wyze Cam v4 with `rvd` stopped but the other raptor daemons (`rsd`, `rad`, `rhd`, `rod`) still running, 12 iterations per run, three runs interleaved with `yoloxn` (`yoloxn_q` 32.5–47.0 ms, `yoloxn` 51.4–67.7 ms in the same session), so the T41 figures are noisy; the ratio is stable: the `lut` yolov9t is ~5x `yoloxn`, and `r2` and `r3` are the same graph and time the same (237–252 ms vs 236–252 ms). `--act lut` (exact SiLU table) costs about 2.2-2.4x the `pwl` time here, on dbro's model as on ours; the graphs scale with MACs (ours 1.24 GMAC at 416x320 against dbro's 0.79 at 320x320: 1.6x the `pwl` time). A trained yolov9t at 384x224 has 0.80 GMAC, so about dbro's time, and the distilled r4 measured exactly that: `pwl` 54-71 ms against dbro's 51-70, `lut` 125-157 ms against 123-161. `-c`: 227 fused-requant checks against the CPU, 0 differ. The 51.8 ms row is the 208-op 320x320 proof-of-concept on a T110, so it is not comparable.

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
| yoloxn v1 (`--target t31`, 6-bit PTQ) | **95.7–96.9 ms mean** (96.3 ms min steady; 133.4 ms w/ `OGX_NODADDS=1`) | **93.7 min / 94.7 avg** | **1.01–1.02x** |
| yoloxn v1 (QSUM, 8-bit) | **134.1–135.2 ms mean** (133.2 ms min steady; 136.3 ms w/o concat alias) | **93.7 min / 94.7 avg** (was 101.3 / 102.8) | **1.42–1.43x** |
| yoloxn v1 (`act 3`, 8-bit) | **139.5 ms mean** (142.0 ms w/o concat alias) | | |
| yolov9t r3 / r2, `lut` (trained, 416x320, 280 ops) | **469–471 ms mean** (r3 470.3–479.1, r2 469.1–471.8; `pwl` 431–435) | not measured | **3.5x** `yoloxn` QSUM (133.0–133.8 ms, same minute) |
| yolov9t r4 (distilled, 384x224, 0.80 GMAC) | `pwl` **271–273 ms mean** (three runs, interleaved with r3 `pwl` 429–432); `lut` **299–300 ms** (r2 `lut` 471–472, `yoloxn` 139–140, same session) | not measured | **1.95x** `yoloxn` (`pwl`), so no yolov9t reaches 100 ms on the T31 |
| yolov9-t (SiLU) | **280.9–284.1 ms mean** (A/B concat alias `282.7–284.1` vs `280.7–282.8 ms`; concat `5.17 -> 4.08 ms`, arena `800 -> 772 KB`) | not measured (whether ojzdl can run it is unverified) | |

*(Unvectorized QSUM ran 350–400 ms before `qs_fit_rcp`.)*

Trained yolov9t on the Wyze Cam v3 (2026-12-10, `ogx-t31.mips -e mxu2 -T -n 12`, `S31raptor` stopped, runs interleaved with yoloxn): 185 convs, all `-c` checks against the CPU executor 0 differ; tensor arena 934 KB. dbro's 208-op 320x320 graph measured in the same session: 279–282 ms (`pwl`), 304–310 ms (`lut`), against `yoloxn` 133 ms, so no yolov9-t graph gets under 100 ms on the T31. `--target t31` (6-bit) does not help SiLU graphs: the int16-accumulation path only exists for QSUM convs (ReLU / linear), and the trained yolov9t has none (the converter prints no `i16_budget` line), so r3 timed 457-459 ms (`lut`) and 428-430 ms (`pwl`) against 469-470 ms at 8 bits, while its int8 AP50 on a 600-frame sample fell from 0.718 to 0.613 (`lut`) and from 0.714 to 0.252 (`pwl`). The trained model is heavier than that proof-of-concept: 1.25 GMAC at 416x320 against `yoloxn`'s 0.34, so yolov9t is a T41 candidate, not a T31 one, unless the input shrinks.

The T31 numbers fell from 776 ms to 215 ms, then 146 ms, 141.6 ms, **134.1–135.2 ms** on 8-bit QSUM `yoloxn` (`139.5 ms` on `act 3` `yoloxn`), and now **95.7–96.9 ms mean** with `--target t31` (matching `ojzdl`'s `94.7 ms` within `~1–2%`), and from 364.3 ms to **~281–284 ms** on `yolov9-t` through:
- vector `T_ADD` (`AVERU.b` / `DOTPS.w` + `V_TRUNC`), 3-row ring-buffered `3x3`/`1x1` depthwise and `3x3`/stem kernels (`LU1Q`/`SU1Q` pack for `ic == 24`),
- an owned L1-tiled `ojzdl_head4x4_mxu2` (shared with `ojzdl` in `tools/ojzdl/ojzdl_mxu2.c`) with 2-pixel interleaved horizontal sums, an exact vector 32-segment `nna_silu` path (which drops the 32 KB per-op LUTs), and small-`ic` (`<= 32`) `int16`-weight fused `1x1` kernels (`mx2_pw_i16_silu`, `mx2_pw_i16_qs`),
- a monotonicity-verified zero-correction vector QSUM path (`qs_fit_rcp`, exact over `m = 1..hi` on 7,999 of 8,000 channels / 110 of 111 ops in `yoloxn`, with an L1-tiled integer fallback for the remaining op) plus vectorized QSUM depthwise (`dw3x3_qs_fit`, `dw1x1_qs_fit`) — speeding up QSUM `yoloxn` by **~2.6x** (`350.4 -> 134.1 ms`),
- MXU2 vector `A_HEAD` float requant (`ojzdl_head_scale_mxu2`, shared with `ojzdl`), MXU2 strided row copy (`ojzdl_copy_rows_mxu2`, shared with `ojzdl`) for `T_SLICE` and `T_CONCAT`, and zero-copy `T_CONCAT` (`plan_concat_alias` + `qps` output pixel stride so single-consumer conv producers write directly into downstream `T_CONCAT` channels, cutting `yoloxn` concat time from `3.77 ms` to `1.14 ms`),
- **`--target t31` modular `int16` (`DADDS.h`) path**: converter support in `tools/onnx2ogx/quant.py` (`--target t31` 6-bit PTQ activations `[0, 63]` with per-channel L1 weight budget `floor(65535 / x_span)`, keeping `110/111` QSUM convs = `95.7%` of MACs within `S_max - S_min <= 65535`), load-time `[vmin, vmax]` range propagation in `tools/ogx/ogx.c`, and bit-exact wrapping `int16` kernels (`ojzdl_pw_dadds_qs_mxu2` and `ojzdl_dw_row_dadds_qs_mxu2` shared in `tools/ojzdl/ojzdl_mxu2.c`, plus `dw3x3_dadds_qs` in `tools/ogx/conv_mxu2.c`) using unsigned `uint16` arithmetic modulo `2^16` via `DADDS.h` (`-T -n 12`: `96.90 ms`, `-TT -n 4`: `95.73 ms`, vs `133.37 ms` with `OGX_NODADDS=1`, with `-e cpu`, `OGX_NODADDS=1`, and default `DADDS.h` all producing identical head MD5s and `0 differ` on all 114 ops).

`ojzdl` also shares these `tools/ojzdl/ojzdl_mxu2.c` primitives and backported 3-row L1 ring buffers for depthwise/first-conv plus 32-pixel head strip tiling, cutting its `yoloxn` time from `101.3 min / 102.8 avg` to **93.7 min / 94.7 ms avg**.

Every step kept all heads MD5-identical to `-e cpu` and `mx2test` at 0 differences on the board (`-c` 0 differ on all 114 ops of `yoloxn` and 139 convs of `yolov9-t`). Peak RSS (`VmHWM`) is **4.7 MB** (`4,808 KB`, due to pre-packed `int16` PW weight tables) for `--target t31` 6-bit `yoloxn` and **3.9 MB** (`3,940 KB`) for 8-bit `yoloxn` (against **2.5 MB** / `2,532 KB` for `ojzdl`, down from 3.0–3.4 MB) and **5.2 MB** for `yolov9-t` (down from 10.4 MB). Exact `int32` sums on 8-bit models still cost more instructions per MAC than `ojzdl`'s `int16` accumulation (`~1.42–1.43x`), while `--target t31` 6-bit PTQ unlocks modular `int16` accumulation without losing accuracy (`23.2` vs `22.7` / `22.1` AP50) and reaches `1.01–1.02x` of `ojzdl`.

### T31N: `--target t31` kernels in 4 px × 32 output 1×1 blocks and two-pixel depthwise (2026-12-10)
`ojzdl_pw_dadds_qs_mxu2` now runs 4 pixels × 32 outputs per block with L1 pixel chunks (as `ojzdl_pw_mxu2`), and
`ojzdl_dw_row_dadds_qs_mxu2` two output pixels per block with column chunks for rows over 16 KB; both requant two
pixels side by side. Same bytes (`-c` 0 differ on every op, heads identical to `-e cpu`).

Measured on a T31N (Xiaomi MJSXJ03HL, 1008 MHz), not the v3 above, on one input image per model. The previous and the
new binary ran interleaved; times are per run, without each process's first run. Models were converted with the pinned
`requirements.txt` on an x86-64 Linux host (yoloxn v1 with `--target t31`, 8-bit default, yolov9-t `--act pwl`).
"Stopped" means the camera's streamer (`/etc/init.d/S31raptor`) was stopped.

| | runs | before | after |
|---|---|---|---|
| yoloxn v1 `--target t31`, raptor stopped | `-T -n 12` × 5 rounds | 96.8 ms median (96.4 min) | **76.9 ms median (76.5 min)** |
| of which 1×1 / depthwise 3×3 | `-TT -n 8`, once | 70.3 / 15.4 ms | 52.6 / 11.9 ms |
| the same, raptor streaming (its own detector off) | `-T -n 12` × 5 rounds | 129.1 ms median (120.5 min) | **102.1 ms median (96.0 min)** |
| yoloxn v1 8-bit, yolov9-t (other kernels), raptor stopped | `-T -n 6` × 3 rounds | 133.6, 277.1 ms | 133.8, 276.7 ms |

`ojzdl` on the shipped `yoloxn-v1_t31.bin` on the same board, same session: 81.2 ms (fastest of 20).

## Accuracy
- **yolov9-t**: 95.7% recall against the float model's own detections (300 COCO images, t = 0.6); a second host measured 95.2% [91.6, 97.3].
- **yoloxn** (labelled AP50 on 1,200 COCO val2017 images, person / pet / vehicle mean; boxes scaled to the 416x320 stretch): float 22.5 (NV12 22.3), OGX 8-bit 22.7 (prior `act 3`: 23.0 RGB, 22.8 NV12), `onnaq` 23.1, `ojzdl` (5-bit QAT `.bin`) 22.1 (30.4 / 18.4 / 17.6), OGX `--target t31` 6-bit PTQ 23.2 (30.2 / 21.1 / 18.3; 110/111 QSUM convs = 95.7% MACs within int16 accumulator budget), OGX 5-bit PTQ 20.4 (27.7 / 17.2 / 16.3). Prior `act 3` paired bootstrap of OGX minus onnaq gave -0.2 points, 95% [-1.2, +0.8]; COCO is not the model's domain, so the absolute values are low.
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
- T31 int16 accumulation across channel pairs (ojzdl's trick): ruled out for 8-bit (`[0, 255]`) models by the exact weight bound, since a halfword span needs `128 * sum|w| <= 32767` per output channel and the largest span that holds is 1–2 channels on `yoloxn`. Instead, `--target t31` solves this with 6-bit PTQ (`[0, 63]`) and per-channel weight clipping (`S_max - S_min <= 65535`), enabling bit-exact modular `uint16` `DADDS.h` accumulation on 110/111 QSUM convs (`95.7%` of MACs).
- T31 strip sizes of 16 and 64 (32 is best once the weights are kept in L1).
- T31 `4x2` `DADDS.h` `3x3/1` kernel (`mx2_dot4x2_3x3_s1`): bit-exact (`0 differ`), but `13.1 ms` slower on `yolov9-t` (`295.1` vs `281.9 ms`) because halving output pixel reuse (`4x2` vs `4x4`) plus the inner-loop variant switch outweighed saving half the `4x4` zero-padded boundary adds.
- T31 fused 4x4 dot + requant epilogue (`mx2_dot4x4_*_rq_fit`): bit-exact (`0 differ`), but `+8.0 ms` slower on `yoloxn` conv (`144.43` vs `136.38 ms`) because reloading `B`/`Fl`/constants every `4 ch x 4 px` plus 4-byte stores cost more than `rq_strip16`'s `16 ch x 32 px` hoisted loads and 16-byte `SU1Q` stores.
