# OGX kernel work and dropped experiments

How the T31 (MXU2) and T41 runtimes got their speed, and what was tried without paying off. Current timings are in
[ogx-results.md](../ogx-results.md); everything here is bit-exact against the CPU executor unless stated.

## How the T31 `yoloxn` time fell

The T31 numbers fell from 776 ms to 215 ms, then 146 ms, 141.6 ms, **134.1–135.2 ms** on 8-bit QSUM `yoloxn` (`139.5 ms` on `act 3` `yoloxn`), and now **95.7–96.9 ms mean** with `--target t31` (matching `ojzdl`'s `94.7 ms` within `~1–2%`), and from 364.3 ms to **~281–284 ms** on `yolov9-t` through:
- vector `T_ADD` (`AVERU.b` / `DOTPS.w` + `V_TRUNC`), 3-row ring-buffered `3x3`/`1x1` depthwise and `3x3`/stem kernels (`LU1Q`/`SU1Q` pack for `ic == 24`),
- an owned L1-tiled `ojzdl_head4x4_mxu2` (shared with `ojzdl` in `tools/ojzdl/ojzdl_mxu2.c`) with 2-pixel interleaved horizontal sums, an exact vector 32-segment `nna_silu` path (which drops the 32 KB per-op LUTs), and small-`ic` (`<= 32`) `int16`-weight fused `1x1` kernels (`mx2_pw_i16_silu`, `mx2_pw_i16_qs`),
- a monotonicity-verified zero-correction vector QSUM path (`qs_fit_rcp`, exact over `m = 1..hi` on 7,999 of 8,000 channels / 110 of 111 ops in `yoloxn`, with an L1-tiled integer fallback for the remaining op) plus vectorized QSUM depthwise (`dw3x3_qs_fit`, `dw1x1_qs_fit`) — speeding up QSUM `yoloxn` by **~2.6x** (`350.4 -> 134.1 ms`),
- MXU2 vector `A_HEAD` float requant (`ojzdl_head_scale_mxu2`, shared with `ojzdl`), MXU2 strided row copy (`ojzdl_copy_rows_mxu2`, shared with `ojzdl`) for `T_SLICE` and `T_CONCAT`, and zero-copy `T_CONCAT` (`plan_concat_alias` + `qps` output pixel stride so single-consumer conv producers write directly into downstream `T_CONCAT` channels, cutting `yoloxn` concat time from `3.77 ms` to `1.14 ms`),
- **`--target t31` modular `int16` (`DADDS.h`) path**: converter support in `tools/onnx2ogx/quant.py` (`--target t31` 6-bit PTQ activations `[0, 63]` with per-channel L1 weight budget `floor(65535 / x_span)`, keeping `110/111` QSUM convs = `95.7%` of MACs within `S_max - S_min <= 65535`), load-time `[vmin, vmax]` range propagation in `tools/ogx/ogx.c`, and bit-exact wrapping `int16` kernels (`ojzdl_pw_dadds_qs_mxu2` and `ojzdl_dw_row_dadds_qs_mxu2` shared in `tools/ojzdl/ojzdl_mxu2.c`, plus `dw3x3_dadds_qs` in `tools/ogx/conv_mxu2.c`) using unsigned `uint16` arithmetic modulo `2^16` via `DADDS.h` (`-T -n 12`: `96.90 ms`, `-TT -n 4`: `95.73 ms`, vs `133.37 ms` with `OGX_NODADDS=1`, with `-e cpu`, `OGX_NODADDS=1`, and default `DADDS.h` all producing identical head MD5s and `0 differ` on all 114 ops).

`ojzdl` also shares these `tools/ojzdl/ojzdl_mxu2.c` primitives and backported 3-row L1 ring buffers for depthwise/first-conv plus 32-pixel head strip tiling, cutting its `yoloxn` time from `101.3 min / 102.8 avg` to **93.7 min / 94.7 ms avg**.

Every step kept all heads MD5-identical to `-e cpu` and `mx2test` at 0 differences on the board (`-c` 0 differ on all 114 ops of `yoloxn` and 139 convs of `yolov9-t`). Peak RSS (`VmHWM`) is **4.7 MB** (`4,808 KB`, due to pre-packed `int16` PW weight tables) for `--target t31` 6-bit `yoloxn` and **3.9 MB** (`3,940 KB`) for 8-bit `yoloxn` (against **2.5 MB** / `2,532 KB` for `ojzdl`, down from 3.0–3.4 MB) and **5.2 MB** for `yolov9-t` (down from 10.4 MB). Exact `int32` sums on 8-bit models still cost more instructions per MAC than `ojzdl`'s `int16` accumulation (`~1.42–1.43x`), while `--target t31` 6-bit PTQ unlocks modular `int16` accumulation without losing accuracy (`23.2` vs `22.7` / `22.1` AP50) and reaches `1.01–1.02x` of `ojzdl`.

## T31N: `--target t31` kernels in 4 px × 32 output 1×1 blocks and two-pixel depthwise (2026-12-10)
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

## T31 yolov9n: fused head convs, vectorized pools, concat at the bandwidth wall (2026-12-11/12)
`yolov9n` ReLU 6-bit PTQ (`yolov9n-r1.ogx`, 384x224) on the Wyze Cam v3, `ogx-t31.mips -e mxu2`, raptor stopped,
interleaved A/B against the pre-change binary (`da85bba`), `-n 20`, 3 rounds. All six head MD5s stayed identical to the
baseline throughout, and every `-c` check is 0 differ.

Kept:
- **Fused A_HEAD head convs** (`mx2_pw_head`): the int16-weight `PWI_CHUNK` dot feeds the `S + B` then `* Fl` epilogue
  per 4 px x 16 oc block (8 `LU1Q` + 16 `ADD.w` + 16 `V_CVTS` + 16 `V_FMUL` + 16 `SU1Q`, scalar C tail for `npx % 4`),
  gated on `A_HEAD`, `groups == 1`, `oc % 16 == 0`, 1x1 s1, dense input. The three head convs went 3.6 -> 2.5 ms
  (op180 2.32 -> 1.68, op186 0.58 -> 0.35, op192 0.15 -> 0.08); `oc = 3` heads stay on the old sums + `mx2_head` path.
- **avgpool pair unroll** (`mx2_avgpool`): for `C % 32 == 0`, 2 px x 2 chunks = 4 independent sum chains (v10-v29),
  the old single-chain loop kept as the odd-`OW` tail. All five pools are k2x2 s1 with odd outputs (55x95, 27x47,
  13x23). Category 1.72 -> 1.04 ms (op9 1.08 -> 0.62). Every accumulator must be initialized: MXU2 vector registers
  are not zeroed in a running pipeline, and a standalone repro (fresh process) masks the bug.
- **`mx2_maxpool5` MXU2 kernel**: separable like `nna_maxpool5` (column max into a scratch row, then row max), per
  16 B chunk 5 `LU1Q` + 4 `MAXS.b` + `SU1Q`. `MAXS.b`/`MINS.b` are signed, so inputs are XOR-0x80-biased and the
  result unbias once. Category 0.87 -> 0.09 ms.
- **3x3 dot loop swap** (`mx2_dot4x4_3x3`): px-outer / o-inner, so the input stream is read once instead of `co/4`
  times. Neutral to slightly positive (top-8 ops ~-0.4 ms, op56 -7.5%); kept for the traffic reduction.

Tried and dropped:
- **Concat copy unroll**: 4-row unrolled `LU1Q`/`SU1Q` (loads before stores, 8 GP registers) was bit-exact but changed
  nothing (op7 1.063 -> 1.064 ms). Bulk `memcpy` of the same size measures 0.74 GB/s on this board: the concat copy
  (688 KB moved by op7) is at the DRAM wall, not latency-bound, and no kernel change can beat it. Reverted.
- **Concat aliasing extension**: 12 of 27 concat inputs already alias into the output via `plan_concat_alias`; the
  rest are blocked by `consumers > 1` (structural: other consumers need dense input) or non-conv producers
  (T_SLICE/T_ADD/T_MAXPOOL/T_RESIZE write dense output). The only meaningful remaining candidate (op7's slice input)
  is worth ~0.4 ms for kernel surgery on every non-conv producer. Not worth it.
- **1x1 QSUM ILP**: `PWQ32_CHUNK` already runs 16 independent accumulators per step at 0.64 Gop/s, above the 3x3
  family's rate; there is no dependency chain left to hide.
- **3x3 weight hoisting** into registers across the px loop: 36-144 weight vectors per o group (3 ky x nc_row x 4),
  far beyond the free vector registers.
- **3x3 int16 accumulation fusion**: a 9-tap x ic dot exceeds uint16 (and saturating int16 would break bit-exactness
  against the CPU executor), which is why the C3 kernel accumulates in int32.

Full chain (`pipeline-t31.mips -e mxu2 -n 20 -d dfl`, NV12 input): nn_run median 83.3 -> **81.3 ms**, total
86.9 -> **85.0 ms**, p95 92-107 -> 90-92 ms. Per-op category totals: conv 77.2 ms (93.2%), concat 2.6, avgpool 1.4,
slice 0.7, add 0.7, resize 0.2, maxpool 0.1.

## T31: dense 3x3 of `--target t31` on `DADDS.h` (2026-12-23)
Dense 3x3 convs (`ic % 16 == 0`, `oc % 32 == 0`, activations up to 7 bits) now run on modular `int16` sums too: `ojzdl_k3_dadds_qs_mxu2` takes 4 pixels x 32 outputs per
block, the layout of the 1x1 kernel with K = 9 ic, and sweeps a band of input rows that fits 16 KB. A channel whose whole sum spans more than 65535 may still fit per
kernel row: then one 16-bit sum per row is widened to `int32` before the next row. That is the way around "a 9-tap x ic dot exceeds uint16" below. `--target t31` now
budgets dense 3x3 weights per kernel row accordingly; 1x1 and depthwise keep the whole-sum budget.

T31N, streamer running, medians, old and new binary interleaved in one session, same model files:

| Model | before | after | runs each |
|---|---|---|---|
| rv_e90 v1 (384x224, dense 3x3 only) | 98.0 ms | **56.0 ms** | 30 / 90 |
| yolov9n r2 (384x224) | 101.8 ms | **81.0 ms** | 40 |
| yoloxn v1 `--target t31` (no dense 3x3 that qualifies) | 102.7 ms | 100.9 ms (within noise) | 40 |

Same bytes: `mx2test` adds 284 dense 3x3 cases (both segment modes, the exact fit limits, sums that wrap, strides, paddings, tails, one-row bands), 0 differ on the board; heads and every `-c` op of rv_e90, yolov9n,
yoloxn (6 and 8 bits) and yolov9-t equal the CPU executor's. `yoloxn --target t31` converts to the same blob as before.
Cost: each such layer keeps a second, blocked copy of its weights (1.4 MB for rv_e90).

## Decoder: threshold before decode (2026-12-13)
`ogxdec5.c` and `ogxdec.c` now compare in the logit domain first, so an anchor that cannot reach the threshold costs no
`expf`; detections are unchanged. Wyze Cam v3, `pipeline-t31.mips -e mxu2`,
yoloxn, raptor streaming, 4 interleaved old / new rounds of 80 frames: decode + NMS median 2.56–2.65 -> **0.35–0.40 ms**.
The per-frame total (old 180.5–181.6, new 178.3–180.6 ms) is too noisy under raptor to resolve it. The camera software
is unaffected: `rvd` decodes in raptor-hal.

## Tried and dropped, other kernels (all bit-exact, none worth keeping)
- T41 stem im2col in 4-row bands, and a CPU byte table for the 1x1 depthwise ops: within noise or slower.
- T31 scalar integer requant (64-bit fixed point with a proven error bound and a float fallback near ties): bit-exact, but 59 against 49 ns per element for the float clamp plus `cvt.w.s`, because the 64-bit multiply costs more than this FPU's convert. The fix was SIMD, not a different scalar formulation.
- T31 int16 accumulation across channel pairs (ojzdl's trick): ruled out for 8-bit (`[0, 255]`) models by the exact weight bound, since a halfword span needs `128 * sum|w| <= 32767` per output channel and the largest span that holds is 1–2 channels on `yoloxn`. Instead, `--target t31` solves this with 6-bit PTQ (`[0, 63]`) and per-channel weight clipping (`S_max - S_min <= 65535`), enabling bit-exact modular `uint16` `DADDS.h` accumulation on 110/111 QSUM convs (`95.7%` of MACs).
- T31 strip sizes of 16 and 64 (32 is best once the weights are kept in L1).
- T31 `4x2` `DADDS.h` `3x3/1` kernel (`mx2_dot4x2_3x3_s1`): bit-exact (`0 differ`), but `13.1 ms` slower on `yolov9-t` (`295.1` vs `281.9 ms`) because halving output pixel reuse (`4x2` vs `4x4`) plus the inner-loop variant switch outweighed saving half the `4x4` zero-padded boundary adds.
- T31 fused 4x4 dot + requant epilogue (`mx2_dot4x4_*_rq_fit`): bit-exact (`0 differ`), but `+8.0 ms` slower on `yoloxn` conv (`144.43` vs `136.38 ms`) because reloading `B`/`Fl`/constants every `4 ch x 4 px` plus 4-byte stores cost more than `rq_strip16`'s `16 ch x 32 px` hoisted loads and 16-byte `SU1Q` stores.
