# ojzdl: our own JZDL runtime for the T31

`ojzdl` is an open replacement for Ingenic's `libjzdl.m.so`. It runs JZDL v4 and v5 models (Ingenic's `persondet` and `yolov5` samples, and our person/pet/package detector) on the T31 CPU. The code is in [tools/ojzdl/](../tools/ojzdl/README.md); the model format and arithmetic are in [jzdl-format.md](jzdl-format.md).

**Why:** libjzdl already ships in Thingino and is small (609 KB), so this isn't about size. What we gain:
- **Openness:** the converter, the model and the runtime are all ours.
- **New operations:** we can add operations libjzdl lacks (our models are limited to persondet's building blocks today).
- **A fully open T31 detection path** for upstream Thingino.

The risk was speed: every millisecond of inference comes out of video and audio on a single-core T31X.

## Where it stands (2026-11-24)

| Step | State |
|---|---|
| 1. Plain C runtime, bit-exact | **Done.** Bit-identical to libjzdl on 2 models × 6 frames under QEMU, and on the camera. |
| 2. Benchmark against libjzdl | **Done.** Plain C was 2.84 s per frame on the camera, about 30× slower. |
| 3. MXU2 vector kernels | **Done. Same speed as libjzdl, slightly faster**, still bit-identical. |
| 4. yolov5 (v4 models) and a raptor-hal drop-in | **Done.** yolov5 bit-identical to libjzdl. `hal_ivs_ojzdl.c` returns the same detections as raptor's libjzdl backend, without libjzdl or libstdc++, at the same speed end to end. See "Step 4". |
| 5. Magik 1.0 kit models (v5 flag 0, 8-bit types 50/52/65) | **Done (exactness), 2026-11-25.** Seven public models from the kit's Txx YOLOv5 sample, bit-identical to libjzdl under QEMU (63/63). Also bit-identical on the v3. The 4-bit ones run on the MXU2 kernels at libjzdl's speed; 8-bit 1×1 (52) uses the head kernels' exact int32 sums, 65 and an 8-bit 46 still run in C (see below). See [jzdl-format.md](jzdl-format.md) "Magik 1.0 kit models". |

On a Wyze Cam v3 (T31X) running the full Thingino stream stack, persondet, forward only, with libjzdl and ojzdl alternating in sets of 20 runs:

| Runtime | Fastest | Average |
|---|---|---|
| ojzdl | 84–90 ms | 99–100 ms |
| libjzdl 5.4.0 | 89–96 ms | 104–106 ms |

Our person/pet/package model (24-channel heads) runs at the same speed as persondet: 94 ms fastest, against libjzdl's 94 ms.

## How exactness is checked

`tools/ojzdl/gate.sh` runs every model × frame through four runtimes and requires the output to be identical byte for byte:
- libjzdl's output (`jzdlrun`, under QEMU with `-cpu XBurstR2`);
- ojzdl built for MIPS, under the same QEMU;
- ojzdl built natively (the plain C path);
- the NumPy reference `jzdl_ref.py`.

The frames are two real ones (a COCO image and a camera frame) plus four synthetic ones that push the clamps: uniform noise, all black, all white and a 2-pixel checkerboard. The result is **36/36 bit-identical**: 11,707 output floats for persondet and 15,607 for our model. On the camera, ojzdl and libjzdl produce the same output md5 as the QEMU run on both real frames, for both models.

The gate was re-run after every optimisation, and every camera build was checked the same way.

## Step 1: the plain C runtime

- C99 with no dependencies, built with `-Wall -Wextra -Werror -Wshadow -Wstrict-prototypes -Wformat=2`.
- **Loading** validates every field the runtime relies on: counts, ranges, weight sizes, shapes, the chain of activation widths, and graph order.
- **Layer set:** it runs persondet's layer types: 16, 46, 73, 74, 53, 33, 75, 69 (mode 4), 71, 51 and 76. Any other type or mode is refused at load time, never guessed.
- **Arithmetic** follows [jzdl-format.md](jzdl-format.md) "Arithmetic":
  - activations are signed-offset int8, and padding uses the activation zero;
  - first conv: Q31 with int64 math;
  - 1×1 and depthwise: `wrap16(acc + bias)`, an int16 multiply with `>> 15` (floor), a rounding shift and the ReLU clamp;
  - heads: `float32(acc + bias) * scale`, built with `-ffp-contract=off` so no FMA changes the rounding.

## Step 3: MXU2 kernels

The T31's SIMD unit is MXU2: 32 × 128-bit registers on COP2. The toolchain has no MXU2 support, so each instruction is emitted as a `.word`.
- **Encodings** come from the field layouts in QEMU's `target/mips/tcg/mxu2.decode` (the Ingenic-focused gtxaspec fork).
- **Semantics** come from that fork's `mxu2_helper.c`, which follows the "MXU2 Programming Manual rev 2.16" and silicon where they differ.
- **`mxu2test`** checks every instruction form the kernels use against a C model, on 2,000 random vectors each, plus unaligned load/store offsets. It passes under QEMU and on the camera.

libjzdl's code was only scanned to see which instructions it uses (`tools/ojzdl/mxu2dis.py`). The kernels are written from the semantics, not copied.

**The arithmetic maps one to one:**
- `DADDS.h`: signed byte pairs summed into wrapping 16-bit lanes. This is exactly libjzdl's weight block (16 outputs × 2 inputs = 32 bytes) and its int16 accumulator.
- `MULQ.h` is `sat16((a·m) >> 15)`, the floor multiply. It differs only when a = m = −32768.
- `SRAR` is the rounding shift.

**Fallback to C.** Each kernel's limits are checked per layer at load time, and a layer outside them uses the C path, so the output never depends on which path ran. The limits:
- **1×1:** channels multiple of 16, shifts 0..15.
- **Depthwise:** stride 1, pad 1, the pad slot's weight 0.
- **First conv:** 3×3 × 3 channels, padding-slot weights 0, and a weight bound that keeps the int16 accumulator from wrapping.
- **Heads:** 16-bit pair sums.

**Kernels:**

| Layer | Scheme |
|---|---|
| 1×1 (53, 74) | 4 pixels × 32 outputs per block (two 16-output groups; a last group of 16 uses 4 × 16). Each weight block is loaded once per input pair; `REPI.h` broadcasts each pixel's input pair to 16 `DADDS.h`. When the input is over 16 KB, the weights are under 32 KB and co > 32, the pixels go in ~4 KB L1 chunks, and every output group sweeps a chunk before the next. Requant: `ADD`, `MULQ.h`, `SRAR.h`, clamp, `SHUFV` narrow, store. |
| 1×1 + pool (74) | Fused: convolve two input rows into a small scratch buffer, then `MAXS.b` pools them into one output row. |
| Depthwise (73) | 3-row L1 ring buffer (`ojzdl_dw_row_mxu2`); the 10 weight vectors stay in registers per 16 channels. Per pixel: 9 tap loads, `SHUFV` interleaves the tap pairs, then `DOTPS`/`DADDS` and the same requant. Two output pixels per `asm` block (an odd last pixel alone), their chains interleaved; rows over 16 KB go in column chunks. |
| First conv (46) | 3-row L1 ring buffer (`ojzdl_first_mxu2`). Each kernel row is 9 contiguous HWC bytes, so it is the 1×1 scheme with rows as inputs. The Q31 requant is vectorised too: `DOTPS.w` widens even and odd outputs to words, then `ADD`, `MULQ.w`, `SRAR.w`, clamp, and `SHUFV` + `ORV` narrow. |
| Heads (51) | 32-pixel strip-tiled `ojzdl_head4x4_mxu2` (`DOTPS.h`, then `DADDS.w` against a ones vector for an exact int32 sum, with hoisted controls, interleaved horizontal sums, and `nc == 1/2/3` unrolls), followed by vectorized float scale (`ojzdl_head_scale_mxu2`). |
| Concat (71) | Vectorized strided row copy (`ojzdl_copy_rows_mxu2`, 16/32/64-byte `LU1Q`/`SU1Q` paths), for the inputs that are not written in place: a 1×1 or eltwise input whose only reader is the concat is written into the concat output by its producer. |
| Pool (75), input | `MAXS.b`; the input's `rgb − 128` is `rgb XOR 0x80` (`XORIB`, 64 B/step unrolled in `ojzdl_input_mxu2`). |

**Memory:** one arena holds every activation, with offsets planned at load from each blob's live range, plus one scratch buffer. A concat input written in place has no storage of its own. Both are 64-byte aligned and touched once at load time, so a frame does no allocation and takes no page faults. With 3-row ring buffers for depthwise/first-conv and 32-pixel strip tiling for heads, `yoloxn` uses a 910 KB arena (918 KB since concat inputs are written in place) and 10.4 KB of scratch (`VmHWM` **2.5 MB** on the camera).

Weights are held once. A 1×1 or depthwise layer that runs on the MXU2 kernels keeps only the MXU2 block layout; the C path reads that layout too (tail pixels, `OJZDL_SIMD=0`). Every other layer keeps only the natural layout. The first conv keeps both (a few KB). The model file is not kept: the requant arrays and head bias/scale are copied out at load. The layout is chosen before anything is allocated, so the load leaves no freed copies in the heap. For yoloxn_v1 (v4 file, 864 KB) on the T31 build this took the heap after one forward from 4.44 MB to 2.76 MB, with identical output.

**Progress on the camera** (persondet forward, fastest of 5–20 runs):

| Version | Forward |
|---|---|
| Plain C | 2,837 ms |
| + MXU2 1×1 | 1,228 ms |
| + depthwise, first-conv accumulation | 212 ms |
| + arena, fused pool, heads | 141 ms |
| + first-conv vector requant | 89 ms |
| + vector input conversion | **84–90 ms** |

**Per layer now:**

| Kind | Time |
|---|---|
| 1×1 | 33.4 ms |
| 1×1 + pool | 11.7 ms |
| depthwise | 12.5 ms |
| first conv | 5.9 ms |
| heads | 2.7 ms |
| the rest | 0.7 ms |

QEMU numbers are not a guide to the camera: QEMU emulates MXU2 with helper calls and runs scalar code cheaply. Profile on the camera.

`tools/jzdl/jzdlbench.cpp` times libjzdl the same way `ojzdlrun -n` times ojzdl: input + run, N times, after one load.

## Step 4: yolov5 (v4 models) and a raptor-hal backend (2026-11-24)

**4a. Version-4 models.** Upstream Thingino's detection option (`IVS_DETECT`) ships Ingenic's `magik_model_yolov5.bin`, a version-4 model. ojzdl now runs it, and it is **bit-identical to libjzdl**: 54/54 in the gate (3 models × 6 frames × 3 runners) and both real frames on the v3. The rules are in [jzdl-format.md](jzdl-format.md) "Version 4".
- v4 weights are stored plain. ojzdl repacks them at load into the v5 block layout, so one set of MXU2 kernels serves both versions.
- The depthwise kernel gained stride 2 and asymmetric pads. Type 78 and nearest-neighbour upsample run in C.
- On the v3, yolov5's forward takes 184–187 ms with ojzdl and 175–183 ms with libjzdl (fastest of 10): within 3–5 %.

**4b. raptor-hal backend.** `src/hal_ivs_ojzdl.c` implements `hal_jzdl_create` / `_detect` / `_destroy` (the API rvd calls) on ojzdl, built with `OJZDL=1` instead of `JZDL_INCLUDE`. It is a drop-in: rvd doesn't change, and the hal no longer needs C++, libjzdl.m.so (609 KB) or libstdc++ (2.2 MB).
- **Preprocessing** is exact. `ojzdl_resize` reproduces `jzdl::resize` (see "Preprocessing" in jzdl-format.md), and NV12 is converted to RGB one row at a time with the C++ backend's formula, so there is no full-frame RGB buffer.
- **Decode and NMS** are the same code as `hal_ivs_jzdl.cpp`, plus one fix: a model whose output is smaller than the 3-head YOLOv5 decode reads is rejected with an error. The C++ backend reads out of bounds instead; with persondet it segfaults.
- **Checked:** `tools/ojzdl/haltest.c` drives both backends on real 640×360 NV12 frames. Detections are identical in every box and confidence bit (52 boxes under QEMU, 40 on the v3).
- **Speed on the v3, end to end** (yolov5, `hal_jzdl_detect`, fastest of 12):

| Stage | C++ + libjzdl | ojzdl backend |
|---|---|---|
| NV12 → RGB + resize | 19.6 ms | **16.5 ms** |
| inference | 179–181 ms | 192–194 ms |
| decode (same code) | 22–24 ms | 22–23 ms |
| total | 243–246 ms | 247–248 ms |

- The ojzdl objects are built at `-O2`. At raptor-hal's default `-Os`, inference was 205 ms.

**4c. Live test in rvd on the v3 (2026-11-24).**
- **Build:** rvd from the soak's raptor source (db94990, N-stream) with `IVS_DETECT=1 JZDL_LIBS=`, using raptor branch `ivs-jzdl-libs`, which makes the JZDL link libraries a variable. It is linked against the `OJZDL=1` hal and built with xb's SDK and make line in a private tree. rvd is 232,816 B, and NEEDED has **no libjzdl.m.so and no libstdc++**.
- **Config:** `[motion] algorithm = yolo`, `model = /tmp/…/magik_model_yolov5.bin`, defaults otherwise (conf 0.40).
- **Result:**
  - rvd logged `JZDL: model loaded (320x416x3, ojzdl)`, `ready (640x360 -> 320x416, 4 classes)` and `JZDL inference thread started`.
  - `raptorctl rvd ivs-status` showed active/persondet. There were 0 detections at 0.40, as expected given the sample model's scores.
  - **Video unaffected:** main 20.0 fps, sub 15.0 fps (measured on the rings).
  - rvd used ~75 % CPU and the system 5 % idle. Upstream's JZDL thread runs on every frame, with no skip or motion gating, so it saturates the single core; libjzdl would too.
  - rvd's RSS was 12.1 MB, flat over the run (7.5 MB without detection). No errors or warnings, same pid throughout.
- **Not done on purpose:** a very low threshold to force detections. It would have fired HomeKit motion events. Box-for-box equality is already proven by `haltest` on the same frames.

**Findings about upstream's yolov5 path** (identical with libjzdl, so not ojzdl's doing):
- On COCO frames full of people, the best confidence is about 0.06, far below rvd's default threshold of 0.40. Even fed directly, the sample model scores below 0.01 on a squashed COCO frame. The likely cause is the transposed input header (the runtime sees a 320-wide, 416-tall image while the camera frame is 640×360, so the image is squashed). Worth raising upstream with the detection work.
- Any non-yolov5 model, such as persondet or our person/pet/package model, crashes the C++ backend (out-of-bounds decode). Ours refuses it cleanly. Those models need their own decode, which the AI task list already plans ("multi-class JZDL in raptor-hal").

## Shared MXU2 kernels with OGX (2026-12-07)

`tools/ojzdl/` (`mxu2.h` and `ojzdl_mxu2.{c,h}`) now acts as the shared T31 MXU2 ISA and kernel layer for both `ojzdl` and `tools/ogx/` (paralleling `tools/onna/` on the T41), while keeping `ojzdl`'s own file list unchanged for `raptor-hal`:
- Shared primitives: `ojzdl_head4x4_mxu2` (with OGX's hoisted controls, 2-pixel interleaved horizontal sums, and `nc == 1/2/3` unrolls), `ojzdl_head_scale_mxu2` (vector float head scale), `ojzdl_copy_rows_mxu2` (vector strided row copy), `ojzdl_input_mxu2` (64 B/step `XORIB`), and `ojzdl_vresize_mxu2`.
- Backported L1 tiling into `ojzdl.c`: 3-row L1 ring buffers for `conv_first` (`ojzdl_first_mxu2`) and `conv_dw` (`ojzdl_dw_row_mxu2`), plus 32-pixel head strip tiling.
- **Verified on Wyze Cam v3** (`yoloxn-v1_t31.bin`, `rvd` stopped): `mxu2test.mips` PASS (0 failures), `headtest.mips` PASS (541 cases, 0 mismatches; `head_scale` 0.504 ms vs 1.381 ms scalar), `ojzdlrun.mips` SIMD bit-identical to `OJZDL_SIMD=0`, **93.8 ms min / 94.7 ms avg** over 20 runs (down from 101.3 / 102.8 ms), scratch **10,368 B**, peak RSS (`VmHWM`) **2,528 kB**.

## 1×1: 4 × 32 blocks and L1 pixel chunks (2026-12-09)

The old 1×1 step already issued back to back: 8 independent accumulators cover `DADDS.h`'s ~6-cycle latency. The time went elsewhere:
- one `REPI.h` for every 2 `DADDS.h`;
- the whole input re-read from L2/DRAM once per 16 outputs.

`ojzdl_pw_mxu2` (same API, preconditions and results) now runs:
- **4 pixels × 32 outputs per block** (`pw32_block`):
  - accumulators v0..v15; each `REPI.h` feeds 4 `DADDS.h`, and the input is read once per 32 outputs;
  - the bias, mult and shift of the 32 outputs are reloaded per block into v16..v27;
  - a layer with co % 32 == 16 runs its last group on the old 4 × 16 block (`pw16_block`).
- **L1 pixel chunks** when the input is over 16 KB, the weights are under 32 KB and co > 32 (more than one pass over the input): every output group sweeps a ~4 KB chunk of the input before the next chunk.
  - A smaller input already stays in L1; chunks there measured within ±5%.
  - Bigger weights keep the group-outer order. Re-reading 32–64 KB of weights per chunk lost: 13×10, 256 → 256 went 0.95 → 1.09 ms.

**Exactness:**
- `gate.sh` PASS, 72/72: yoloxn3-v1, yoloxn-v1, Ingenic persondet and yolov5 × 6 frames. Each frame: libjzdl (QEMU) == ojzdl mips (QEMU) == ojzdl native == `jzdl_ref.py`.
- `pwtest` against the C arithmetic: 2744 cases, under QEMU and on the camera.
- On the camera, the old binary == the new one == `OJZDL_SIMD=0` for the 4 models, on a camera frame and a noise frame.

**Speed.** Measured on a T31N (Xiaomi MJSXJ03HL, 1008 MHz) with `S31raptor` stopped, not on the v3. The table gives fastest-of-20 forwards (input + run), with old and new binaries interleaved over 4 rounds (per-round minima within 0.4 ms). 1×1 is the `-t` sum of types 53 and 74. libjzdl 5.4.0 (`jzdlbench`) ran in the same session:

| model | 1×1 layers | forward | libjzdl |
|---|---|---|---|
| Ingenic persondet (fused 1×1 + pool, co up to 512) | 45.2 → 38.4 ms | 64.1 → **57.2 ms** | 68.6 ms |
| Ingenic yolov5, v4 (co 48/96/192: the 16-output tail) | 84.3 → 63.8 ms | 116.2 → **95.6 ms** | 134.5 ms |
| yoloxn-v1 | 61.4 → 49.0 ms | 93.8 → **81.3 ms** | 106.7 ms |
| yoloxn3-v1 | 61.9 → 49.0 ms | 88.2 → **75.6 ms** | 104.2 ms |

**Shape sweep** (the previous `ojzdl_mxu2.c`, symbols renamed, linked beside the new one; outputs byte-compared, times interleaved, on the camera):
- **Coverage:** ci and co each in {16, 32, 48, 64, 96, 128, 192, 256, 384, 512}, npx in {104, 520, 2080}. That's 300 shapes, 0 mismatches.
- **Speed:** new/old median 0.78, range 0.42–1.00. No shape is slower. co = 16 keeps the old block (0.93–1.00).
- **Chunks:** on the 106 shapes that take them, the time is a median 0.93 of the same kernel without chunks, worst 1.02. For example, 2080 px, 32 → 512 runs at 0.44 of the old time with chunks and 0.59 without.

**Still slow.** The ci = 16 layers at 104×80 stay at ~3.5–3.9 GMAC/s: with one 16-byte chunk per block, zeroing and requant dominate.

## Depthwise: two pixels per block (2026-12-10)

`ojzdl_dw_row_mxu2` ran one output pixel per `asm` block. A 16-channel pixel is:
- 9 tap loads and 10 `SHUFV`;
- per half, a 5-deep `DADDS.h` chain (5.8-cycle latency each);
- a serial requant.

So the in-order core mostly waited: ~81 cycles per 16-channel pixel for ~45 instructions.

**Two pixels per block** (`DW2_ROW`):
- Pixel A and the next output pixel B (accumulators v5/v6, taps v7/v30, temp v31) load their tap pair, then interleave and accumulate step by step, and run their requants side by side.
- The second `SHUFV` of a pair writes over the tap it reads.
- B is stored with the indexed store `SU1QX`, new in `mxu2.h` and checked in `mxu2test`.
- An odd last pixel uses the one-pixel block.

**Column chunks:** when the three rows are over 16 KB, every 16-channel group sweeps a chunk of output pixels while its rows are in L1. Before, each group re-read the whole rows, at ~4× the cycles per pixel.

**Results:**
- **Kernel alone** (`dwtest` at yoloxn3's shapes, rows in L1): 81 → 54 cycles per 16-channel pixel.
- **Old vs new kernel, same binary** (c 16–512 × wo 13–104 × stride 1 and 2, 80 shapes, 0 mismatches): median 0.75, range 0.54–0.96. Largest win: 104 px, c 512, stride 2 went 18.2 → 9.9 ms.
- **In the nets** (T31N, `S31raptor` stopped, `-t` sums): depthwise 11.1 → 8.8 ms (yoloxn3, yoloxn), 9.1 → 7.1 (persondet), 9.1 → 7.3 (yolov5).

**Tried and rejected**, measured in the net on yoloxn3, depthwise 8.8 ms with the new kernel:
- reading interior pixels straight from the input instead of the ring copy: 9.6 ms (the strided reads miss and stall the kernel, while the copy streams each row once);
- the ring copy with `ojzdl_copy_rows_mxu2`: no change, since the copy is DRAM-bound;
- `pref` on the next input rows: 9.7 ms.

**Exactness:** `dwtest` (new): 1120 cases against the C arithmetic. `gate.sh` PASS.

## Concat inputs written in place (2026-12-10)

A concat used to copy every input into its output with `ojzdl_copy_rows_mxu2`, a few bytes per pixel and input: 4.4 ms of yoloxn3's forward, 5.9 of yolov5's.

**Now:**
- `plan_concat_in_place` places a concat input inside the concat's output, at its channel offset, when a 1×1 (53) or eltwise (78) layer produces it and the concat is its only reader.
- Its producer writes it there with the concat's pixel stride, and the concat copies only its other inputs (upsample and split outputs in these models).
- `plan_memory` starts the concat output's lifetime at the earliest such producer.
- `ojzdl_pw_mxu2` takes a destination pixel stride. Eltwise gets `ojzdl_add_rows_mxu2` (strided, constants loaded once) and a strided C path.
- It is off with `ojzdl_keep_blobs(n, 1)`, so probing still sees whole blobs. Without it, `ojzdl_blob` refuses an in-place input.

**Results** (T31N, `S31raptor` stopped, `-t` sums):
- **Concat:** 4.33 → 1.30 ms (yoloxn3), 4.32 → 1.27 (yoloxn), 5.90 → 1.99 (yolov5).
- **The strided add** costs +0.2–0.3 ms.
- **Arena:** yolov5 1690 → 1430 KB; yoloxn +8 KB, because the concat outputs live longer; yoloxn3 and persondet unchanged.
- **persondet** has no eligible input, and its 1×1 layers come out ~1% slower. That's register allocation around the new stride argument, not code placement: it's the same with 32-byte aligned functions and loops.

**Exactness:**
- `pwtest` also writes with a wider stride, with the bytes between pixels checked (5488 cases).
- `eltest` (new): the contiguous add over every input pair × bits, the strided one on random rows with the gaps between pixels checked.
- Whole nets are identical on the MXU2, `OJZDL_SIMD=0` and host builds.
- `gate.sh` PASS.

## Aligned arena and scratch (2026-12-10)

Scratch, which holds the depthwise and first-conv ring rows, came straight from `malloc`. It was 8-byte aligned, at an offset that moved with the binary's size. In one build it landed at 40 mod 64, and 16-byte tap loads split across 32-byte cache lines. The arena and scratch are now `posix_memalign(64)`: yolov5's forward goes 91.1 → 90.4 ms and persondet's 56.1 → 55.7; the others move by 0.2 ms or less.

**The three changes together.** T31N, forward fastest of 20 (input + run), interleaved over 4 rounds (ojzdl per-round minima within 0.4 ms). `S31raptor` stopped, and in a second run streaming with detection off. Every output is identical to the previous ojzdl and to `OJZDL_SIMD=0`. libjzdl 5.4.0 ran in the same session:

| model | stopped: before | after | streaming: before | after | libjzdl (stopped) |
|---|---|---|---|---|---|
| yoloxn3-v1 | 75.7 ms | **70.6 ms** | 93.4 ms | **87.2 ms** | 104.5 ms |
| yoloxn-v1 | 81.2 | **76.2** | 99.6 | **92.8** | 107.1 |
| Ingenic yolov5 | 95.8 | **90.4** | 119.6 | **109.6** | 134.6 |
| Ingenic persondet | 57.3 | **55.7** | 68.0 | **65.6** | 68.2 |

## T31 frame input on MXU2 (2026-12-10)

`ojzdl_resize_nv12` makes the model input for both runtimes: ojzdl, OGX (`tools/ogx/pipeline.c`, raptor-hal's `hal_nn_resize_nv12`). On the T31 only its vertical pass ran on the MXU2. The NV12 → RGB conversion and the horizontal pass were C. Both are on the MXU2 now, and the output is the same bytes.
- **Conversion** (`ojzdl_nv12_rgb_mxu2`, 16 pixels per pass). `XORIB` turns the UV pairs into int8 u, v, and `DOTPS.h` against small constants gives one halfword per pixel pair. Each product the C formula takes is split so every term fits int16: `(359 v) >> 8 = v + ((103 v) >> 8)`, `(454 u) >> 8 = u + ((99 u) >> 7)`, `(88 u + 183 v) >> 8 = v + ((88 u - 73 v) >> 8)`. Even and odd luma sit in halfword lanes beside their pair's terms, and the sums are clamped with `MAXS`/`MINS`. `SHUFV`s interleave the channels to RGB bytes.
- **Horizontal** (`ojzdl_hresize_mxu2`, 8 outputs per block, 4 blocks interleaved). One `SHUFV` gathers each output's two source bytes from a 32-byte window. The 11-bit coefficients are split as `a >> 4` and `a & 15`, so `(p0 a0 + p1 a1) >> 4 = (p0 (a0 >> 4) + p1 (a1 >> 4)) + ((p0 (a0 & 15) + p1 (a1 & 15)) >> 4)` is exact, and both `DOTPU.h` sums fit 16 bits. A block whose taps span more than 32 bytes (downscales beyond ~3x), or whose window would pass the row's end, runs in C.
- **Vertical:** `ojzdl_vresize_mxu2` now does 32 bytes per pass, as two independent chains.
- New encodings `DOTPU` and `SRLI` (mxu2.h), both covered in `mxu2test` (PASS under QEMU and on the camera).

**Exactness:**
- `nv12test` now also links `ojzdl_resize.c`'s plain C path under other names (`nv12ref.c`) and compares the MXU2 build against it in every case. Before, its two sides shared the horizontal and vertical passes. 680/680 under QEMU and on a T31N.
- `nv12test -v` hashes (one per case) equal `main`'s host build on both.
- Against libjzdl's `jzdl::resize` (`resizetest`, QEMU), the MXU2 build gives the same bytes as `main` in all 288 cases (6 images × 8 source sizes × 6 model sizes), so its agreement with libjzdl is unchanged: exact for every 640×360 source.
- Planted bugs, each caught by `nv12test` alone (mismatching cases of 680): a conversion constant off by one 570; G and B swapped 600; a clamp against the wrong register 600; the coefficients' high part `a >> 3` 600; `SRLI` 3 instead of 4 480; block 2 of 4 reading block 1's window 532; the blocks left to C skipped 640; the tail skipped 120; the vertical pass's second chain 2 bytes off 600. A harmless change (more blocks left to C) passes.

**Speed.** T31N (Xiaomi MJSXJ03HL, 1008 MHz), raptor running, with rvd running a detector of its own (~40% of a core). `nv12test` fastest of 100, 640×360 → 416×320, old and new binaries interleaved over 3 rounds:

| | before | after |
|---|---|---|
| NV12 → RGB | 4.7 ms | 1.2 ms |
| horizontal | 8.2 ms | 1.9 ms |
| vertical | 1.5 ms | 1.4 ms |
| **whole `ojzdl_resize_nv12`** | **13.75–13.93 ms** | **3.48 ms** |
| median of 100 (contended) | 20.4 ms | 3.8–5.5 ms |
| whole, `S31raptor` stopped (3 rounds) | 13.67–13.68 ms | 3.45–3.46 ms |

The stage rows come from a separate profile that keeps every row in memory, so they add up to more than the whole. Per frame, that's about 10 ms off the frontend of either runtime (yoloxn's forward is ~81 ms on ojzdl). The T41 is unchanged (MXU3 path).

## Next

- **8-bit kernels.** Wyze Cam v3, 2026-11-25, forward only, fastest of 5–10, raptor running (rvd with JZDL detection, so both runtimes share the CPU with it):

  | Model | libjzdl | ojzdl |
  |---|---|---|
  | ft4lim 448×256 (4-bit) | 153.5 ms | 152.9 ms |
  | sF384 384×224 (4-bit) | 55.4 ms | 53.7 ms |
  | fA320 320×192 (4-bit) | 72.4 ms | 71.5 ms |
  | yolov5 416×320 | 194.3 ms | 196.7 ms |
  | ft8fix 448×256 (8-bit), all C | 985 ms | 4,756 ms |
  | ft8fix, 52 on MXU2 (head kernels) | 985 ms | 2,053 ms |

  Type 52 runs `ojzdl_head4_mxu2`: exact int32 sums, as long as no DOTPS.h pair sum leaves int16. With 8-bit data that only happens when both weights of a pair are −128; those output channels (36 pairs in ft8fix) are listed at load and redone in C. Left, by profile: 65 depthwise in C (521 ms), the 8-bit first conv in C (363 ms; its weights break the int16 bound of `ojzdl_first_mxu2`), 52 itself (600 ms, the int32 requant is C). An int32 depthwise kernel and an im2col first conv on the head kernels would close most of the gap.

- **Upstream:** propose the raptor-hal backend and a Buildroot option to choose it.
- **yolov5 speed:** about 13 ms behind libjzdl. Its many narrow 1×1 layers and the add (still C) are the candidates. On a T31N with raptor stopped (2026-12-09), ojzdl was already ahead before the 4 × 32 1×1 blocks: libjzdl 134.5, ojzdl 116.2 → 95.6 ms. The gap above was measured on the v3 with rvd running and hasn't been re-measured there.
- **Speed:** yoloxn3's 1×1 layers are 49 of ~70 ms (T31N, raptor stopped, `-t` sum, 2026-12-10).
  - Depthwise: two pixels per block since 2026-12-10 (above). The ring row copy left in it is DRAM fetch.
  - The ci = 16 1×1 layers could start their accumulators with the first step instead of zeroing them. That needs `DOTPS.h`'s wrap at (−128·−128)·2 checked first.
