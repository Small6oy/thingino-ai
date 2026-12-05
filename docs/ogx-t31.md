# OGX on the T31: plan (decided 2026-12-04: T31 gets ONNX through OGX)

## Why there are two runtimes today
`tools/onna` (T41, venus `.bin`) and `tools/ojzdl` (T31, jzdl `.bin`) are each a bit-exact open replacement of a
different closed Ingenic runtime, and each has its own graph executor (`onnaq.c` 2495 lines, `ojzdl.c` 1509); `ogx.c`
is a third. Shipping cameras depend on both (yoloxn is the default on v3 and v4 via raptor-hal `OJZDL=1` / `ONNA=1`),
so neither is deleted. Convergence = one format (OGX), one converter (`tools/onnx2nna`), one executor (`ogx.c`), later one
raptor-hal backend; onnaq and ojzdl are frozen (no new features) and each is retired per model once the OGX version
matches it.

## The T31 backend contract
`ogx.c` already runs with no NNA (`be == NULL`: `conv_cpu`, scalar; `ogx.mips -e cpu` runs correctly under
`qemu-mipsel`, heads byte-identical to the host). A T31 backend replaces `conv_cpu` with an MXU2 kernel that returns the
same **exact int32 sums** `S[oy][ox][oc] = sum w(int8) * x(u8 code)` with padding = padval. Everything above (requant,
SiLU table/LUT, heads, Add, pools, arena, multi-model) is shared.

## Can the ojzdl MXU2 kernels be reused? Checked in `ojzdl_mxu2.c/.h`: mostly not as they are
- They implement jzdl's arithmetic: low-bit activations (`bits`, add needs `bits_in <= 6`), int16 accumulators with
  caller-proved bounds (`|acc| <= 32767`, pair sums within int16), Q31 mult/shift requant. OGX needs full 8-bit codes
  and exact int32.
- Kernel coverage: 1x1, depthwise 3x3, the 3-channel first conv, head, pool, add, resize. **No dense 3x3**, which is most of
  yolov9-t and is the T31 slow path (tasks.md, mnv4n).
- The useful part is the instruction recipe: `DOTPS.h` pair sums + `DADDS.w` widening gives exact int32 sums
  (`ojzdl_head_mxu2` does exactly this). With activations as signed int8 `x - 128` the pair sum is at most
  2 * 128 * 127 = 32512, which fits int16 for any 8-bit data (weights are symmetric, |w| <= 127), so no data-dependent proof is
  needed. u8 codes then cost one fold at load: `B += 128 * sum(w)` per output channel, and `padval - 128` for padding.
  **Unverified**: it must be confirmed against `mxu2test` semantics and on a camera before relying on it.

## Steps
1. (done) `ogx.mips` runs under `qemu-mipsel`, bit-identical to the host.
2. Scalar baseline on a T31 board: `ogx.mips -e cpu -T -n 3 full.ogx` gives per-op times; this decides whether dense MXU2
   kernels are worth writing and whether yolov9-t is even in range (do not promise it; yolov9-s/m/c are not).
3. MXU2 int8 conv returning int32 sums: 1x1 and dense 3x3 first (the bulk of yolov9-t), then depthwise (audio and small
   CNNs), checked against `conv_cpu` by an `ogxmulti`-style test under QEMU (`-cpu XBurst2`/MXU2 as `ojzdl` uses) and on
   the board.
4. One model through both toolchains: yoloxn v1 (ships on both chips). Float ONNX -> OGX -> T41 (vs onnaq) and T31 (vs ojzdl):
   speed and detection agreement. Not bit-exact (the arithmetic differs); matching on both counts is what justifies retiring a
   legacy runtime for new models.
5. M3 as one raptor-hal OGX backend that builds for both chips.

## First T31 measurement (2026-12-04, Wyze Cam v3, Xburst, 3.10 kernel, 96 MB, `rvd` running, files in `/mnt/mmcblk0p1/ogx/`)
`ogx.mips -e cpu -T full.ogx` (static mips32r2, scalar C, `nice -n 19`, one run): **11.9 s wall, 9.6 s CPU**, all six heads
byte-identical to the host (so the whole OGX path runs correctly on a T31 with no NNA). Conv is 98.9% (11.8 s; the 104
oc%16 convs 11.0 s); add 0.10 s, avgpool 0.016 s, the rest negligible. About 0.8 GMAC in ~10 s of CPU is ~80 MMAC/s: the
conv kernel is the whole problem. **That 80 MMAC/s is a floor, not the chip's rate:** `conv_cpu` is the correctness reference
(it tests the padding bounds inside its innermost loop), and it ran niced beside `rvd` at load ~1.9.

**A grounded MXU2 rate (same day, same board, `rvd` running):** `tools/ojzdl/headtest.mips` (static, built with
`mipsel-linux-gnu-gcc`) prints PASS (504 cases against the C model: the MXU2 dot kernels are correct on this chip), and
`ojzdl_head4x4_mxu2`, which computes exactly the exact-int32 sums OGX needs (DOTPS.h pair sums + DADDS.w widening), does
2080 px x 128 ci x 24 co = 6.4 MMAC in 1.84 ms (best of 50) = **~3.5 GMAC/s, ~43x the scalar loop**. That is a best case (a 1x1-like
dot with the pixel's input held in registers; a dense 3x3 needs more loads, plus the SiLU requant and tiling). So 0.79 GMAC of yolov9-t is
>= 0.23 s at that rate; a realistic 2 to 4x derating gives roughly 0.5 to 1 s per frame. This is an estimate from one kernel, not a
measurement of a conv; it means an MXU2 dense-conv kernel is **worth writing**, and an earlier note here saying real-time yolov9-t is
not plausible was extrapolated from the scalar reference and is withdrawn. Real-time (~10 fps) is still out of reach; ~1 fps may not be.
Smaller models (yoloxn-class, which ship here) and audio remain the sure T31 targets.

## Parity: what "OGX replaces the legacy runtime" means (proposed; tolerances are the user's)
Until a row passes, onnaq/ojzdl stay the shipping path on that chip, per shipped model. "Frozen" = no new features, bug fixes continue;
all three runtimes coexist meanwhile (longer on the T31).

| Measure (existing repo yardsticks) | Bar for OGX vs the legacy runtime |
|---|---|
| Accuracy | full-val mean AP50 (the 6,223-image set; yoloxn v1 = .501 on T31 exact) within a tolerance the user sets |
| Speed in rvd | network + preprocessing + decode no slower than legacy (onnaq yoloxn ~75 ms in rvd on the v4) |
| Memory | no more than the legacy runtime's nmem (docs/benchmark.md) |
| Integration | one raptor-hal backend with the same API, builds for both chips |
| Stability | tasks.md's bar ("no reset in 15 min") extended to a soak of N hours (N: the user's) |
| Conformance | `tools/conform.py` / `backendcmp.py` pass |

## How a shipped model gets into OGX
- **T41:** the shipped yoloxn is itself post-training int8 (`export_t41.py`: float ONNX -> magik-transform-tools PTQ -> venus `.bin`;
  tasks.md: "T41 int8 sim .507 holds"). OGX's PTQ from the same float ONNX is therefore an apples-to-apples comparison; no QAT
  checkpoint or GPU team needed. The float ONNX writes the activation ceilings as a Relu/depthwise-Conv(w=-1)/Relu/Conv chain
  (`min(relu(y), t)`): the converter must pattern-match that into one clip (a code ceiling at zp 0), and OGX convs need a ReLU
  activation (today only SiLU and head). Next step: find the float ONNX (release `model-yoloxn-v1` assets or regenerate with
  `export_t41.py` from the checkpoint), `inventory.py` it for the gap list, then compare on the T110 against onnaq on the library
  venus `.bin` (speed with `-T`, detection agreement on ev1200; full-val AP50 needs the 6,223-image set, check it is on this host).
- **T31:** the export is integer-exact (the QAT forward is the camera's arithmetic), so PTQ from a float ONNX can collapse
  (tasks.md, released YOLOX). Two routes: (1) a `convert.py` option taking activation scales from the QAT checkpoint (the QAT grid,
  <= 2^bits-1 codes at scale s, is exactly representable as OGX u8 codes with zp 0; requant rounding differs slightly from jzdl's Q31;
  needs the GPU team's checkpoint); (2) a `.bin` importer, which brings jzdl's low-bit arithmetic into OGX (much bigger).

## yoloxn v1 gap list for OGX (release `model-yoloxn-v1` of Small6oy/thingino-ai, files in `~/ogxwork/yoloxn/`, not committed)
The release has `yoloxn-v1_t41.onnx` (float, 416x320, 0.354 GMAC), the venus `.bin` (T41), the jzdl `.bin` (T31), the QAT
checkpoint and the conf sidecar (4 classes person/pet/package/vehicle, anchor-based YOLOv5-style heads h8/h16/h32 of 27 channels,
`preprocess = stretch`). `inventory.py`: Conv 322, Relu 208, Add 111, Concat 15, ConvTranspose 2; every op is in the covered set.
What `convert.py` / `ogx` would still need (none of it exists yet):
1. **Clamp chain -> one activation.** `min(relu(y), t)` is built as Relu -> depthwise 1x1 Conv (w=-1, b=t) -> Relu -> depthwise 1x1
   Conv (w=-1, b=t); pattern-match it (about 100 of the 322 convs are these) into a ReLU-with-ceiling on the producing conv. No new
   executor op should be needed: ReLU+ceiling is piecewise linear with two breakpoints, so the converter can emit it as a table
   activation (the fitted 32-segment table or the exact LUT, act 3 / 5), which the fused requant already runs. To be checked.
2. **ConvTranspose 2x2/2 with kernel [[1,0],[0,0]]** (depthwise): a zero-insertion upsample; pattern-match to an op
   (zero-fill in code space = the zero point), the existing nearest Resize is not the same operation.
3. **Add 111:** OGX's QSUM-style add exists; check the scale handling when both inputs come from clamped ReLU outputs.
4. **Heads:** anchor-based, 3 x (5 + 4) channels: needs a YOLOv5-style decode (the existing `ogxdec` is the YOLOv9 DFL one) or
   the same float-head conv trick with a second decoder.
5. **Converter structure:** the converter is shaped around yolov9's SiLU fusion and Slice/Concat scale classes; ReLU networks need the
   activation detection generalized, then the usual per-layer check against the golden.
Then: compare on the T110 against onnaq on `yoloxn-v1_t41.bin` (speed with `-T`; detection agreement). Full-val AP50 needs the
6,223-image set; it is not known to be on this host yet.

## Decisions (user)
- (a) New models the legacy runtimes cannot carry (yolov9: magik crashes on Resize/Gather) go through OGX; the legacy runtimes stay the shipping path per chip and per model until parity. All three coexist. (agreed in principle: parity gates retirement)
- (b) For new models the OGX golden plus agreement with onnxruntime defines correctness; bit-exactness to the legacy `.bin` only if the importer route is chosen. (pending: parity by measurement vs by bit-exactness)
- (c) T31 board: 192.168.0.39 (Wyze Cam v3), write only under `/mnt/mmcblk0p1/`; do not stop its daemons without asking. (given)
