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

## T31 MXU2 conv backend (`-e mxu2`, 2026-12-04, Wyze v3): done, bit-exact
`tools/onna/conv_mxu2.c` (engine `mxu2`; `mxu2-ref` = the same algorithm in portable C for host tests). Dense convs: im2col strips of 32 pixels as int8 `x ^ 0x80`
(= x - 128), weights `[oc4][kp]` (kp = taps*ic up to 16, zero filled, -128 weights refused), `ojzdl_head4x4_mxu2` (DOTPS.h pair sums, at most 2*127*128 = 32512 so int16 holds for ANY data;
DADDS.w widening to exact int32), then `S = acc + 128 * sum(w)` per output channel (padding pixels are `padval - 128`). Depthwise: a tight scalar loop (same sums).
Two engine-side speedups that do not change a byte: the SiLU table requant goes through the 32 KB LUT (`nna_silu_lut`, built once per conv; the clamp is done in float before the rint, the rint is one `cvt.w.s`), and Add uses `nna_add_lut` (64 KB, once per op).
Build: `make ogx-t31.mips nntest-t31.mips pipeline-t31.mips mx2test-t31.mips MIPSCC=mipsel-linux-gnu-gcc`.
**Checks:** `mx2test` (random + extreme shapes/values, +-127 weights, codes 0/255, asymmetric pad, ic/oc not multiples of 16): 1,406 cases 0 differ on the board with the SIMD kernel (and on the host, portable); in `yolox_gate.sh`.
yoloxn on the v3: `-c` every dense conv 0 differ, all three heads md5-equal to the host `-e cpu` run; package golden (`nntest-t31.mips -e mxu2 -G`, both frames) passes.
yolov9-t on the v3: all six heads md5-equal to the host, 0 conv differs.
**Speed (network only, rvd stopped; with rvd running about 20% slower):** yoloxn 6.35 s -> **0.78-0.80 s** steady (run 0 1.4 s: LUT builds); yolov9-t 11.9 s -> **0.78 s** (conv 0.74 s).
Where yoloxn's time goes now: CPU requant ~0.35 s (the T31 FPU is slow, ~50 ns/element; an exact integer requant is the next lever), dense sums ~0.21 s (~1.5 GMAC/s, best-case kernel 3.5), depthwise sums ~0.2 s (scalar; an MXU2 pair-sum depthwise would fix it).
**One process, all stages, yoloxn on the v3 (`pipeline-t31.mips -e mxu2`, rvd stopped, 8 NV12 frames):** preprocess 14.6 ms, `nn_run` 781 ms, decode 2.5 ms, **total median 799 ms** (p95 824; cold first frame 1.29 s: the lazy LUT builds happen in run 0).
**The gap that matters, same board, same minute, rvd stopped: ojzdl on the shipped `yoloxn-v1_t31.bin` = 104 ms (min of 10), OGX mxu2 = 781 ms, i.e. OGX is ~7.5x slower than the legacy T31 runtime.** So the T31 "speed in rvd" parity row is not met; the levers are the CPU requant (~0.35 s), the scalar depthwise (~0.2 s) and the dense kernel (~1.5 of 3.5 GMAC/s).
Memory (VmHWM, static binary, incl. the 2.7 MB frame file): OGX mxu2 yoloxn 12.7 MB vs ojzdl 3.0 MB (the extra is mostly one 32 KB LUT per SiLU conv and a 64 KB LUT per Add, im2col scratch and the tensor arena; identical tables could be shared).
Extra tests: `mx2test` also checks `mx2_requant_lut` against `nna_requant_silu` on random sums/biases/scales/tables (incl. values far outside the table domain): 20,000 cases on the v3 (real FPU `cvt.w.s`) 0 differ; `gate.sh` now runs `mxu2-ref` on every cut, the whole yolov9 network, `nntest`, and the ASan/UBSan blob fuzz.
**QAT scales are not needed for OGX correctness:** `-e mxu2` (T31) and `-e nna` (T41) are each bit-exact to the host `-e cpu` on the same blob, so OGX outputs are byte-identical on both chips and the accuracy work (COCO AP50 23.0 vs onnaq 23.1) transfers unchanged. QAT scales would only matter for matching ojzdl's low-bit model.
**Where the time goes, measured (`ogx -T` now prints the requant share; v3, rvd stopped, final build):** yoloxn 776 ms = requant 365 + sums 411 (of which depthwise ~0.2 s); yolov9-t 779 ms = requant 260 + sums ~480. The SiLU LUTs, Add LUTs and weight repacks are now built at load, so run 0 is no longer a 1.3-1.8 s stall (yoloxn 798 ms, yolov9-t 776 ms).
**Tried and dropped: an exact integer requant.** `V*Fl` in 64-bit fixed point with a proven error bound and a float fallback within 32/4096 of a rounding tie (the tie test fails below margin 16 and the analytical bound is ~17.6, so 32 was safe) was bit-exact (20,000 random + tie-aimed cases, host and v3) but **slower** than the float clamp + `cvt.w.s` version on the v3 (59 vs 49 ns/element; a loads-and-store-only loop is already 10 ns/element): the 64-bit multiply and shift cost more than this FPU's `cvt`. The T31 core is slow at everything scalar, so requant needs SIMD (MXU2 `MULQ.w` with a per-channel pre-shift, or moving the requant into the conv epilogue) to get below ~49 ns, not a different scalar formulation.
Not done: rvd-integrated figures (M3).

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

## yoloxn v1 through OGX (release `model-yoloxn-v1` of Small6oy/thingino-ai, files in `~/ogxwork/yoloxn/`, not committed)
The release has `yoloxn-v1_t41.onnx` (float, 416x320, 0.354 GMAC), the venus `.bin` (T41), the jzdl `.bin` (T31), the QAT
checkpoint and the conf sidecar (4 classes person/pet/package/vehicle, anchor-based YOLOv5-style heads h8/h16/h32 of 27 channels =
3 anchors x 9, channel = anchor * 9 + k, `preprocess = stretch`, RGB 0..255, the model divides by 255).
Graph: Conv 322, Relu 208, Add 111, Concat 15, ConvTranspose 2. **What it turned out to need (all done, 2026-12-04, host):**
1. **Clamp chain** = `Conv -> Relu(x) -> dw1x1(w=+1, b=-t) -> Relu -> dw1x1(w=-1) -> Add(x, .)` = `min(relu(y), t)`, t uniform per layer: 104
   producers (+208 chain convs, 104 chain Adds). `quant.fusions` matches it exactly (anything else stays unfused and fails as an unsupported
   op) and the converter emits one conv with a 32-segment **table activation** (`silu_table.act_table`): ReLU domain `[0, min(t, (255 - zp) s)]`
   puts both kinks on the domain edges, so no executor change. The 7 real residual Adds are the QSUM add as before; **7 linear convs**
   (no activation, signed output) use the identity table over the whole code range.
2. **ConvTranspose 2x2/2 is all-ones** (not [[1,0],[0,0]]): depthwise, no bias = exactly nearest x2, so it maps to the existing Resize.
3. **Asymmetric pad**: 7 convs are 3x3/2 with ONNX pads `0 0 1 1` (TF SAME): conv `attr[0]` = extra bottom/right padding (`nna_node.pad_x`;
   works on the NNA oracle bit-exactly).
4. **Depthwise**: 24 dw 3x3 convs. Densified (block-diagonal) the net is 1.089 GMAC instead of 0.337; `groups == oc, ic == 1` convs now run
   as the NNA's depthwise mode (`nna_node.dw`) and per channel on the CPU path. (This is not yolov9-specific: audio will want it too.)
5. **Heads**: anchor decode `ogxdec5.c` (C == Python `yolox_dec.py` on 40 images: 0 differ, worst box diff 6e-5 px).
Results (host, 300 held-out COCO images at 416x320, agreement with the FLOAT model's detections, not mAP; same matching as yolov9):
C `-e cpu` and the NNA oracle are bit-identical to the golden; per-layer converter error 0.55 LSB (conv) / 0.60 (add); head cosine vs float
0.9987-0.9995. Recall vs float / new FP per image at t = 0.2, 0.3, 0.4, 0.5, 0.6: **95.8 / 96.3 / 94.9 / 95.9 / 93.2 %**, 0.14 / 0.08 / 0.06 / 0.04 / 0.03;
mean score delta +0.01. The shipped venus `.bin` (onnaq `-e cpu`, same decode): 79.1 / 75.2 / 72.0 / 46.4 / 27.3 % at the same thresholds, **but most of that
is a score shift, not lost detections**: its objectness logits sit about 0.3 low (head cosine vs float 0.993-0.999, scores about 0.06 lower), so a fixed
threshold drops detections. Scored at t - 0.06 onnaq reaches 91.9 / 88.5 / 80.4 % at t = 0.3 / 0.4 / 0.5 (new FP/img 0.16 / 0.09 / 0.06 against OGX's 0.08 / 0.06 / 0.04 at the
unshifted t, with OGX recall 96 / 95 / 96 %), i.e. the recall gap mostly closes and at matched operating points OGX is better on recall AND false positives. Threshold-free (AP of each runtime's ranked detections against the float detections >= t as ground truth): t=0.3 OGX .988 vs onnaq .955,
t=0.5 .982 vs .895, so OGX still ranks the strong detections closer to the float model, by a smaller margin than the recall table suggests.
**Consequence for deployment:** OGX scores track the float model (about +0.01); the legacy `.bin` scores run about 0.06 lower. The shipped `class_thresholds` (40,30,30,40) were
set against the legacy scores, so swapping runtimes without retuning them would raise detection counts (OGX scores run about 0.06 above onnaq's; the extra detections at the same t are mostly the score shift, not worse false positives: see the matched comparison above).
**Labelled AP50 (COCO val2017 ground truth on the 1,200 ev images, `tools/onnx2nna/yolox_ap.py`; person / cat+dog=pet / car+motorcycle+bus+truck=vehicle, package has no COCO class; boxes scaled to the 416x320 squash; every 4th image grayscale):**
float ONNX person 30.2, pet 19.3, vehicle 18.0 (mean 22.5); **OGX 30.5 / 20.8 / 17.6 (mean 23.0); onnaq on the venus .bin 29.8 / 20.1 / 19.3 (mean 23.1)**
(GT boxes 2513 / 138 / 831). So on a labelled metric the three are indistinguishable (differences of 1-2 points, pet has only 138 boxes), i.e. onnaq's lower recall above is the
score calibration, not worse detection. Absolute numbers are low because COCO is not the model's domain; the release's AP50s (.50 mean) come from its own data-v2 val set, which is not on this host.
Paired bootstrap over the 1,200 images (200 resamples): mean AP50 OGX minus onnaq = -0.2 points, 95% [-1.2, +0.8]. So: no measurable AP50 difference on 3 of 4 classes on COCO.
**Package is untested** (COCO has no such class; the float model fires only 20 times on class 2 at >= 0.3 here, all false positives) and it is the class the release calls fragile under T41 PTQ.
Speed in rvd end to end, memory and soak are also unmeasured. Whether this meets parity, and whether an in-domain set is needed, is the user's call.

**T110 (T41NQ, NNA, `tools/onna/yoloxrun.sh`, rvd stopped and restored, 2026-12-04):** OGX heads are bit-identical to the host CPU run (frame 400, and after 20 runs in one
process); all 114 fused requants 0 bytes differ; device detections on 60 frames identical to the host's. Steady state **OGX 59 ms/frame** (conv 54 ms,
concat 2.5, add 2.0; 111 of 114 convs oc%16) vs **onnaq 55.7 ms** (46.6 best; conv 27, concat 12, stem 5, head 4, add 6) standalone. Conv is the OGX gap (54 vs 27 ms):
the NNA depthwise/tiling path is untuned and the stem is not special-cased; concat is cheaper in OGX. Agreement with float on the 60 device frames, t = 0.3 / 0.4 / 0.5:
OGX 96 / 91 / 100 %, onnaq 77 / 68 / 40 % (unshifted thresholds; see the score-shift note above).
Per-op (`-TT`, T110): the **3-channel stem conv (op 0, 3x3/1 at 416x320, generic path with 3 of 32 lanes) is 12.3 ms of the 54 ms conv time** (onnaq's own stem path: 4.9 ms),
the first depthwise (op 1) 3.6 ms; every other conv is <= 1.6 ms. So the stem is the first thing to fix (a stem path or a 4-channel/packed input), then the rest of the conv gap (about 42 vs 27 ms).
**Stem fix (same day):** a conv with kh*kw*ic <= 32 (the 3-channel stem) now runs on the NNA as ONE 1x1 tap over 32-byte im2col pixels built on the CPU (`ogx.c`, `w2`; exact same sums;
pad positions get padval): stem 12.3 -> 6.8 ms, **whole network 59 -> 52.4 ms/frame steady state on the T110 (onnaq 55.7 standalone, 46.6 best)**; heads bit-exact, `-c` 0 differ, gate and yolox gate pass.
**First real-camera frames (192.168.0.124 ch1, 640x360, 769 raw frames over ~2 h, `OGX_NOGRAY=1`):** the scene is nearly empty: yolov9's float model has a detection >= 0.5 in only 5 frames, so `camset`
keeps **24 day + 1 night deduplicated frames (n = 25; the set was selected by yolov9's detections, not yoloxn's)**. yolov9 OGX vs float on the 24 day frames: 100% recall at t = 0.4 / 0.5 (6 / 5 float detections), 0 new FP/img, score delta +0.03.
yoloxn on the same 25: OGX recall vs float 94 / 91 / 100 % at t = 0.2 / 0.3 / 0.4 (35 / 22 / 6 float detections), new FP/img 0.12 / 0.08 / 0.32; onnaq 71 / 41 / 17 % (same score-shift effect). Empty room (`cam1_now`, 30 native frames):
float model has 6 detections at t = 0.2 and none at >= 0.3; OGX adds 0.17 FP/img at 0.2 and 0.03 at 0.3, onnaq 0.17 and 0. Tiny n: agreement with the float model, not AP; it shows the pipeline works on real frames, nothing more.
Still open (was: NNA numbers on the T110, now done above) (`tools/onna/yoloxrun.sh`: engine sums, steady-state ms/frame for both runtimes, device detections), the T31 side (MXU2 conv, QAT scales).

## T41 conv speed, step 1: 16-channel tensors in 32-byte pixels (2026-12-04, T110, rvd stopped)

Where the time was (yoloxn, `ogx-nna.mips -TT`, `ONNA_PROF` bits to switch parts off): OGX conv 48.9 ms of a 52.9 ms network; onnaq's "conv 27" excludes its stem (4.7) and heads (4.1), so like for like it is 35.6, and onnaq pays 17.4 ms in concat + add against OGX's 4.6 (whole frame: OGX 52.9, onnaq 54.4). Both call the same `nna_conv`. F writes were ~12.7 ms of OGX's conv time, of which ~5.5 ms in the 16-channel-input layers: `nna_conv` reads F straight from the tensor (`VPR0_DWR2`) only when the pixel stride is a multiple of 32, and a 16-channel tensor has stride 16, so every pixel pair went through a memcpy.

Change (`pix32_select` in `ogx.c`, no change to `nnaeng.c`/`onnaq`): on the `oracle` and `nna` engines a 16-channel u8 intermediate is laid out with 32-byte pixels (channels 16..31 are padding, never read as data: the weights for them are 0) when it is not a model input/output, its producer is a fused 16-channel conv or an Add, and every reader is a conv (not im2col), an Add (elementwise, so the layout carries through) or a Concat/Slice (they read through the stride). Add inputs and output must agree; the choice is a fixed point. The fused requant writes the pairs with `nna_vrq_drd_pair16` and `vrq.wide`. The CPU engines stay dense. `OGX_PIX32=0` turns it off (A/B timing); the arena grows 910 -> 1430 KB (yoloxn), 800 -> 1100 KB (yolov9).

Result, same boot, interleaved, rvd stopped: yoloxn `ogx -T` 53.6 -> 50.2 ms; **`pipeline.mips -e nna` median 59.9 -> 55.5 ms/frame** (preprocess 3.3 + network 54.6 -> 50.1 + decode 2.1); yolov9-t 54.1 -> 51.8 ms. Bit-exact: `-c` 114 (yoloxn) / 139 (yolov9) fused requants 0 differ, heads md5-equal to the host `-e cpu` after 20 runs, `ogxmulti` 0 differ, oracle on the host 0 differ.

**Tried and dropped (all bit-exact, none worth keeping), T110 yoloxn:**
- stem im2col as 4-row bands (columns stay in the cache) and 32-bit moves instead of byte moves: op 0 6.9 -> 6.6 ms at best, within noise; the loop is ~3.6 ms of the stem either way, so it is neither misses nor instruction count.
- the 7 per-channel 1x1 depthwise ops (2.6 ms on the NNA) as a CPU byte table per channel (exact: the table is the conv's own requant on the 256 possible sums): network 49.4 -> 51.4 ms, i.e. slower; the scalar lookup costs more than the NNA pass.
- `ONNA_PROF` bit 2 is not "requant removed" (it falls back to 16 `NNDRD` + stores per tile), so do not read a residual out of PROF=3.

## T41 conv speed, step 2: QSUM requant mode (act 6, opt-in `convert.py --qsum`; steered by the advisor, 2026-12-04)

The NNA requantizes in the engine, as venus and onnaq do for yoloxn: `u = clamp(floor((4 S + B) / T) + 128, 0, 255)`, then an optional 256-byte post table (`docs/ogx-format.md`, act 6). Only ReLU / linear convs of yoloxn (111 of 114; the 3 heads stay float, so SiLU models like yolov9 are unchanged). The default converter output, the yoloxn-v1 package and its golden vectors are untouched; the candidate blob is `~/ogxwork/yoloxn/yoloxn_q.ogx` (not committed). The converter picks an integer T per channel and widens that channel's weight scale to fit (T 26 .. 99428, 118 of 8000 channels below 128, so those channels' weights are up to ~4% coarser; venus's own records go down to T = 4), B 13M .. 0.27M in magnitude (venus's 16M); no flag bits in venus's T words (bits 26..31 only appear in head records, where the slot is a float).

**Accuracy (labelled AP50, COCO val2017 ev1200, person/pet/vehicle, `yolox_ap.py`, C cpu path):** float 22.489; current OGX 22.978 (30.456 / 20.849 / 17.630); QSUM 22.687 (30.145 / 20.570 / 17.347). **Mean drop 0.291, bar 0.3 (set by the advisor before the run; it is the user's to override): at the bar, not comfortably inside it; all three classes fell by 0.28-0.31.** Agreement with float at t=0.4: recall 95.8% -> 96.6%, new FP/img 0.055 -> 0.072 (t=0.6: 95.0% -> 93.2%); onnaq (the same requant, its own calibration) scores 23.1.

**Exactness:** C cpu == numpy golden (3 heads, 0 differ), `mxu2-ref` and the QEMU oracle agree too, `convert --strict` per-layer check passes (worst conv 0.51 LSB, with the check now using the widened scales), synth tests (ReLU, ReLU6 attr/input, BatchNorm+ReLU6) and refusals (T = 0, T = 2^26, post blob of 255 bytes) pass. **On the T110 NNA: `-c` 114 fused requants 0 differ, the 3 heads md5-equal to the host cpu.**

**Speed, T110, rvd stopped, interleaved, same boot: yoloxn network 50.7 -> 32.2 ms/frame (-18.5 ms, 36%)**, 3 runs each 32.06-32.43 vs 50.58-50.82 (the timing-only experiment had predicted 31.5). **`pipeline.mips -e nna` median 55.4 -> 37.5 ms/frame** (interleaved, 2 runs each: 55.37/55.43 vs 37.65/37.49), the original 59.9 before step 1.

**T31 (Wyze v3, `-e mxu2`, rvd stopped):** exact (heads md5-equal to the host), but slower: 1.24 s vs 0.93 s per frame for the old blob (requant 0.75 vs 0.44 s). The scalar requant first used a 64-bit division per byte (2.14 s); `nna_requant_qsum` now does a float reciprocal plus an exact integer remainder (tested against the 64-bit definition in `mx2test`, 12000 cases incl. ties and 32-bit overflow, portable and on the v3). An MXU2 SIMD requant for act 6 is the remaining lever; the T31 keeps the old blob.

## Preprocessing on the T41: NV12 640x360 -> RGB 416x320 stretch (2026-12-04, T110; part of the "speed in rvd" parity row)
It already exists, open and exact: `ojzdl_resize_nv12` (`tools/ojzdl/ojzdl_resize.c`, BT.601 full-range NV12 -> RGB as raptor-hal's `nv12_to_rgb`, then the jzdl bilinear resize; vertical + horizontal pass on MXU3, core 0).
`nv12test.t41` on the T110 (static, 200 runs, 640x360 -> 416x320): it equals the per-pixel reference path on all 680 cases on the device; **3.3 ms median with rvd stopped (p95 3.6), 4.35 ms with rvd running (p95 5.7, worst 7.9)**, against 14 ms for the per-pixel conversion + resize.
Decode of the yoloxn heads (`ogxdec5.mips`, one real frame, 8 detections at conf 0.05, 50 process launches minus 50 empty launches, so it includes reading the heads and writing the file): about 3.8 ms rvd stopped, 6.6 ms rvd running.
**Sum of the separately measured stages on the T110, rvd stopped: 3.3 (preprocess) + 52.4 (OGX yoloxn, `-T` steady state) + about 3.8 (decode) = about 60 ms/frame.** This is a sum, not a single-process pipeline; the network time with rvd running cannot be measured (two NNA users wedge the chip), so the in-rvd figure still needs the integration (M3, now an `nn_*` consumer). Legacy comparison on the same board: onnaq standalone 55.7 ms for the network; the ~75 ms "in rvd" figure in the parity table is a Wyze v4 number, not comparable.
Sensitivity of the model to this preprocessing (`tools/onnx2nna/prep_cmp.py`, float yoloxn, first 300 ev images, agreement with the PIL-from-original path every number above used): NV12 path (B) recall vs A 90.5 / 91.8 / 94.4 / 90.4 / 92.7 % at t = 0.2..0.6 (new FP/img 0.123 / 0.100 / 0.047 / 0.017 / 0.027; mean score delta within +-0.002); a plain PIL resize from a 640x360 RGB (C) gives 88.9 / 89.5 / 93.1 / 87.2 / 90.2 %. So the two-stage resample itself (original -> 640x360 -> 416x320) moves detections by as much as or more than int8 quantization does (at t = 0.5 the NV12 path agrees 90.4% with the float model's own detections, OGX's quantization 95.9%), and the NV12 + jzdl path is no worse than PIL from 640x360. Accuracy numbers on camera frames should be taken through this path, not the direct PIL one. This is agreement with the float model's own detections, not labelled AP50: whether the two-stage resample costs AP is unmeasured (`yolox_ap.py` with the COCO ground truth on this host could answer it).

**One process, all stages, yoloxn (`tools/onna/pipeline.c`, `nn.h` consumer; 2026-12-04):** `pipeline -e nna -n 60` on the **T110** with rvd stopped, 8 real COCO frames cycled through NV12 640x360: preprocess 3.31 ms, `nn_run` 53.7 ms (includes the input copy and output copies), decode + NMS 2.03 ms, **total median 59.2 ms (p95 61.4, worst 65.7)**; cold first frame 115.7 ms. On the **Wyze v3 (T31)**, scalar reference engine, rvd running, nice 19, 8 frames: preprocess 17.3 ms (MXU2 resize), `nn_run` **6.35 s**, decode 2.6 ms, total 6.37 s. So on the T31 the preprocessing and decode are already cheap and the whole cost is the missing MXU2 conv backend; the shipped ojzdl yoloxn costs 132 ms per second of video there (release notes), roughly 50x less than the scalar OGX.
**Labelled AP50 through the NV12 path** (`prep_cmp.py --ogx --dump`, `yolox_ap.py`, 1,200 COCO val2017 images, person / pet / vehicle, mean): float on PIL 22.5, float on NV12 22.3; OGX on PIL 23.0, OGX on NV12 22.8. So the two-stage resample costs about 0.2 points of mean AP50 (inside the noise of 138 pet boxes), despite the 88-92% detection agreement with the PIL path (that agreement difference is mostly low-score detections re-ordering). Integer OGX on the NV12 path vs the float model on PIL: recall 89.7 / 92.2 / 93.9 / 91.1 / 86.3 % at t = 0.2..0.6 (OGX on PIL: 95.0 / 95.7 / 95.8 / 96.7 / 95.0 %). These are COCO numbers for yoloxn, not the model's own domain.

## Decisions (user)
- (a) New models the legacy runtimes cannot carry (yolov9: magik crashes on Resize/Gather) go through OGX; the legacy runtimes stay the shipping path per chip and per model until parity. All three coexist. (agreed in principle: parity gates retirement)
- (b) For new models the OGX golden plus agreement with onnxruntime defines correctness; bit-exactness to the legacy `.bin` only if the importer route is chosen. (pending: parity by measurement vs by bit-exactness)
- (c) T31 board: 192.168.0.39 (Wyze Cam v3), write only under `/mnt/mmcblk0p1/`; do not stop its daemons without asking. (given)
