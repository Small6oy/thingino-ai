# onnx2nna: ONNX -> general T41 runtime (M0 notes)

> **Status: read from "Go/no-go" and "Whole yolov9-t, image to detections" at the bottom, and
> `HANDOFF.md`.** The sections above them are the history of how we got there (M0 notes, the first
> slice, the first blocks); their "Not yet" lists, the SiLU-table paragraph and any exact-SiLU
> simulator numbers are superseded.

Plan: ONNX -> `onnx2nna` -> own model format -> new executor beside `tools/onna/onnaq.c`, reusing
`nnaeng.c`, `nnacpu.c` and the `-e cpu|oracle|nna` backends. Not venus `.bin`.

| File | What |
|---|---|
| `inventory.py` | op histogram, I/O, Conv MACs, ops outside the planned op set |
| `silu_table.py` | generates the `nna_requant_silu` table + B/Fl from scales (no venus `.bin` needed); zmax is derived so q = 255 is reachable |
| `silu_cmp.py`, `silu_cmp.c` | bit-equality of the generator's Python kernel vs the compiled `nnacpu.c` (direct and LUT paths) |

## yolov9-t-v22 @320 (dbro/frigate-detector-edgetpu-yolo9)
- 0.787 G Conv MACs; no unsupported ops (Div/Softmax/Sub = DFL decode, float CPU).
- **`nna_conv` limits** (`tools/onna/nnaeng.c` `nna_conv`): kh, kw <= 3, stride 1 or 2, dense or
  depthwise only (no grouped, no dilation), `ceil(C/32) * kh*kw * 4 <= 288` (W RAM), planes <= 16.
- Of 140 convs, 134 fit by that check (97.3% of MACs): 48 dense 1x1, 81 dense 3x3/1, 5 dense 3x3/2.
  The other 6 are the group=4 convs of the box-regression head (`model.29/cv2.*`, Cin 64). Lower each
  to ONE dense conv with block-diagonal weights (P=2, 3x3: 2*9*4 = 72 <= 288 fits; ~4x MACs on
  ~2.7% of the total), so every conv runs on the NNA with no new ops. The classifier only checks the
  W RAM limit, not F-RAM pitch/plane limits; `nna_conv` returning -1 is the authority.
- yolov5n comparison is UNVERIFIED: a recalled ~4.5 GFLOPs at 640x640 is ~2.25 GMACs, ~1.35 G at
  640x384, so yolov9-t would be ~0.6x of its MACs. Latency will not follow MACs: yolov9-t has more,
  smaller layers, so per-op CPU cost (requant, SiLU, concat) matters more.
- Not yet checked: the 3-channel 3x3/2 stem on the generic path (onna's stems are the 6x6/2 RGBA
  one and the QSUM/float-requant 3x3/2 RGB ones).

## SiLU table
_(Superseded: the converter now uses a least-squares-fitted table, see "Go/no-go". The generator and its checks below still apply.)_
`silu_table.py` self-test: generated tables are within 1 LSB of exact SiLU quantization over
[zmin, zmax]; `silu_cmp.py` shows the Python kernel is bit-identical to the compiled
`nna_requant_silu` and LUT path (1.15 M values incl. out-of-range sums).
Open (accuracy track): every activation has zero point 128, but SiLU only reaches -0.28, so SiLU
layers use ~7 effective bits; measure before blaming PTQ. Keep zmin <= -8 (at -4 the clamp below zmin
costs up to 4 LSB). **Not yet checked against a venus table** (no venus `.bin` in the repo); do that
with `tools/nnaop/rqall.py` on a yolov5n `.bin` when one is at hand.

## M1 vertical slice: stem (+ layer 2) of yolov9-t, ONNX -> OGX -> golden -> C -> NNA oracle
Format: `docs/ogx-format.md`. Pieces: `convert.py` (ONNX -> OGX, per-channel int8, calibration with
onnxruntime), `ogx.py` (writer/reader + NumPy golden), `tools/onna/ogx.c` (executor on `nnaeng` +
`nnacpu`), `ogx_cmp.py` (golden vs C).

```
python3 convert.py yolov9-t-v22-best_320.onnx s2.ogx --layers 2     # also prints error vs float ONNX
make -C tools/onna ogx                                               # CPU engine
python3 -I ogx_cmp.py s2.ogx ../onna/ogx img.rgb                     # C -e cpu == golden
make -C tools/onna ORACLE=1 ogx && python3 -I ogx_cmp.py -e oracle s2.ogx ../onna/ogx img.rgb
```
Results (synthetic 320x320 images):
- vs the float ONNX (onnxruntime), dequantized output: 1 layer max 1.2 LSB (mean 0.26), 2 layers
  max 2.8 LSB. This is the check that catches converter bugs (transposed weights, wrong zp/padval,
  dropped bias), which bit-exact golden == C cannot see.
- C `-e cpu` == golden, and `-e oracle -c` (NNA engine sums == CPU conv, output == golden): 0 of
  409600 / 204800 bytes differ, for the 3-channel 3x3/2 stem (generic `nna_conv` path, ps = 3,
  no stem flag needed) and the 16->32 3x3/2 layer (padval 128).
- Sums are over RAW uint8 codes, so `B = rint((bias - zmin)/s_acc) - zp_in * sum(w)`; the stem has
  zp 0 / padval 0, later layers 128.
- Only a plain Conv+SiLU chain converts so far; layer 3 of yolov9-t starts with a Slice.

Oracle caveat: `tools/onna/oracle/prelude.h` lacks `port_phase[2]` that newer QEMU `ingenic-nna.c`
has; this session built the oracle from a patched copy of the prelude outside the repo.
Not done: MXU3 requant (`nna_vrq`) on the device, multi-layer calibration on real images.

## M1 blocks: yolov9-t through model.4 (44 ops: Conv+SiLU, Slice, Concat, AvgPool 2x2/1, Add)
_(History: MaxPool, Resize, heads and decode are done since, see the last section; the accuracy numbers here are from synthetic images and the superseded exact-SiLU simulator.)_
`convert.py` is now a graph pass (fuses Conv->Sigmoid->Mul, `--until TENSOR` cuts the graph, an
unsupported op inside the cut is an error naming it). Verified, CPU engine and `-e oracle -c`, all
bit-exact vs the golden (0 bytes differ): the ELAN block (Slice x2, 3x3 convs, 4-input Concat), the
AvgPool 2x2/stride 1 (160 -> 159 -> 79x79) feeding a 3x3/2 conv on an odd size, and model.4 with its
nested CSP blocks and four Adds.
Per-layer check (each conv fed the dequantized golden input vs a float conv with the SAME quantized
weights): worst 1.0 LSB, so converter + kernel + table + requant are right. The larger errors (up to
6 LSB per layer, ~23 LSB end to end by model.4) are int8 WEIGHT quantization on layers with outlier
weights (per-channel max/mean up to 22), plus rare pixels above the synthetic calibration range.
Both are accuracy-track items (real calibration images, percentile/clipped weight scales, QAT).
Not yet: MaxPool 5x5, Resize, grouped head convs, DFL decode, float head output (the loader still
rejects non-u8 tensors), multi-output save, the 6 `group=4` head convs.

## Go/no-go: whole-network int8 fake-quant (evalsim.py), published yolov9-t-v22 @320, PTQ only
`evalsim.py` simulates the full int8 network in onnxruntime (int8 per-channel weights, u8 activations
with the converter's class scales and zero points, Slice/Concat/MaxPool/Resize on the grid, float head
convs and DFL decode) and scores detection agreement against the float model. `convert.py` and
`evalsim.py` share `quant.py` and one saved scale table (`--scales FILE`, calibrated once;
`--validate` asserts the converter's tensor scales equal it). Activation modes match the converter:
`pwlfit` (default) = `convert.py --act pwl` (the fitted table), `exactlut` = `convert.py --act lut`,
`pwlinterp` = a venus-style interpolated table, `qdq` = exact SiLU (optimistic: ~5 dB). Each is validated against the golden on the model.4 cut
(per-tensor SQNR vs float, median |sim - golden| 0.05-0.12 dB; at the cut 17.4 vs 17.4 dB for pwlfit).
Data (scratch dirs, never committed): `--cal` 100 COCO val2017 images, `--eval` 1200 disjoint ones
(ids from `train/manifest/val.tsv.gz`), every 4th grayscale, squash-resized to 320x320 as Frigate
does. Decode as dbro's `frigate_shim.py`; float detections at conf 0.6 are the pseudo ground truth
(872; 305 in the first 400 images, 565 in the other 800). Wilson 95% CIs.
Calibration statistic (quant.py): a class's `hi` is the k-th largest per-image max over the
calibration images (kmax, default 5), `lo` the k-th smallest per-image min; zp 'fit' makes
[lo, hi] span 0..255.

**Finding: venus's 32-segment SiLU table loses accuracy only because its lines interpolate at the
segment edges.** A chord of SiLU's convex middle always overshoots, so the error is one-signed and sits
exactly where activations live (|z| < 4). Fitting each segment's line by least squares (segments need
not join; same table format, same fast vector requant) removes it.
Symmetric operating points (float >= t vs quantized >= t; a detection matches when the class is the
same and IoU >= 0.5), held-out 800 images (kmax chosen on the first 400), zp fit, kmax 5. Detections
are decoded once at 0.05 (`--dump` saves them), which equals decoding at each t because greedy NMS
only lets a higher-scored box suppress a lower one:

| t | float dets | recall, fitted table [95% CI] | new FP/img | recall, interpolated table | new FP/img |
|---|---:|---|---:|---|---:|
| 0.4 | 976 | 94.8% [93.2, 96.0] | 0.052 | 88.3% [86.2, 90.2] | 0.018 |
| 0.5 | 773 | 96.4% [94.8, 97.5] | 0.025 | 87.2% [84.7, 89.4] | 0.003 |
| 0.6 | 565 | 95.0% [92.9, 96.5] | 0.029 | 84.8% [81.6, 87.5] | 0.006 |
| 0.7 | 372 | 93.8% [90.9, 95.8] | 0.016 | 80.1% [75.8, 83.8] | 0.001 |

Gray subset (night-IR stand-in) at t = 0.6: fitted 94.8% [90.1, 97.4], interpolated 80.6%. Matching is
one-to-one (greedy by float score; it changed no recall or FP number against the earlier
many-to-one matching). Signed score delta (quantized - float) over matched pairs, held-out 800:
fitted table mean -0.002 to -0.004 (median |delta| 0.008-0.015), i.e. a small bias next to noise;
**interpolated table mean -0.024 to -0.039** (median |delta| 0.022-0.032), i.e. its scores are
shifted down by ~0.03, which explains both its lower recall and its lower false-positive rate (a
threshold lowered by ~0.03 would recover much of it). The fitted table's remaining ~0.02-0.05
extra false positives per image over the float model are mostly noise, not a shift.
(An earlier version of this section reported "+0.0000 in every row, no consistent offset": that was
a bug, a scripted edit that silently matched nothing, and is retracted.)
kmax 1 / 3 / 5 / 10 on the held-out 800 (exact-LUT run, t = 0.6): 93.6 / 95.0 / 95.0 / 94.2%, all inside
each other's CI. Head SQNR: class scores 19.1 dB (interpolated 16.0 dB), boxes 36.0 dB.
Two corrections to earlier runs: (1) the DFL decode conv (weights 0..15, float in the real pipeline)
had been treated as a head conv, so its weights were int8-quantized in the simulator and the decode
ops were counted as "body"; fixed in `quant.body_and_classes` (a non-SiLU conv fed from a Softmax is
the float decode conv). (2) the 78.2% (interpolated) figure used a different calibration set and gray
assignment; the table above reruns both on the same split.
Speed: the fitted table runs on the existing all-vector `nna_vrq` requant; the exact LUT would not
(docs/nna-runtime.md speed round 4: lookup-table requant 302 ms vs vector 220 ms at that stage), which is why
the fitted table, not the LUT, is the default. Not yet checked: that `nna_vrq` matches the scalar path
on generated fitted tables (it has only been verified on venus tables), which needs QEMU
`-cpu XBurst2-MXU3.1` or the camera; `ogx` also has to fill `nna_vrq` per 32-channel block.

## Whole yolov9-t, image to detections (208 ops + C decode)
`convert.py --until <six raw head outputs>` (a fused `quant`/`convert` run; several outputs allowed) converts
Conv+SiLU (grouped convs densified to block-diagonal), Slice, Concat, AvgPool 2x2/1, Add, MaxPool 5x5 (window
clamped to the image: padding never wins, any zero point), nearest x2 Resize, and the six raw head convs as
`A_HEAD` ops with float32 outputs (`out = f32(S + B) * Fl`, `Fl = s_acc`, `B = rint(bias/s_acc) - zp_in*sum w`;
convert asserts `S + B` cannot overflow int32). Verified:
- C `-e cpu` and `-e oracle -c` == golden on all six float32 head outputs, **bitwise** (`ogx_cmp.py`);
  per-layer: worst conv 0.86 LSB, Add 0.74, head 0.502 `s_acc` (bias rounding <= 0.5), copy ops exact;
  19 shared scale classes, worst member keeps 6.7 effective bits.
- `tools/onna/ogxdec.c`: DFL decode (softmax over 16 bins x 4 sides, anchors = cell centres, row-major
  levels in order, strides 8/16/32, sigmoid class scores) + class-agnostic NMS (IoU 0.4). Tested on its own
  (`dec_test.py`): anchor/stride assumptions match the constants inside the ONNX; fed onnxruntime's float
  raw heads, boxes agree to <= 1.8e-4 px and scores to 1.5e-7 (the box difference is the last-ulp
  difference between ORT's vectorized exp and libm in the DFL softmax, scaled by the stride: it cannot be
  bitwise), and the NMS detections equal the Python decode on 100 images (70 detections).
- Real integer pipeline end to end (`e2e_real.py`: image -> .ogx via C `-e cpu` -> C decode), 300 held-out
  images vs the float ONNX, t = 0.6: recall 95.7% [92.2, 97.6], 0.023 new FP/img, mean score delta -0.003; the
  fake-quant simulator on the same images: 96.5%, 0.020, so the simulator was a faithful proxy.
Gate: `FULL=1 gate.sh model.onnx caldir evaldir` runs all of it. Not yet: `nna_vrq` check of fitted tables,
`ogx -e nna` (CPU0 pinning + `nna_pin_isp_cpu0`), the fused `nna_rq` requant, per-model-size memory arena,
real Wyze frames.
