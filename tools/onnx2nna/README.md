# onnx2nna: ONNX -> general T41 runtime (M0 notes)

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
