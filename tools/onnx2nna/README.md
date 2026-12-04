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
