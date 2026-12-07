# OGX model format (version 1)

Written by `tools/onnx2ogx/` from ONNX, read by `tools/ogx/ogx.c` (the C executor) and
`tools/onnx2ogx/ogx.py` (the NumPy executor, which is the golden reference). It is not the venus or jzdl `.bin`.
Little-endian throughout; every blob starts 64-byte aligned (the T41 vector unit needs aligned `q`). See [ogx.md](ogx.md) for the overview.

```
header   64 B   char magic[4] = "OGX1"; u32 version = 1; u32 ntensors, nops, nblobs, flags(0);
                u64 off_tensors, off_ops, off_blobs   (off_* are file offsets of the tables)
tensors  ntensors x 96 B
ops      nops x 128 B
blobs    nblobs x 16 B  { u64 offset, u64 size }, then the blob data (64-aligned)
```

## Tensor record (96 B)
`char name[32]; u32 rank; u32 dims[6]; u8 dtype; u8 flags; u8 pad[2]; f32 scale; i32 zp;
 i32 view_parent; u32 view_ch_off; u32 view_ps; u32 reserved[1]`
- dims for rank 4 are **NHWC** (N = 1); rank 3 is HWC. Other ranks are plain row-major. The runtime
  keeps HWC uint8 code tensors with pixel stride `ps` (>= C) as `nna_conv` consumes them.
- dtype: 0 u8 code, 1 i8, 2 i32, 3 f32, 4 f16. Real value = `scale * (code - zp)`.
- flags: bit0 model input, bit1 model output, bit2 **persistent state** (reserved for recurrent caches; the
  executor ignores it and the converter never sets it).
- view: `view_parent >= 0` means this tensor is a channel slice of the parent (channel offset
  `view_ch_off`, parent pixel stride `view_ps`). Reserved for zero-copy Concat/Split; the converter always writes -1.

## Op record (128 B)
`u32 type; u32 act; u32 nin; i32 in[4]; u32 nout; i32 out[2];
 u32 kh, kw, stride, pad; i32 padval; u32 groups; u32 oc, ic;
 i32 w_blob, b_blob, fl_blob, tab_blob; i32 attr[4]` (at byte 88; zero-filled to 128 B)
- act 4 **head**: the output tensor is float32 (dtype 3) and `out = f32(S + B) * Fl` (no table); the raw head
  convs. `B` carries the bias and `-zp_in * sum w`; the converter asserts `S + B` fits int32.
- act 3 **PWL table** (the converter's default for SiLU and Sigmoid): a 32-segment table least-squares fitted per
  segment (`silu_table.py`), not interpolated at the edges (edge interpolation error is one-signed and costs
  ~16 points of detection recall on `yolov9-t`).
- act 5 **SiLU LUT** (`convert.py --act lut`): the op's table blob is `uint8[32769]` (index `t + 1`) and
  `q = lut[clip(rint(f32(S + B) * Fl), -1, 32767) + 1]` (`nna_requant_lut`); `silu_table.silu_lut`
  builds it from exact SiLU on a grid that ends where q reaches 255. LUTs are shared between ops
  (stored once). A lookup requant is slower on the camera than the vector one act 3 uses.
- act 6 **QSUM** (the converter's default for ReLU, ReLU6, and linear convs): the NNA's integer requant, the same as onnaq's
  `qsum()` with shift 2. `u = clamp(floor((4 S + B) / T) + 128, 0, 255)`, then `q = post[u]`. B is the `int32` blob as
  usual, **T is `int32[oc]` stored in the Fl blob** (1 <= T < 2^26, refused at load otherwise), and the table blob is an
  optional `uint8[256]` post map (ReLU above a nonzero zero point, a ReLU6 ceiling; absent = identity). The converter
  picks T = floor(4 s_out / (s_in sw)) per channel and widens that channel's weight scale to 4 s_out / (s_in T), so the
  multiplier is exact (only B is rounded). On the T41 NNA the requant happens in the engine (4 NNDRD of bytes per tile
  instead of 16 sums plus the vector requant); on the T31 MXU2 `conv_mxu2.c` uses a monotonicity-verified exact vector
  reciprocal (`qs_fit_rcp`, fitting 7,999 of 8,000 channels on `yoloxn`) with an L1-tiled integer fallback (`qs_exact_strip16`);
  every other engine uses `nna_requant_qsum`.
- type: 1 Conv, 2 Slice (channels attr[0] .. attr[0]+attr[1]), 3 Concat (channel axis, <= 4 inputs),
  4 AvgPool (kh x kw, stride, no pad: q = (sum + n/2) / n, integer, round half up), 5 Add
  (attr = wA, wB, B, T: the NNA's QSUM add, `out = clip(floor((64 (wA a + wB b) + B) / T) + 128)`,
  wA = rint(255 sa / smax), wB likewise, T = rint(64 255 s_out / smax), B = T/2 - 8192 (wA + wB);
  `nna_add_ref`), 6 MaxPool (kh x kw, stride, pad; the window is clamped to the image, so padding
  never wins whatever the zero point: `nna_maxpool5` for 5x5/1 pad 2), 7 Resize (attr[0] = 2: nearest,
  asymmetric, floor; `nna_upsample2`). Slice/Concat/AvgPool/MaxPool/Resize are byte/integer ops: their input and output tensors
  **share one scale and zero point** (the converter unifies them with a union-find over tensors,
  and producers quantize straight to the class scale), so there is no rescale op. act: 0 none, 1 relu, 3 silu, 4 head (float32 output = f32(S + B) * Fl).
- **Conv attr[0] = extra padding at the bottom and right only** (0 = symmetric). The output size is
  `(H + 2 pad + attr[0] - kh) / stride + 1`; a TF-style SAME conv at stride 2 (ONNX pads `0 0 1 1`) is
  `pad 0, attr[0] 1`. The converter takes symmetric pads, or top/left <= bottom/right with equal pairs.
- **Table activations are generic in the format.** In `convert.py`, SiLU and Sigmoid emit `act 3` (the 32-segment table
  through the fused requant, fitted by `silu_table.silu_table` for SiLU or `act_table` for Sigmoid over
  `[max(ZMIN, logit(0.5 s_out)), min(-ZMIN, logit((255 - zp - 0.5) s_out))]`), while ReLU, ReLU6, and linear convs
  emit `act 6` (**QSUM**). Within the format/executor, `act 3` accepts any 32-segment table (`silu_table.py` still
  generates exact tables for ReLU/identity via `act_table`). `--act lut` only changes SiLU convs to `act 5`.
- Conv weights blob: int8 `[ky][kx][oc][ic]`; depthwise (`groups == oc`, `ic == 1`) `[ky][kx][oc]`
  (the executor runs them as the NNA's depthwise mode, the CPU path per channel).
  Symmetric per-output-channel, w in [-127, 127].
- Requant, in the form the kernels consume (`tools/onna/nnacpu.c`): `B` int32[oc], `Fl` f32[oc],
  and for act 3 the raw `int16[64]` SiLU table (`nna_silu_load` order). S is the NNA's sum of
  `int8 w * uint8 code` over RAW codes (no zero point subtracted), so
  `B[c] = rint((bias[c] - zmin) / s_acc[c]) - zp_in * sum(w[c])`, `Fl[c] = s_acc[c] / dz`,
  `s_acc = s_in * s_w[c]`, and `dz = (zmax - zmin) / 32767` (`tools/onnx2ogx/silu_table.py`).
- **padval** is the input tensor's zero point (padding contributes real 0): 0 for the image stem,
  128 for every later activation.
- **No `rec` ids in the file.** nnaeng's weight cache is a static global keyed by `nna_node.rec`
  (`NNA_MAXREC`); the executor assigns rec ids at load time, unique across every model in the
  process (one process runs N models).

## Conventions
- Activations: uint8 codes with a **per-class zero point** (tensors in one scale class share scale
  and zp; quant.py fits zp to the observed range, 128 is just one option); image input: zp 0,
  scale 1/255 (the ONNX input is RGB in [0,1]). Conv padval = the input tensor's zp. Add:
  `B = T (zp_o - 128) + T/2 - 64 (wA zp_a + wB zp_b)`.
- Image pixel layout: HWC RGB, 3 bytes per pixel.

## Converter op coverage
`convert.py` refuses anything else before calibrating: exit status 1, `unsupported op <Op> (node '<name>')` for the first one in graph order that the
requested outputs need. Every row below is exercised by `tools/onnx2ogx/synth_test.py` (synthetic graphs, run by the `synth` stage of `gate.sh`) or by the yolov9-t / yoloxn / yoloxt models.

| ONNX op | Status |
|---|---|
| Conv, depthwise/grouped | yes (grouped densified, depthwise native; dilation and uneven padding refused) |
| Add, Concat (axis 1, <= 4), Slice (axis 1), MaxPool, AveragePool | yes (constraints in `convert.build`) |
| Upsample/Resize | nearest x2 only (also ConvTranspose 2x2/2 all-ones) |
| SiLU, ReLU | yes, fused into the producing Conv (SiLU: `act 3` 32-segment table; ReLU / linear: `act 6` QSUM) |
| ReLU6 | yes: `Clip(0, t)` right after a Conv, attributes (opset < 11) or constant inputs -> QSUM (`act 6`) with 256-byte post clamp table |
| Sigmoid | yes, fused after a Conv, not as a model output (32-segment fit over the domain where the output code is not saturated, within [-8, 8]) |
| BatchNorm | folded into the Conv that feeds it (its only consumer, bias-less Convs too); otherwise refused by name |
| Pad, Reshape, Transpose | **not yet** (need executor ops; refused by name). Pad before a Conv could fold into its padding |
| Gather, LSTM/GRU, attention, dynamic shapes, any other op | refused by name (out of scope) |
