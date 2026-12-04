# OGX and audio models: scoping (M2), from the real ONNX files

Measured with `tools/onnx2nna/inventory.py` on GTCRN (`Xiaobin-Rong/gtcrn`, `stream/onnx_models/gtcrn_simple.onnx`
and `gtcrn.onnx`) and Silero VAD 16 kHz (`snakers4/silero-vad`, `silero_vad_16k_op15.onnx`). Nothing here is
implemented; this fixes what the format and executor must carry so the audio models are not precluded.

## What the models are

| | GTCRN streaming (`gtcrn_simple`) | Silero VAD 16k op15 |
|---|---|---|
| one call | 1 STFT frame: `mix [1,257,1,2]` (freq, time 1, re/im), 16 ms hop | 512 new samples + context, raw audio `input [batch, seq]` |
| state in/out | `conv_cache [2,1,16,16,33]`, `tra_cache [2,3,1,1,16]`, `inter_cache [2,1,33,16]` -> `*_out` of the same shapes | `state [2,batch,128]` -> `stateN` (h and c of an unrolled LSTM cell) |
| ops | Transpose 61, Slice 40, Reshape 37, Gather 32, Add 30, Unsqueeze 23, Concat 22, ScatterND 18, PRelu 15, ReduceMean 14, GRU 14, Mul 14, Pow 12, MatMul 12, Conv 11, ConvTranspose 11, BatchNorm 11, Squeeze 10, Pad 7, Sigmoid 6, Sqrt 5, Sub 5, Div 4, Tanh 1 | Conv 6, Relu 5, Cast 5, Unsqueeze 5, Add 4, Sigmoid 4, Mul 4, Slice 3, Gather 3, Concat 2, Reshape 2, Pow 2, Gemm 2, Tanh 2, Pad, Sqrt, Split, Squeeze, ReduceMean, Transpose, ConstantOfShape (+28 Constant) |
| size | 352 KB, ~33 MMAC per second of audio (~0.5 MMAC per frame) | 1.2 MB |
| other input | none; STFT/ISTFT stay outside the graph (caller) | scalar `sr` (int64): constant-fold it away; the STFT is inside the graph as Pad + Conv with a fixed basis |

`gtcrn.onnx` (the non-simplified export) is 538 Constant, 169 Shape, 42 Expand, 26 Range, Where, Equal...: shape
arithmetic that onnx-simplifier folds away (that is what `gtcrn_simple` is). The converter should constant-fold
shape ops itself (a Shape/Gather/Range/Cast/Equal/Where/Expand/ConstantOfShape chain over static shapes) and refuse
at export time anything that stays dynamic, instead of growing the executor.

## Consequences for the format

1. **State tensors.** Pairs (`conv_cache` in, `conv_cache_out` out) are model I/O. Flag bit2 (persistent state) is
   reserved; add the pairing rather than two flags: an op-level or header-level list `(in_tensor, out_tensor)`;
   after each `ogx_run` the executor copies out -> in (or, better, assigns both the same arena slot when the
   liveness allows it, so there is no copy). The state in tensors are excluded from the arena's reuse and zeroed at
   load / `ogx_reset(m)` (a new audio stream). Rank 5 (`[2,1,16,16,33]`) needs the loader's rank limit lifted from
   3/4 to 6 for the f32 ops; dims[6] already allows it. The model I/O seen by the caller is the non-state I/O only.
2. **Cache updates are slice writes.** All 18 ScatterND have **constant** indices that enumerate a contiguous
   sub-block (index tensors like `(1,16,2,33,4)`), i.e. "write `updates` into a fixed region of `data`", which is
   what a streaming cache shift is (`cache = cat(cache[1:], new)`). The converter pattern-matches that to a
   Slice/Concat pair (ops that exist) or a new `SliceWrite` op (dst region from attr); a generic ScatterND with
   dynamic indices is refused. The 32 Gather also have constant indices (axes 0..4): a fixed channel/row selection,
   lowered to a copy with an index table (blob) or folded into neighbouring Slices.
3. **Dtype.** Whole-graph float32 with u8 only where an NNA conv is eligible. Today dtype is u8 or f32 per tensor and
   a Conv is always u8 -> u8/f32 with scale/zp. Audio needs a **float Conv** (f32 in, f32 out, f32 weights) on the CPU.
   GTCRN's convs are tiny and the frame has time extent 1 (kernels 1x5, 1x1, 3x3 depthwise with dilations (1,2,5)):
   the NNA tiling gains nothing and quantization noise on speech is a real risk, so the first audio target is
   **all-float CPU**, and int8-on-NNA is an optimization to look at only if the CPU time does not fit.
4. **New float ops** (all CPU, portable C, no NNA): float Conv (groups, dilation, stride, 1xK and KxK, 'pads'),
   ConvTranspose (11 in GTCRN, the decoder), GRU (hidden 4/8/16, `linear_before_reset=1`, input 8; 14 of them),
   MatMul/Gemm (constant weight), PReLU, Sigmoid, Tanh, Sqrt, Pow (x^2), Div, Sub, Mul, Add (broadcast), ReduceMean
   (the LayerNorm in the DPGRNN is ReduceMean/Sub/Pow/Sqrt/Div: fuse it to one `LayerNorm` op), BatchNorm (fold into
   the preceding Conv; 11), Pad, Transpose, Reshape/Squeeze/Unsqueeze (a Reshape is a metadata change: zero-copy
   alias of the same bytes; Transpose is a copy), Slice, Concat. Silero adds: unrolled LSTM cell (Split + Sigmoid/
   Tanh/Mul/Add over Gemm outputs, state [2,B,128]), Relu, Conv1D as Conv2D with H = 1 (the plan's lowering), and the
   in-graph STFT (a fixed-basis Conv, so nothing special).
5. **Op set the executor must grow**, in the order the models need them: layout (Reshape alias, Transpose, Squeeze/
   Unsqueeze), elementwise f32 (Add/Sub/Mul/Div/Pow/Sqrt/PRelu/Sigmoid/Tanh with broadcast), float Conv + ConvTranspose,
   GRU, MatMul/Gemm, LayerNorm (fused), SliceWrite. Everything is verifiable against onnxruntime directly (f32
   tolerance, not bitwise).
6. **Call pattern.** Tiny tensors every 10 to 16 ms: no per-call malloc (the arena already guarantees it), no file I/O,
   no NNA. One model (audio) runs on the CPU while another (YOLO) uses the NNA; the concurrency rule in `ogx.h` (one
   `ogx_run` at a time) serializes them, and a 0.5 MMAC frame is far below a YOLO frame, so the audio call can be
   squeezed between YOLO runs. If that gets too coarse (the YOLO run is ~57 ms), an op-boundary yield point is the
   next step; the rule does not rule it out. The caller owns STFT/ISTFT, windowing and hop-vs-frame re-blocking.
7. **Verification plan.** NumPy golden for each new f32 op against onnxruntime on the real ONNX (max abs error),
   then `ogx -e cpu` against onnxruntime for a few seconds of speech with the state carried across 100+ frames
   (state handling is the failure mode a single-frame test cannot see).

## Not decided here
- GTCRN quality at fp32 vs the existing DSP in `libaudioProcess-neo`; EchoFree has no public weights yet.
- Whether Silero's `sequence` dimension is fixed to 512 + 64 context at export (it is dynamic in the op15 file).
