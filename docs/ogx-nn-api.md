# The nn_* tensor API over OGX (`tools/onna/nn.h`)

A reference for step 1 of gtxaspec/raptor-hal#30 and for `libnn` in themactep/thingino-firmware#2367 (both proposals, nothing decided).
It is a thin layer over `ogx.h`; `nntest` (in `gate.sh`) is its conformance test.

```c
nn_engine_open("cpu" | "oracle" | "nna", &be);    // once per process
struct nn *h = nn_load(path);                     // or nn_load_mem(blob, size); NULL + message on error
struct nn_tensor in, out[8];  int n = nn_outputs(h, out, 8);   nn_inputs(h, &in, 1);
nn_run(h, (const void *[]){ rgb_hwc }, outputs);  // one caller buffer per output (nn_tensor.bytes)
nn_free(h);
```

| Proposal asks | Here |
|---|---|
| `nn_load / nn_inputs / nn_outputs / nn_run / nn_free` with shape, type, quant scale | the same names; `nn_tensor` = name, rank, dims (NHWC), dtype (u8 codes or f32), scale, zero point, bytes |
| several models at once | any number of `struct nn` alive; `nntest` interleaves two and reloads 12 times |
| no streamer, camera or IMP knowledge | none; frames in, tensors out (the caller does NV12 -> RGB and the stretch) |
| post-processing is separate | `ogxdec` (YOLOv9 DFL) and `ogxdec5` (anchor heads) stay outside, on the output tensors |
| the daemon owns the NNA | calls are serialized by one internal lock (one NNA, one register state, one CPU0 pin); scheduling, rates and fairness are the caller's (`nnvd`) |
| backends behind a vtable | `nna_be` (`nnaeng.h`): CPU reference, MXU3 (T41), NNA oracle (host); a T31 MXU2 backend returns the same exact int32 sums (docs/ogx-t31.md) |

Not in this version: more than one input tensor (refused at load), audio-specific front-ends, state tensors (M2, paused), an `nn_describe()` for conformance
across backends (the golden vectors and `ogx_cmp.py` do that today). The ONNX -> package side is `tools/onnx2nna/convert.py` (determinism and named op
refusal are in `gate.sh`); the package layout is item 4.
