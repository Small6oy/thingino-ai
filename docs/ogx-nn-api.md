# The `nn_*` tensor API (`tools/ogx/nn.h`)

A small C API over the OGX executor: load a model, describe its tensors, run it on input bytes, read output bytes. It
knows nothing about cameras, frames or streamers, and post-processing (the YOLO decoders `ogxdec` / `ogxdec5`) sits on
top of the output tensors. `nntest` (run by the `api` stage of `tools/onnx2ogx/gate.sh`) is its conformance test. It is the reference an OGX backend
for `libraptor_hal_nn` (gtxaspec/raptor-hal#30) should wrap; see "Mapping" below.

```c
nn_engine_open("cpu" | "oracle" | "nna" | "mxu2" | "mxu2-ref");  // once per process, before the first load
struct nn *h = nn_load(path);                                     // or nn_load_mem(blob, size); NULL + message on stderr on error
struct nn_tensor in, out[8];  int n = nn_outputs(h, out, 8);  nn_inputs(h, &in, 1);
nn_run(h, (const void *[]){ rgb_hwc }, outputs);                  // one caller buffer per output (nn_tensor.bytes)
nn_free(h);
```

`nn_tensor` is name, rank (3 or 4), dims (NHWC, or HWC for rank 3), dtype (`NN_U8` codes with `real = scale * (code - zp)`,
or `NN_F32`), scale, zero point and size in bytes. Input is HWC RGB, 3 bytes per pixel; the caller does NV12 -> RGB and the resize.

## Contract
- **Engines.** `cpu` is the portable C reference; `nna` the T41 NNA (MXU3 build); `mxu2` the T31 SIMD unit (T31 build);
  `mxu2-ref` the same algorithm in portable C (host tests); `oracle` a host model of the NNA (local builds only, it needs
  GPL-licensed QEMU source that is never committed). All of them return identical bytes for the same blob.
- **One engine per process.** `nn_engine_open` picks it once; repeating the same name is fine, changing it or opening
  after a model is loaded fails. The NNA is one device with one register state, so this is not per model.
- **Several models** may be loaded at once (`nntest` interleaves two and reloads twelve times).
- **Threads.** `nn_load`, `nn_run` and `nn_free` are serialized by an internal mutex, so any thread may call them, but
  inferences never overlap. Scheduling, rates and fairness are the caller's. With the `nna` engine `nn_run` pins the calling
  thread to CPU0 for the call (NN instructions fault elsewhere) and restores its affinity afterwards.
- **Untrusted files.** `ogx_load` bounds-checks tables, tensor dimensions and conv blob sizes; `nntest -F` feeds truncated,
  bad-magic and bit-flipped blobs under ASan and UBSan.
- **Limits.** One input tensor per model (others are refused at load); no state tensors; the model must fit the memory of the
  process (the tensor arena is planned from tensor lifetimes at load).

## Mapping to `libraptor_hal_nn`
`libraptor_hal_nn` (gtxaspec/raptor-hal#31, `include/raptor_hal_nn.h`) is the same shape. What an OGX backend wrapper has to bridge:

| `hal_nn_*` (raptor-hal) | `nn_*` (here) |
|---|---|
| `hal_nn_load(path)`, backend chosen by the file | `nn_load(path)`; the engine is chosen once per process by `nn_engine_open` (`nna` on T41, `mxu2` on T31) before the first load |
| `hal_nn_inputs` / `hal_nn_outputs`, `RSS_NN_U8` / `RSS_NN_F32` (value 1), HWC dims | `nn_inputs` / `nn_outputs`, `NN_U8` / `NN_F32` (value 3), NHWC with N = 1: drop the leading 1 |
| `hal_nn_run(nn, in, out)`: `out[i]` is a view owned by the model until the next run | `nn_run(h, in, out)`: the caller supplies one buffer per output, so the wrapper keeps per-model output buffers and hands out those |
| one run at a time per model, the caller serializes | satisfied; the internal mutex additionally serializes across models |
| `hal_nn_free` | `nn_free` |
| `hal_nn_backend()` name | `"ogx"` plus the engine name |

Errors: `nn_load` returns NULL with a message on stderr, `nn_run` returns -1; the wrapper maps both to its error codes and its log hook.

## Not in this version
More than one input tensor, audio front-ends and state tensors. Package layout and the converter are in [ogx-package.md](ogx-package.md) and [ogx.md](ogx.md).
