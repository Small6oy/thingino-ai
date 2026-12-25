# ogx: the OGX (Open General ONNX) runtime

Executes `.ogx` models ([format](../../docs/ogx-format.md)) and exposes the `nn_*` tensor API (`nn.h`, [reference](../../docs/ogx-nn-api.md)).
Engines: `cpu` (portable C), `oracle` (host model of the NNA, local builds only), `nna` (T41), `mxu2` / `mxu2-ref` (T31). All give identical bytes.
Overview: [docs/ogx.md](../../docs/ogx.md); measurements: [docs/ogx-results.md](../../docs/ogx-results.md); converter and gates: [../onnx2ogx](../onnx2ogx/README.md).

The NNA engine, the CPU requant kernels and the camera backends (`nnaeng`, `nnacpu`, `be_*`) are shared with onnaq and live in `../onna`;
on the T31, OGX's `conv_mxu2.c` shares the MXU2 instruction encodings (`../ojzdl/mxu2.h`) and core T31 MXU2 primitives (`../ojzdl/ojzdl_mxu2.c`, including `ojzdl_pw_dadds_qs_mxu2`, `ojzdl_k3_dadds_qs_mxu2`, `ojzdl_dw_row_dadds_qs_mxu2`, `ojzdl_head4x4_mxu2`, `ojzdl_head_scale_mxu2`, `ojzdl_copy_rows_mxu2`, `ojzdl_input_mxu2`, and `ojzdl_vresize_mxu2` for `pipeline-t31.mips`), while keeping OGX-specific 3x3/depthwise/small-ic kernels, SiLU/QSUM requant, Add, and AvgPool in `conv_mxu2.c`.

| File | What |
|---|---|
| `ogx.c/h`, `ogxmain.c` | executor and its command line: `ogx [-e engine] [-c] [-T\|-TT] [-n N] model.ogx input.raw out` (`-c` checks every fused requant against the CPU one, `-T`/`-TT` time per kind / per op) |
| `nn.c/h`, `nntest.c` | tensor API and its conformance test (threads, reloads, `-F` corrupted-blob fuzz, `-G` package golden) |
| `conv_mxu2.c/h`, `mx2test.c` | dense convs as exact int32 sums (SIMD kernel on the T31, portable elsewhere) and the test that compares them with a naive conv |
| `ogxdec*.c`, `pipeline.c`, `ogxmulti.c` | YOLOv9 DFL / YOLOX anchor / anchor-free (RV) decoders; one-process timing of resize + `nn_run` + decode; multi-model interleave test |
| `ogxrun.sh`, `yoloxrun.sh` | run on the camera itself from `/mnt/mmcblk0p1` (stop the camera's NN user first; they restore it after) |

```sh
make ogx nntest ogxdec mx2test                      # host (ORACLE=1 adds -e oracle; it needs the QEMU source, see ../onnx2ogx/README.md)
make MIPSCC=mipsel-linux-gnu-gcc ogx-t31.mips       # T31; also nntest-t31.mips, mx2test-t31.mips, pipeline-t31.mips
make ogx-nna.mips                                   # T41 (MIPSCC = the Thingino toolchain's mipsel gcc)
```
