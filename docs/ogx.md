# OGX: ONNX models on Ingenic cameras without the closed toolchain

OGX (**Open General ONNX**) is an open model format plus a converter and a runtime. A float ONNX model and a calibration set go in; one `.ogx` blob
comes out, and the same blob runs with byte-identical results on the **T41 NNA**, on the **T31's MXU2 SIMD unit** and in
**portable C**. It needs neither Ingenic's closed `magik-transform-tools` nor the venus / jzdl `.bin` of the older
runtimes. The name follows the `o...` convention of the other open runtimes in this tree (`onna`, `onnaq`, `ojzdl`).

```
float ONNX + calibration images --tools/onnx2ogx/convert.py--> model.ogx --tools/ogx (nn_* API)--> tensors
                                         |                                  engines: cpu | nna (T41) | mxu2 (T31) | oracle (host NNA model)
                                         +--> mkpackage.py: manifest, licence, SHA256SUMS, golden vectors
```

| Piece | Where | Document |
|---|---|---|
| Model format | `tools/onnx2ogx/ogx.py`, `tools/ogx/ogx.c` | [ogx-format.md](ogx-format.md) |
| Converter, gates, evaluation tools | `tools/onnx2ogx/` | [tools/onnx2ogx/README.md](../tools/onnx2ogx/README.md) |
| Runtime and `nn_*` tensor API | `tools/ogx/` (`nn.h`) | [ogx-nn-api.md](ogx-nn-api.md), [tools/ogx/README.md](../tools/ogx/README.md) |
| Model package (manifest, licence, golden vectors) | `tools/onnx2ogx/mkpackage.py` | [ogx-package.md](ogx-package.md) |
| Measurements and limits | | [ogx-results.md](ogx-results.md) |

Training an OGX model (which `--arch` for which chip, which command): [training-guide.md](training-guide.md).

## What it supports
Conv (1x1, 3x3, strided, depthwise, grouped, asymmetric pad) fused with SiLU, ReLU, ReLU6 / clamp chains, Sigmoid or no activation;
BatchNorm folded into its Conv; Add, Concat, Slice, MaxPool, AveragePool, nearest x2 Resize (and the all-ones ConvTranspose that means the same);
float head convs. The converter refuses any other op **by name** before calibrating (exit status 1). The full matrix is at the end of [ogx-format.md](ogx-format.md).

## How it relates to the other runtimes
`onnaq` (T41, venus `.bin`) and `ojzdl` (T31, jzdl `.bin`) are bit-exact open replacements of Ingenic's runtimes and keep shipping: `ojzdl`
is still the faster default T31 path vs 8-bit `OGX -e mxu2` (~1.42x on yoloxn), while `--target t31` (6-bit PTQ + modular `int16` `DADDS.h`) brings `OGX -e mxu2` to near-parity (~95.7–96.9 ms vs ~93.7–94.7 ms, ~1.01–1.02x, see [ogx-results.md](ogx-results.md)). OGX is the path for models
those toolchains cannot carry (YOLOv9 with Resize / Slice), for ONNX models in general, and for one format across both chips. On the T41 it beats
onnaq on the average time of the same network. OGX reuses onnaq's NNA/CPU requant code (`tools/onna/nnaeng.c`, `nnacpu.c`) on T41/CPU and shares the T31 MXU2 instruction encodings (`tools/ojzdl/mxu2.h`) and core MXU2 primitives (`tools/ojzdl/ojzdl_mxu2.c`: `ojzdl_pw_dadds_qs_mxu2`, `ojzdl_k3_dadds_qs_mxu2`, `ojzdl_dw_row_dadds_qs_mxu2`, `ojzdl_head4x4_mxu2`, `ojzdl_head_scale_mxu2`, `ojzdl_copy_rows_mxu2`, `ojzdl_input_mxu2`, and `ojzdl_vresize_mxu2`) with `ojzdl`, keeping OGX-specific 3x3/depthwise/small-ic kernels, SiLU/QSUM requant, Add, and AvgPool in `tools/ogx/conv_mxu2.c`.

For the camera software, `tools/ogx/nn.h` is the backend contract: its shape is that of `libraptor_hal_nn` (gtxaspec/raptor-hal#30), and
[ogx-nn-api.md](ogx-nn-api.md) maps one onto the other. The converter and the package format live here.

## Quick start
```sh
export PYTHONPATH=dir-with-onnx-onnxruntime-pillow-numpy
python3 tools/onnx2ogx/inventory.py model.onnx                       # which ops, how many MACs, anything outside the supported set
python3 tools/onnx2ogx/convert.py model.onnx model.ogx --cal cal_dir --eval eval_dir --strict   # add --target t31 for 6-bit PTQ / T31 DADDS.h
make -C tools/ogx ogx && tools/ogx/ogx -e cpu model.ogx input.raw out     # writes out.<tensor> for every output
```
Cameras: `make -C tools/ogx ogx-nna.mips` (T41) or `ogx-t31.mips MIPSCC=mipsel-linux-gnu-gcc` (T31); run scripts in `tools/ogx`.
Gates, the evaluation sets and how to repeat the measurements are in [tools/onnx2ogx/README.md](../tools/onnx2ogx/README.md).

## Design notes (what shaped the converter)
- The NNA's built-in SiLU table interpolates at segment edges and loses about 16 points of detection recall on yolov9-t; each segment is fitted by least squares instead.
- Clipping activation scales at the 99.9th percentile destroys the strongest detections; the converter uses the k-th largest per-image maximum (k = 5).
- Fitting each tensor class's zero point to the observed range is worth about 5 points of recall.
- The DFL decode conv must stay float.
- Slice, Concat, pools and Resize are byte or integer ops, so their input and output share one scale and zero point (a union-find over tensors); there is no rescale op.
- ReLU, ReLU6, and linear convs emit **QSUM** (`act 6`), running inside the T41 NNA engine and via a monotonicity-verified exact vector reciprocal path on the T31 MXU2 (`conv_mxu2.c`).
- Every engine must give the same bytes: the NumPy golden, the C `cpu` path, the NNA oracle and the camera engines are compared in the gates, so a speed change never needs an accuracy re-measurement.
