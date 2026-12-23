# onnx2ogx: ONNX -> OGX (Open General ONNX) converter, gate and evaluation tools

Converts a float ONNX model plus a calibration set to an `.ogx` blob that [`../ogx`](../ogx/README.md) runs on the T41 NNA, the T31 MXU2
and the host. Overview: [docs/ogx.md](../../docs/ogx.md); format: [ogx-format.md](../../docs/ogx-format.md); package: [ogx-package.md](../../docs/ogx-package.md); measurements: [ogx-results.md](../../docs/ogx-results.md).

| File | What |
|---|---|
| `convert.py` | ONNX -> `.ogx`: `convert.py model.onnx out.ogx --cal DIR --eval DIR [--strict] [--target default\|t31] [--abits N] [--scales FILE] [--until TENSOR]` |
| `quant.py`, `silu_table.py`, `ogx.py` | calibration and activation tables; blob writer/reader and the NumPy golden executor |
| `mkpackage.py` | `build` / `verify` a model package |
| `inventory.py` | op histogram, MACs and ops outside the supported set, for a model you have not converted yet |
| `rv_onnx.py`, `rv_test.py`, `decl_test.py` | RV net (graph + weights) -> float ONNX with RGB or YUV input and nearest x2 + blur; tests of that and of the anchor-free C decode (no model needed; `gate.sh synth`) |
| `gate.sh` | the regression gate, in named stages (`gate.sh list`): `quick` needs no models or datasets, `full` runs everything on the real models and image sets |
| `fetch_inputs.sh`, `requirements.txt` | downloads (sha256-checked) the models, the QEMU oracle source and the COCO image sets; pinned Python packages |
| `synth_test.py`, `dec_test.py`, `dec5_test.py`, `yolox_dec.py`, `ogx_cmp.py`, `silu_cmp.*`, `evalsim.py`, `fetch_eval.py` | what the gate imports or runs |
| `eval/` | labelled AP50 (`yolox_ap.py`, `yolox_eval.py`) and preprocessing sensitivity (`prep_cmp.py`) |

## Running the gate
```sh
pip install -r tools/onnx2ogx/requirements.txt                   # pinned versions; the determinism hashes depend on onnxruntime
tools/onnx2ogx/gate.sh quick                                     # minutes, no downloads: build, SiLU tables, op coverage on synthetic graphs, T31 conv algorithm
eval "$(tools/onnx2ogx/fetch_inputs.sh ~/ogx-inputs)"            # models, the QEMU oracle source and COCO sets; exports the variables gate.sh reads
tools/onnx2ogx/gate.sh full                                      # tens of minutes: everything, on the real models
tools/onnx2ogx/gate.sh list                                      # what each stage proves; run one with e.g. gate.sh yolov9-cuts api
```
It prints `GATE OK` and a per-stage summary. The stages run in separate processes, so one failing stage does not hide the others. Inputs are
environment variables (see the header of `gate.sh`): `YOLOV9`, `YOLOX` + `YOLOX_CONF`, `CAL`, `EVAL`, `QEMU_NNA_C`. The NNA oracle is built from
GPL-licensed QEMU source that is never committed (`fetch_inputs.sh` fetches only `hw/misc/ingenic-nna.c` at a pinned commit); without it the
oracle engine is skipped and the gate says so. CI (`.github/workflows/ogx.yml`) runs `quick` on every pull request that touches the OGX code and `full` nightly and on demand.
`--scales FILE` of `convert.py` is read if present (its key hashes the model, input size, calibration files, kmax and zp), else calibrated and written.
`--target t31` (or `--abits N`) selects 6-bit `[0, 63]` PTQ activations with per-channel L1 weight clipping (`floor(65535 / x_span)`; per kernel row for a dense 3x3) so `ogx -e mxu2` on T31 can use wrapping modular `int16` (`DADDS.h`) accumulation while keeping `-e cpu`, `-e mxu2-ref`, and `-e nna` bit-exact.

## Running on a camera
Build with `make -C tools/ogx ogx-nna.mips` (T41) or `ogx-t31.mips` (T31) and use `tools/ogx/ogxrun.sh` / `yoloxrun.sh`. Stop the camera's own NN user first
(two NNA users wedge the chip) and restore it afterwards; on the T31, `raptorctl rvd stop` alone is not enough, stop the whole service (`/etc/init.d/S31raptor stop`).

## Conventions
- Run `gate.sh quick` (and `full` when the converter or an engine changed) before every commit that touches the converter, the runtime or the engines.
- Calibration and evaluation sets must stay disjoint; choose hyperparameters on the first 400 evaluation images and report on the other 800.
- Scripted edits should assert that they matched exactly once.
- Never commit the oracle (`tools/onna/oracle/nnaoracle.*`), built binaries or model files.
