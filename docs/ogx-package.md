# OGX model package

A package is the unit a runtime loads and a reviewer can check: one OGX blob for both chips plus everything needed to
rebuild and verify it. The layout follows the model-package proposal in themactep/thingino-firmware#2367. It is built and verified by
`tools/onnx2ogx/mkpackage.py build|verify`; the reference package is **yoloxn-v1** (the open 4-class detector), built from the
release's float ONNX. Packages are not committed (the weights are a release artefact); the recipe is what is versioned.

```
yoloxn-v1/
  manifest.json            format 1: input (416x320 RGB, stretch, x/255), outputs (h8/h16/h32 f32), anchor decode, thresholds, quant, targets, golden
  LICENSE                  Apache-2.0 text; the statement itself is the release notes of model-yoloxn-v1 (Megvii YOLOX-Nano, fine-tuned on COCO / Open Images / open Roboflow sets)
  SHA256SUMS               every other file
  source/model.onnx        the float ONNX the converter started from
  source/convert.json      converter commit (+ dirty flag), onnx / onnxruntime / numpy / pillow / python versions, parameters, sha256 of every calibration file, sha256 of scales and blob
  targets/ogx/model.ogx    one blob for T31 and T41 (the engines differ underneath; no venus or jzdl .bin, which come from closed or legacy tools)
  golden/in<i>.rgb, out<i>.<k>   two synthetic inputs and the NumPy golden's outputs (raw bytes, k = output order)
```

## `verify`
1. `sha256sum -c SHA256SUMS`.
2. The calibration directory you pass must match `convert.json` by file name and sha256 (`fetch_eval.py` rebuilds `cal100`).
3. Re-convert `source/model.onnx` with the recorded parameters and a fresh calibration (another hash seed) and require a
   **byte-identical blob** and scale table.
4. Load the package through `nn_load` and require every golden output to match (`nntest -G`).

The `package` stage of `gate.sh` runs build and verify, plus a negative test: a changed blob with regenerated `SHA256SUMS` is caught by the rebuild.
The golden outputs of both inputs match through `nn_load` on a T41 NNA (`nntest -e nna -G`) and on a T31 (`nntest -e mxu2 -G`).

## Limits
- Determinism is **same host, run to run**. Across machines it is unchecked (calibration runs float onnxruntime);
  `convert.json` records the versions so a mismatch is visible.
- `thresholds.class_thresholds_percent` (40, 30, 30, 40) are the legacy `.bin` values. OGX scores run about 0.06 higher,
  so the manifest flags them unverified; retune them when switching runtimes.
- Preprocess is `stretch` (a plain resize), not the letterbox of the proposal's example; the manifest says so.
- The `package` class is untested (COCO has none) and there is no in-domain AP50 for the OGX build yet ([ogx-results.md](ogx-results.md)).
- Golden inputs are synthetic, so the package carries no third-party image; the decoder is covered separately (`dec5_test.py`).
