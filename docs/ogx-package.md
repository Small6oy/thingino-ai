# OGX model package (the layout of thingino-firmware#2367, a proposal; nothing here is decided upstream)

`tools/onnx2nna/mkpackage.py build|verify`. Reference package: **yoloxn-v1** (the open 4-class detector), built from the release's float ONNX; output under
`~/ogxwork/pkg/yoloxn-v1/` (not committed: weights are a release artefact, the recipe is what is versioned).

```
yoloxn-v1/
  manifest.json            format 1: input (416x320 RGB, stretch, x/255), outputs (h8/h16/h32 f32), anchor decode, thresholds, quant, targets, golden
  LICENSE                  Apache-2.0 text; the statement itself is the release notes of model-yoloxn-v1 (Megvii YOLOX-Nano, fine-tuned on COCO / Open Images / open Roboflow sets)
  SHA256SUMS               every other file
  source/model.onnx        the float ONNX the converter started from
  source/convert.json      tool commit (+dirty flag), onnx/onnxruntime/numpy/pillow/python versions, parameters, sha256 of every calibration file, sha256 of scales and blob
  targets/ogx/model.ogx    ONE blob for T31 and T41 (backends differ underneath; no t31/ t41/ copies, no venus or jzdl .bin: those come from closed or legacy tools)
  golden/in<i>.rgb, out<i>.<k>   two synthetic inputs and the NumPy golden's outputs (raw bytes, k = output order)
```

`verify` = (1) `sha256sum -c`; (2) the calibration directory you pass must match `convert.json` by name and sha256 (recipe: `fetch_eval.py` -> `cal100`, whose file
list was checked to reproduce); (3) re-convert `source/model.onnx` with the recorded parameters and a fresh calibration (another hash seed) and require a **byte-identical
blob** and scales (#2367 P5: "nnc reproduces the target blob byte-for-byte"); (4) load the package through `nn_load` and require every golden output to match (`nntest -G`).
On hardware (2026-12-05): the golden outputs of both inputs match through `nn_load` on the T110 NNA (`nntest -e nna -G`, plus the CPU1 pin test), and input 0 on the Wyze v3 T31 (cpu-only build). `yolox_gate.sh` runs build + verify and a tampered-blob negative test (a changed blob with regenerated SHA256SUMS is caught by the rebuild).

Limits to state when this is shown to others:
- The one blob is for both chips, but the T31 has only the scalar reference backend today (yolov9-t: 11.9 s/frame; yoloxn there is unmeasured; `nntest` of the package's golden took 2 min 33 s for 27 scalar runs on the Wyze v3 with rvd running at nice 19, roughly 5 to 6 s per frame, not a benchmark) and no MXU2 backend yet: "runs" means conformance, not speed (docs/ogx-t31.md).
- Determinism is **same host, run to run**; across machines it is unchecked (calibration runs float onnxruntime). `convert.json` records the versions so a mismatch is visible.
- `thresholds.class_thresholds_percent` (40,30,30,40) are the legacy `.bin` values; OGX scores run about 0.06 higher, so they are flagged unverified in the manifest.
- Preprocess is `stretch` (the squash resize), not the letterbox of #2367's example; the manifest says so.
- The package is untested for the `package` class (COCO has none) and has no in-domain AP50 for OGX (docs/ogx-t31.md).
- Golden inputs are synthetic, so the package carries no third-party image; the decode is covered separately (`dec5_test.py`).
