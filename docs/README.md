# docs

Design and roadmap for Thingino on-camera AI detection.

- [training-guide.md](training-guide.md) — **start here to train**: which model for which chip (T31 / T41), which `--arch`, which command, what to do afterwards.
- [ai.md](ai.md) — architecture, the two hardware paths, the pipeline.
- [tasks.md](tasks.md) — phased task breakdown with gates (v3 first).
- [done.md](done.md) — tasks.md items that are implemented (and, where it applies, verified on a camera).
- [benchmark.md](benchmark.md) — how we benchmark against the Aqara G100.
- [jzdl-runtime.md](jzdl-runtime.md) — ojzdl, our own T31 JZDL runtime: bit-identical to libjzdl, MXU2 kernels, faster on the camera.
- [jzdl-format.md](jzdl-format.md) — JZDL v4/v5 binary format, layer types, arithmetic, and weight layouts.
- [nna-runtime.md](nna-runtime.md) — onna, our own open T41 NNA runtime: what venus does, layer by layer, with `0 B` `nmem`.
- [ogx.md](ogx.md) — OGX (Open General ONNX): ONNX models on the T41 NNA and the T31 MXU2 without the closed toolchain (format, `nn_*` API, package, measurements: `ogx-*.md`).
- [one-model-two-exports.md](one-model-two-exports.md) — shared training weights exported for both T31 (JZDL) and T41 (ONNX/NNA).
- [pretrained.md](pretrained.md) — open pretrained starting checkpoints and evaluations.
- [model-types.md](model-types.md) — supported architectures and graph layouts.
- [model-conf.md](model-conf.md) — model config / sidecar format.
- [distillation.md](distillation.md) — training the camera model from a bigger teacher (YOLOX-S/M/L, YOLOv9-S/M/C) or from its own float net; GPU guidance.
- [experiments/](experiments/README.md) — history, not reference: training rounds, run-by-run timing, kernel A/B tests, ideas that did not work.
- [aqara-g100-detections.md](aqara-g100-detections.md) — the G100 detection/event catalog (the commercial reference we borrow from).

Household/LAN operational detail (camera addresses, build host) is kept in private notes, not here.
