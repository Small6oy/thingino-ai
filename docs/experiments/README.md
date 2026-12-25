# experiments

History, not reference. The reference docs (`ogx-results.md`, `pretrained.md`, `models/catalog.json`) hold the **current** numbers
for each model and chip; this folder holds how we got them: training rounds, run-by-run timing, kernel A/B tests and ideas that
did not work. Put a new dated narrative here and leave a one-line summary and link in the reference doc.

- [yolov9n.md](yolov9n.md) - yolov9n training rounds r1 / r2 and their timing.
- [rv.md](rv.md) - rv_e90, a dense 3x3 net trained outside this repository: how it was converted, scored and timed.
- [ogx-kernels.md](ogx-kernels.md) - OGX T31 / T41 kernel work, the T31N board, tried and dropped.
- [ogx-timing-runs.md](ogx-timing-runs.md) - conditions and notes behind the OGX timing tables.
