# Hand-off: a general ONNX path for the T41 (onnx2nna / OGX)

State: branch `onnx2nna-m0`, everything committed (see `git log`), nothing pushed by this session, no PR, `main` untouched. §0 is current (2026-12-04, end of the five-item session); §1-§8 are older and partly historical.

## NEXT SESSION (written 2026-12-04, end of the five-item session): pick ONE workstream
State: branch `onnx2nna-m0` pushed (PR Small6oy/thingino-ai#105, draft, body current); `gate.sh` (FULL=1 + YOLOX) passes. Work locally; do not post comments upstream (user decision). Camera login: ask the user, never commit it. rvd may be stopped/started on both cameras; write only under `/mnt/mmcblk0p1/`.
- **A. T41 conv speed** (T110, 192.168.0.161): OGX conv ~50 ms vs onnaq 27 on yoloxn (network 52.4 ms; one-process frame 59.2 ms via `tools/onna/pipeline.c`). Start from `ogx.c` `run_conv` + `nnaeng.c` (depthwise/tiling untuned, per-op `-TT`), compare with onnaq's conv path. Bar: bit-exact heads (`ogxrun.sh`, `yoloxrun.sh`, gate) and faster `pipeline.mips -e nna`.
- **B. T31 MXU2 conv backend: DONE 2026-12-04** (`conv_mxu2.c`, `-e mxu2`; yoloxn 6.35 s -> 0.8 s, yolov9-t 11.9 s -> 0.78 s, bit-exact vs `-e cpu`, package golden passes on the v3; details and next levers in `docs/ogx-t31.md`). Left: QAT scales, exact integer requant, MXU2 depthwise. Original text:  (Wyze v3, 192.168.0.39): a backend returning the same exact int32 sums as `conv_cpu` (recipe and risks in `docs/ogx-t31.md`; `ojzdl_head4x4_mxu2` is the kernel idea, ~3.5 GMAC/s best case), then QAT scales. Today: scalar 6.35 s/frame for yoloxn. Bar: bit-exact vs `-e cpu`, `nntest`/package golden pass on the board.
- Smaller leftovers: Pad/Reshape/Transpose (Pad can fold into a Conv), >1 input tensor, in-domain AP50 set, retune `class_thresholds`, cross-host determinism check.
- Open user decisions: parity by measurement vs bit-exactness, accuracy tolerance, soak length, one backend per process vs per model.
- Traps: `python3 -I` ignores PYTHONPATH (`export PYTHONPATH=$HOME/ogxwork/pylib`); GPL oracle source never into the repo; run the gate before every commit; two NNA users wedge the chip (stop rvd first, restore with `/etc/init.d/S31raptor restart`); `~/jzdl-qemu` is gone so `tools/ojzdl/gate.sh` cannot run.

## 0. Start here (state at 2026-12-04 ~22:00; read this, then §1, §4 and §6)
- Branch `onnx2nna-m0`, all committed. `origin/onnx2nna-m0` exists and is at `44ce900` (pushed by something other than this session); everything after `1196e54` (11+ local commits from this session, plus the earlier ones past `44ce900`) is NOT pushed: pushing is the user's call. `gate.sh` (FULL=1, plus `YOLOX="model.onnx model.conf"` for the yoloxn path = `yolox_gate.sh`) passes. yolov9-t on the T110 (re-run after the im2col stem change, old densified `full.ogx`): bit-exact, all 139 fused convs 0 differ, **54.0 ms/frame** (was 57), device decode identical, `ogxmulti` 0 differ.
- **Done today: yoloxn v1 through OGX** (details and numbers in `docs/ogx-t31.md`, "yoloxn v1 through OGX"): clamp-chain fusion (`quant.fusions`), ReLU/identity table activations (`silu_table.act_table`), depthwise convs (groups == oc), asymmetric pad (conv attr[0]), ConvTranspose = nearest x2, `ogxdec5` anchor decode, `yolox_eval.py` (agreement with float; `--onnaq` scores the venus .bin), `tools/onna/yoloxrun.sh` (device). T110: bit-exact vs host CPU, **52.4 ms/frame vs onnaq 55.7** (after the im2col stem path; was 59), device detections identical to the host's. Files: `~/ogxwork/yoloxn/` (`yoloxn.ogx`, `scales_k5.json`), release `model-yoloxn-v1` of Small6oy/thingino-ai.
- **Caveat on the accuracy comparison:** onnaq's scores run ~0.06 below float (objectness logits -0.3), so at fixed thresholds it "loses" detections (72% vs OGX 95% at t=0.4); at t-0.06 it recovers to ~88%, and threshold-free AP vs float is .955/.895 (onnaq) vs .988/.982 (OGX). **Labelled AP50 on COCO val2017 GT (ev1200, `yolox_ap.py`, annotations in `~/ogxwork/coco_ann/x/`): float 22.5, OGX 23.0, onnaq 23.1 mean over person/pet/vehicle, i.e. no measurable difference on person/pet/vehicle (package is untested: COCO has no such class); the recall gap was calibration.** The release's own data-v2 / 6,223-image sets are still not on this host (that would be the in-domain check). Retuning `class_thresholds` is needed when swapping runtimes.
- **PLAN CHANGE (2026-12-05, discussion in themactep/thingino-firmware#2367 and gtxaspec/raptor-hal#30; both fresh, nothing decided).** They propose one generic nn API (`nn_load/nn_inputs/nn_outputs/nn_run/nn_free`), ONNX compiled offline into a documented package, backends behind a vtable, an optional `nnvd` daemon that owns the NNA (or an in-process build), audio through the same API. Most of that already exists here: `.ogx` = the package/blob format, `convert.py` = `nnc`, `ogx.c` + nnaeng = libnn + backends, `ogxdec`/`ogxdec5` = post-processing, `ogx.py` + gates = golden/conformance, yoloxn v1 = the open default detector. Decisions made with the user: **do this locally first in our branch and PR; nothing is pushed or posted without the user's go.**
  - **Stopped:** M3 as a raptor-hal OGX backend (both proposals keep `hal_jzdl_*` only as a shim; the churn-free path is rvd -> shim -> nn API -> OGX in-process, later the same call inside `nnvd`). **Paused:** M2 GRU/state tensors/GTCRN (LSTM/GRU is a v1 non-goal in #2367). **Dropped:** the NNA-sharing decision (the daemon/owner holds the NNA).
  - **Argument to bring (user's call whether to post):** #2367 says the default path must not need a proprietary `.bin` from a closed tool; onnaq runs venus `.bin` from magik, so it is an optional backend; OGX is the only T41 path ONNX -> open blob. #30's "What exists today" row wrongly lists onnaq as the ONNX path. Always state board+model with numbers (#30's "416 detector 23.1 ms" is not our 52.4 ms yoloxn / 54.0 ms yolov9 on the T110).
  - **Next work, in order:** (1) DONE: `gate.sh` / `yolox_gate.sh` convert twice (fresh calibration, different `PYTHONHASHSEED`) and `cmp` blob and scales; FULL=1 also the whole yolov9 network. Finding: the blob was always stable, the scales JSON was not (dict order); now `sort_keys`. Scope: same host, run to run; **cross-host not checked** (calibration runs float ORT; a different MLAS path could move a max by an LSB), so do not claim more to #2367. (2) DONE except Pad/Reshape/Transpose: `convert.check_ops` refuses by name (exit 1) before calibration; ReLU6 (Clip), Sigmoid, BatchNorm folding added; `synth_test.py` (in `gate.sh`) tests each on synthetic graphs vs golden/C cpu/oracle plus 7 refusals; matrix in `docs/ogx-format.md`; yolov9/yoloxn blobs unchanged. (3) DONE on the host: `tools/onna/nn.h/nn.c` (`nn_engine_open/nn_load/nn_inputs/nn_outputs/nn_run/nn_free`, internal lock), engine selection moved from `ogxmain.c` into `nn.c`, `nntest` (cpu + oracle in `gate.sh`, yoloxn in `yolox_gate.sh`), `docs/ogx-nn-api.md`; MIPS builds compile; device (T110, 2026-12-04, rvd stopped and restored): `ogxrun.sh` (139 fused requants 0 differ on 3 frames, heads md5-equal, 53.1 ms/frame steady, device decode identical, `ogxmulti` 0 differ) and `nntest.mips -e nna` pass. Advisor follow-up (same day): pthread mutex, per-thread CPU0 pin in `nn_run`, backend-neutral `nn.h` (`nn_engine_open(name)`, one engine per process), `nntest` thread cases and `-F` fuzz under ASan/UBSan (in `gate.sh` FULL); the fuzz found an out-of-bounds read in `ogx_load` (conv blob sizes), fixed with load-time limits. (4) DONE: `tools/onnx2nna/mkpackage.py build|verify` + `docs/ogx-package.md` (layout, limits); the gate builds the yoloxn package, rebuilds it byte-identically, checks golden through `nn_load` and a tampered blob; package at `~/ogxwork/pkg/yoloxn-v1/` (not committed). Licence text = Apache-2.0 per the release notes. Golden vectors also pass on the T110 NNA (+ real CPU1 pin test) and on the Wyze v3 (cpu build, ~5-6 s/frame scalar, rvd running). Advisor follow-ups done: pin test really off CPU0, fuzz aimed at the tables (found a 32-bit overflow in `nna_add_ref`, fixed). (5) DONE: `ojzdl_resize_nv12` already exists (exact vs the legacy path, 3.3 ms on the T110 MXU3, 4.35 with rvd running); decode ~4 ms; ~60 ms/frame summed standalone; model sensitivity to the two-stage resample measured with `prep_cmp.py` (`docs/ogx-t31.md`). Not measurable: network time with rvd running. **All five done (2026-12-04).** Next, NOT started, the user's call: T41 conv speed (OGX conv ~50 ms vs onnaq 27); T31 MXU2 conv + QAT scales (#2367 P2 accepts ojzdl on the T31 first); Pad/Reshape/Transpose (Pad could fold into a Conv's padding); more than one input tensor; (DONE since: `tools/onna/pipeline.c`, one process on the T110 = 59.2 ms median per frame, T31 scalar 6.4 s; labelled AP50 through the NV12 path = -0.2 points, see `docs/ogx-t31.md`.)
  - **Risks:** yolov9-t weights licence unverified (the YOLOv9 code line is GPL-3.0; yoloxn is the Apache-2.0 default, yolov9 stays a test model); the GPL QEMU oracle must never move into a new repo (CPU golden in CI, oracle stays a local step); if code moves to `thingino-nn`, use a history-preserving split of `tools/onna` + `tools/onnx2nna`, never a copy (#2367 forbids two copies of the backend sources).
- **Camera capture done** (19:46, 769 frames, `~/ogxwork/data/cam124_raw`): camset kept 24 day + 1 night (n = 25, nearly empty scene; selected by yolov9). Numbers for yolov9 and yoloxn are in `docs/ogx-t31.md`. A much busier capture (people/cars in view) would be needed for real recall numbers. `pgrep -f cap124.sh` matches other commands that mention it: check `cap.log` instead.
- **Access update (2026-12-04):** the user allows stopping/starting rvd on BOTH cameras (T110 and Wyze v3); camera login is given by the user in chat (never commit it); writes still only under `/mnt/mmcblk0p1/`.
- Boards: T110 T41 at 192.168.0.161 (key login as root), Wyze v3 T31 at 192.168.0.39 (files in `ogx/`); rvd may be stopped/started on both (user, 2026-12-04). Write only under `/mnt/mmcblk0p1/`, `scp -O`. The T110 has `/mnt/mmcblk0p1/yx` (yoloxn files).
- Open user decisions: parity by measurement vs bit-exactness (recommended: measurement), accuracy tolerance, soak length; also: retune `class_thresholds` (OGX scores ~0.06 above onnaq's), in-domain AP50 set incl. package, whether to push (origin has 44ce900) and whether to post the OGX argument to themactep/thingino-firmware#2367 / gtxaspec/raptor-hal#30; one backend per process (`nn_engine_open`) vs per model; retuning the package's legacy `class_thresholds` (flagged unverified in its manifest); which workstream next (list above).

## 1. Goal and the user's decisions

**Goal:** run pre-trained ONNX models (test case: dbro's YOLOv9 v2.2, `yolov9-t-v22-best_320.onnx`, published weights, run unmodified where possible) on the T41 NNA, reusing the `tools/onna/` kernels, instead of going ONNX -> Ingenic's closed `magik-transform-tools` -> venus `.bin`. Why that route never existed: `ojzdl`/`onna` were built as bit-exact replacements for Ingenic's closed runtimes, not general ones, and the repo records no decision either way.

Decisions the user made (do not re-litigate):
- one process runs **N models** (YOLO + audio later share one NNA owner); the API holds N model contexts;
- **T31 is IN scope, ONNX via OGX** (user, 2026-12-04; it was out of scope until then). One format, one converter, one executor, later one raptor-hal backend; backends underneath: NNA (T41), MXU3 (T41), MXU2 (T31), scalar C. onnaq (venus .bin) and ojzdl (jzdl .bin) stay the shipping path on each chip until OGX reaches parity there, model by model (frozen = no new features, bug fixes continue); all three coexist meanwhile. Parity table in `docs/ogx-t31.md`. T31 board: Wyze v3 at 192.168.0.39, same write rule (`/mnt/mmcblk0p1/` only, ask before stopping daemons); scalar `ogx.mips` yolov9-t = 11.9 s/frame there, bit-identical. Plan and open checks: `docs/ogx-t31.md`;
- **QEMU/host first, device last**; the accuracy track runs in parallel with the C work;
- **audio is a later problem**, but its ONNX requirements must not be precluded (GTCRN is the reference, Silero VAD second; the list is in the plan file); EchoFree has no public weights yet;
- **stay on the track**: finish a stage, have the advisor review it, then go on;
- every stage ends with an advisor review; the PTQ-vs-QAT-vs-ReLU6 choice and the accuracy bar are the user's, not ours;
- the oracle's QEMU source lives at `~/gitprojects/qemu` (sparse clone of `gtxaspec/qemu`, branch `ingenic-txx`).

Plan file (milestones): `~/.claude/plans/why-haven-t-we-created-quiet-taco-of-68d40fb3-8825-49ac-bb9e-389a2e82b9cd.md`.

| Milestone | Status |
|---|---|
| M0 inventory, op coverage, SiLU table generator | done |
| M1 yolov9-t, bit-exact on host and NNA oracle | **done** (208 ops + C decode); device: whole network bit-exact on the T41 NNA (2026-12-04), 0.27 s cold process; per-op timing, arena, oc 24/18 fusion and decode written and host-verified, not yet run on the board |
| Accuracy track | PTQ is viable (see 5); real camera frames still wanted |
| M2 multi-model context + audio (state tensors, float fallback) | not started |
| M3 raptor-hal integration (`hal_jzdl_*` is detector-shaped) | not started |

## 2. Branch

`onnx2nna-m0` (from `main` at `d6d2448`), 12 commits, oldest first: `7b08bf1` M0 tools; `403ea88` format + stem slice; `0ed9837` oracle prelude `port_phase`; `9156b72` graph converter; `a57b7c2` clamped per-layer check; `a9205de` fake-quant simulator; `4a105ba` shared `quant.py`, per-class zp, exact LUT, `gate.sh`; `3ff30a6` fitted SiLU table; `d4b83f7` MaxPool/Resize/grouped convs, whole body; `b16b1c9` signed-delta fix; `21a3a73` heads, C decode, real pipeline; then this hand-off. `git log --oneline main..onnx2nna-m0`.

## 3. File map

- `docs/ogx-format.md`: the OGX model format (tensors of any rank/dtype, per-class zero point, state + view fields reserved, op types: Conv with act 3/4/5, Slice, Concat, AvgPool, Add, MaxPool, Resize; no `rec` ids in the file).
- `tools/onnx2nna/`
  - `convert.py` ONNX -> OGX (graph pass, Conv+SiLU fusion, grouped convs densified to block-diagonal, `--until` takes several outputs, per-layer checks, `--strict`);
  - `quant.py` shared by the converter and the simulator: image loader, scale classes over the whole network body (union-find over Slice/Concat/MaxPool/Resize/AvgPool), one calibration statistic, the saved scale table (`--scales`);
  - `ogx.py` format writer/reader + the NumPy golden executor;
  - `silu_table.py` fitted/interpolated 32-segment table and exact-LUT generators; `silu_cmp.py/.c` prove them bit-equal to the compiled `nnacpu.c`;
  - `evalsim.py` whole-network int8 simulation in onnxruntime + detection agreement; `analyze` mode re-scores a saved `--dump` pickle;
  - `dec_test.py` the C decode vs onnxruntime; `e2e_real.py` the real integer pipeline end to end;
  - `ogx_cmp.py` golden vs C (cpu / oracle; f32 compared bitwise); `gate.sh` the regression gate; `fetch_eval.py` rebuilds the image sets; `inventory.py` op histogram;
  - `README.md` the long lab notebook (read its last two sections; earlier ones are history).
- `tools/onna/`: `ogx.c/.h`, `ogxmain.c` (executor on `nnaeng` + `nnacpu`, `-e cpu|oracle|nna`; `make ogx.mips ogx-nna.mips`; `ogxrun.sh` is the on-camera run script), `ogxdec.c/.h`, `ogxdec_main.c` (YOLOv9 DFL decode + NMS), `Makefile` targets `ogx`, `ogxdec` (`ORACLE=1 QEMU_NNA_C=...` for `-e oracle`).

## 4. Reproduce from zero

```sh
D=$HOME/ogxwork; mkdir -p $D && cd <repo>
pip install --target $D/pylib onnx onnxruntime pillow numpy     # note: `python3 -I` ignores PYTHONPATH
export PYTHONPATH=$D/pylib
gh release download v2.2 -R dbro/frigate-detector-edgetpu-yolo9 -p yolov9-t-v22-best_320.onnx -D $D/m
python3 tools/onnx2nna/fetch_eval.py $D/data          # 1300 COCO val2017 images -> cal100 + ev1200 (not committed)
git clone --depth 1 --filter=blob:none --sparse https://github.com/gtxaspec/qemu ~/gitprojects/qemu   # once
git -C ~/gitprojects/qemu sparse-checkout set hw/misc include/hw/misc
M=$D/m/yolov9-t-v22-best_320.onnx
tools/onnx2nna/gate.sh $M $D/data/cal100 $D/data/ev1200            # FULL=1 adds the whole network + decode
# fake-quant simulator, held-out 800 images (tune on the first 400); --act exactlut|pwlinterp|qdq to compare
python3 tools/onnx2nna/evalsim.py $M --cal $D/data/cal100 --eval $D/data/ev1200 --scales $D/scales_k5.json --split 400
# the real pipeline
HEADS=$(for L in 0 1 2; do printf "/m/model.29/cv2.$L/cv2.$L.2/Conv_output_0 /m/model.29/cv3.$L/cv3.$L.2/Conv_output_0 "; done)
python3 tools/onnx2nna/convert.py $M $D/full.ogx --until $HEADS --cal $D/data/cal100 --eval $D/data/ev1200 --scales $D/scales_k5.json
make -C tools/onna ORACLE=1 QEMU_NNA_C=$HOME/gitprojects/qemu/hw/misc/ingenic-nna.c ogx ogxdec
python3 tools/onnx2nna/dec_test.py $M $D/data/ev1200 tools/onna/ogxdec 100
python3 tools/onnx2nna/e2e_real.py $M $D/full.ogx $D/data/ev1200 tools/onna/ogx tools/onna/ogxdec --start 400 --first 300
```
Device run (ask the user before stopping rvd; the board has no sftp-server and no `cmp`):
```sh
python3 -c "import sys;sys.path.insert(0,'tools/onnx2nna');import quant;ev=quant.load_dir(['$D/data/ev1200']);[ev[i].tofile('$D/bd/f%d.rgb'%i) for i in (400,401,402)]"
for i in 400 401 402; do tools/onna/ogx -e cpu $D/full.ogx $D/bd/f$i.rgb $D/bd/d$i; done   # the CPU baseline (host)
make -C tools/onna ogx.mips ogx-nna.mips MIPSCC=mipsel-linux-gnu-gcc
B=root@192.168.0.161; for f in tools/onna/ogx-nna.mips tools/onna/ogxrun.sh $D/full.ogx $D/bd/f40?.rgb $D/bd/d40?.*; do ssh $B "cat > /mnt/mmcblk0p1/$(basename $f)" < $f; done   # or scp -O
ssh $B 'cd /mnt/mmcblk0p1 && chmod +x ogxrun.sh ogx-nna.mips && ./ogxrun.sh'
```
`--scales FILE` is read if present (its key hashes the model, input size, calibration files, kmax, zp) and else calibrated and written; share it between `convert.py` and `evalsim.py`.
Naming: `convert.py --act pwl` is the fitted table (default) and `--act lut` the exact LUT; in `evalsim.py` the same are `pwlfit` and `exactlut`, and `pwlinterp` is a venus-style interpolated table.

## 5. Results (agreement with the FLOAT model's detections on COCO, **not mAP**)

Matching: same class, IoU >= 0.5, one-to-one greedy by float score; float detections at conf >= t are the pseudo ground truth; decode as dbro's `frigate_shim.py` (squash-resize to 320x320, class-agnostic NMS IoU 0.4); every 4th image grayscale.

- **Real integer pipeline** (`.ogx` via C `-e cpu`, C decode), 300 held-out images, t = 0.6: recall **95.7% [92.2, 97.6]**, 0.023 new FP per image, mean score delta -0.003. The simulator on the same images: 96.5%, 0.020 (so the simulator was faithful).
- **Simulator, held-out 800, fitted table, kmax 5, zp fit** (recall / new FP per img): t=0.4 94.8% / 0.052; 0.5 96.4% / 0.025; 0.6 95.0% [92.9, 96.5] / 0.029; 0.7 93.8% / 0.016. Gray at 0.6: 94.8% [90.1, 97.4]. Interpolated table for comparison: 88.3 / 87.2 / 84.8 / 80.1%.
- Per-layer converter error: worst conv 0.86 LSB, Add 0.74, head 0.502 `s_acc` (the bias-rounding bound); heads bitwise equal on C cpu and the NNA oracle at every checked cut; 19 shared scale classes, worst member keeps 6.7 effective bits.

Four findings that shaped the design:
1. venus's 32-segment SiLU table loses ~16 points of recall because its lines **interpolate at the segment edges** (a chord of SiLU's convex middle overshoots: one-signed, ~-0.03 score shift). Least-squares-fitting each segment (same table format, same fast vector requant) removes it. The exact 32 KB LUT scores the same but is slower on the camera (docs/nna-runtime.md speed round 4: LUT requant 302 ms vs vector 220 ms at that stage).
2. Clipping activation scales at p99.9 **destroys detections** (rare large activations are the strong objects); the converter uses "the k-th largest per-image max", kmax 5 (1/3/5/10 are indistinguishable on 800 images).
3. Fitting the zero point to the observed range instead of 128 is worth ~5 points of recall.
4. The DFL decode conv (weights 0..15) must stay float; the simulator once int8-quantized it by mistake.

## 6. Open items, in priority order

**On device** (status 2026-12-04)
1. DONE: static MIPS build. `make ogx.mips MIPSCC=mipsel-linux-gnu-gcc` (glibc, static, `-Werror`) runs on the uClibc board (kernel 4.4.94). yolov9-t `full.ogx`, 3 frames, `-e cpu`: all 18 head outputs bitwise equal to the host; ~6.6 s/frame CPU-only. Copy files with `scp -O` (the board has no sftp-server; `ssh 'cat > f' < f` also works).
2. OPEN, folded into the first NNA run: the `nna_vrq` check on generated fitted tables. No MXU3 QEMU exists (`~/jzdl-qemu` is gone, the sparse clone cannot build it), so it runs on the camera: `ogx-nna.mips -e nna -c` compares every fused conv's MXU3 vrq output against the scalar `nna_requant_silu` ("fused requant vs CPU" lines). `ogx` fills `nna_vrq` per 32-oc block in two 16-channel halves (`fused_rq` in `ogx.c`); compile-checked with `-DONNA_MXU3` only.
3. CODE DONE, NOT RUN: `ogx -e nna` (CPU0 pin + `nna_pin_isp_cpu0` as onnaq; `make ogx-nna.mips`).
4. DONE on the host: the fused requant (`fused_rq`): LUT, fitted SiLU (vrq on MXU3, LUT fallback elsewhere), heads. Under `-e oracle -c`: 104 fused convs bit-identical to the CPU requant, heads equal to the CPU baseline. Not fused (still sums + CPU requant): 32 convs with oc 24 and the 3 class heads with oc 18 (`nna_rq` needs oc % 16 == 0). Still to do: timing on the camera, an arena planned at load (tensor data is `posix_memalign(64)` per tensor today).
4b. NNA RUN (2026-12-04, noorio T110; rvd stopped with `raptorctl rvd stop`, restored with `S31raptor restart`, no watcher on this board). First run: 39 convs exact, then op 61 (48->48) differed: `nnaeng.c` took its paired 16-channel branch for any conv's last 16-channel block, but it assumes pixel stride 16/32 (fixed, `n == 16 && noc == 16`). Second run with the fix, `ogx-nna.mips -e nna -c`, 3 frames: all 104 fused convs (MXU3 vrq, fitted tables) and all 35 unfused convs bit-exact vs the CPU, all six heads md5-identical to the CPU results (frame 400 checked explicitly; 401 and 402 printed no DIFF). This closes items 2, 3 and 4 (fused) on a real chip. Without `-c`: 0.26-0.27 s per cold process (model read from SD, weight upload, one inference, output write; NOT a steady-state per-frame number; outputs verified md5-equal to the CPU results) vs 6.6 s CPU-only; no watchdog reset; rvd and the other daemons back up.
5. HOST DONE (2026-12-04, not yet on the board): (a) `ogx -T|-TT [-n N]`: per-op-kind and per-op ms, mean over runs 1..N-1 in one process (run 0, the cold one, is printed alone); host CPU engine: conv 99.6% of 460 ms. (b) Tensor arena planned at load (`plan_arena` in `ogx.c`: lifetime intervals, largest first, lowest 64-aligned offset; outputs live to the end): 800 KB vs 8252 KB with one buffer per tensor; heads bit-identical on cpu. (c) the 24-channel and 18-channel convs now go through the fused requant: all 139 convs under `-e oracle -c`, 0 bytes differ, heads md5-equal to CPU. The NNA-oracle path needed a channel clamp for a half block (`nnaeng.c`); the MXU3 path (partial block via `tmp` + memcpy, zero-padded vrq) is compile-checked only and **must be run on the camera** (`ogxrun.sh -c` covers it). (d) `make ogxdec.mips`: the MIPS build of the decode is bit-identical to the host's under user-mode `qemu-mipsel` on 3 frames (device decode time and result still unmeasured); `ogxrun.sh` now also runs `-T -n 5` and the device decode if `ogxdec.mips` and host `r40?.dets` (`ogxdec ... r$i.dets` on the CPU heads) are copied over.
5b. DEVICE RUN of 5 (2026-12-04, noorio T110, `ogxrun.sh`, rvd stopped and restored): all 139 convs fused (incl. oc 24/18 on the MXU3 path) 0 differences vs CPU requant under `-c`; heads md5-equal on 3 frames and after 5 runs in one process (arena + caches fine); decode on the device: detections identical to host, 0.02 s. **Steady state 137 ms/frame** (run 0, cold: 214 ms): conv 43 ms (31%), **Add 55 ms (40%, 30 ops on the CPU)**, **AvgPool 34 ms (25%, 3 ops, CPU)**, concat 3, slice 1. Next speedups: Add (fuse into the preceding conv's requant or use the NNA QSUM add) and AvgPool (the SPPF-style pools; vectorize or NNA).
5b2. DEVICE (same day): the existing MXU3 `nna_vadd` (bit-identical, vaddtest) is now used for Add when the engine is the real MXU3 (`-c` compares it with `nna_add_ref`: 0 differ), and AvgPool uses a shift for power-of-two n with channels innermost. **Steady state 137 -> 57 ms/frame** (cold run 133 ms): conv 43 ms (76%), avgpool 7.5 ms, concat 3.1, add 2.0, slice 1.1. Heads md5-equal after 5 runs, device decode identical to host. Remaining: conv 43 ms (the 35 oc 24/18 convs are 4.8 ms of it), AvgPool 7.5 ms (still scalar), concat+slice 4 ms.
5d. M2 first slice (2026-12-04): multi-model contexts. `ogxmulti [-e eng] [-r N] img a.ogx b.ogx ...` (`make ogxmulti`, `ogxmulti.mips`): solo runs, then all models loaded together and interleaved A B A B (3 rounds, alternating order), every output byte-identical to its solo run; then N=12 load/run/free cycles. It is in `gate.sh` (FULL=1: full network + the model.22 cut, cpu and oracle) and `ogxrun.sh` (NNA, passes on the T110: 0 differ). Found and fixed: rec ids only increased, so ~7 reloads of a 139-conv model hit NNA_MAXREC; `ogx_free` now returns the records (`rec_alloc`, `nna_rec_free`); with recycling disabled the test fails at reload 4. The concurrency rule is stated in `ogx.h`: ONE `ogx_run` at a time across all contexts (one NNA, process-wide register state/caches, CPU0 pin); loads/frees not concurrent with a run. The vector add's `-c` check on the board: 30 lines, 0 bytes differ. Model classes (dbro labels-coco17plus1): person, bicycle, car, motorcycle, airplane, bus, train, truck, boat, bird, cat, dog, horse, sheep, cow, elephant, bear, animal: no chair/monitor, so zero detections in the empty-room night frames (`~/ogxwork/data/cam1_now`, kept as a negative set: 0 new FP/frame) is correct. Not done of M2: state tensors, float fallback, the GTCRN ops (audio).
5c. STILL OPEN: a run beside a live camera pipeline (NNA shared with rvd: M2/M3), real camera frames. The user allowed stopping/starting rvd freely (2026-12-04); writes still only under `/mnt/mmcblk0p1/`. Camera RTSP: `rtsp://<user>:<pass>@192.168.0.161:554/ch0` (2560x1440) and `/ch1` (640x360, the substream the detector normally reads); ask the user for the login (never commit it). Frames go to `~/ogxwork/data/cam*_*` (not committed).

**Calibration / accuracy**: real camera frames, day and night (COCO grayscale is a weak night-IR stand-in); a real mAP on labelled data if the accuracy bar needs one.

**Generality**: the decode is hardcoded for YOLOv9 DFL, reg_max 16, three strides (8/16/32), 18 classes; try another model (yolov9-s); build the op-coverage matrix and the export-time refusal (`docs/tasks.md` L37); ReLU/ReLU6, Gemm/MatMul/GRU/PRelu and Conv1D for audio (M2).

**Known limits**: the fused requant needs oc % 16 == 0 (the 24- and 18-channel convs still use sums + CPU requant); concat <= 4 inputs; C MaxPool is 5x5/1 only; `nna_rescale` hardcodes zp 128 (unused while classes stay unified); nnaeng's W cache is never freed and rec ids only increase (`NNA_MAXREC` 1024, ~7 reloads of a 140-conv model); no multi-model context yet (the format and loader are ready for it); venus `.bin` writing was deliberately dropped.

## 7. Device access

`root@192.168.0.161`, noorio T110 (`noorio_t110_t41nq_gc4023_aic8800d`, T41NQ, MXU3, 70 MB RAM, kernel 4.4.94). The user allows writing **only under `/mnt/mmcblk0p1/`** and running things there to test. So far only read-only inspection: `rvd`/`rod`/`rad`/`rsd` and friends are running, no process held `soc-nna`, `/dev/soc-nna` and `nna_lock` exist. **Ask the user before stopping `rvd`** (two NNA users wedge the chip; `tools/onna/v4run.sh` stops rvd for standalone runs). The docs measured on a Wyze Cam v4, not this board, so timings differ.

## 8. Conventions and traps

- Every scripted edit asserts it matched exactly once (the signed-score-delta bug came from an unguarded `str.replace` that silently did nothing).
- Never commit the GPL-derived `tools/onna/oracle/nnaoracle.*` or built binaries (`ogx`, `ogxdec`); both slipped into a commit once and were amended out; they are in `.gitignore`. The oracle source must stay outside the repo.
- Run `gate.sh` before every commit.
- `pkill -f` matches its own command line (it killed the shell once).
- `python3 -I` ignores `PYTHONPATH`; the gate runs the converter without `-I`.
- The scratchpad is volatile; everything reproducible is under `fetch_eval.py` + the commands in section 4.
- Calibration and evaluation sets must stay disjoint; choose hyperparameters on the first 400 eval images and report on the other 800.
