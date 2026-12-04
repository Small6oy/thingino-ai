#!/usr/bin/env python3
# Copyright (C) 2026 Thingino Project
# SPDX-License-Identifier: MIT
"""The REAL integer pipeline end to end: image -> .ogx (C executor, -e cpu or oracle) -> six float32
heads -> C decode + NMS (ogxdec) -> detections, scored against the float ONNX model's detections
(same symmetric operating points as evalsim.py) and against the fake-quant simulator's detections on
the same images (evalsim --dump pickle), which checks that the simulator was faithful.

  e2e_real.py model.onnx model.ogx evaldir ogx_binary ogxdec_binary [--first N --start S --dump pickle]
"""
import argparse, os, pickle, re, subprocess, sys, tempfile
import numpy as np
import onnx, onnxruntime as ort
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evalsim, ogx, quant

ap = argparse.ArgumentParser()
ap.add_argument('onnx'), ap.add_argument('ogx'), ap.add_argument('evaldir'), ap.add_argument('ogx_bin'), ap.add_argument('dec_bin')
ap.add_argument('--start', type=int, default=400), ap.add_argument('--first', type=int, default=300)
ap.add_argument('--engine', default='cpu'), ap.add_argument('--sim', help='evalsim --dump pickle to compare with')
a = ap.parse_args()

mdl = ogx.read(a.ogx)
heads = {}
for i, t in enumerate(mdl.tensors):
    if t.flags & 2:
        mm = re.search(r'cv([23])\.(\d)/cv\1\.\2\.2', t.name)
        assert mm, t.name
        heads[(int(mm.group(2)), 'box' if mm.group(1) == '2' else 'cls')] = i
assert len(heads) == 6
m = onnx.load(a.onnx)
fs = ort.InferenceSession(a.onnx)
ev = quant.load_dir(a.evaldir)[a.start:a.start + a.first]
F, R = [], []
with tempfile.TemporaryDirectory() as w:
    for k, im in enumerate(ev):
        out = fs.run(None, {m.graph.input[0].name: (im.astype(np.float32) / 255).transpose(2, 0, 1)[None]})[0]
        F.append(evalsim.decode(out, 0.05))
        im.tofile(f'{w}/img.rgb')
        r = subprocess.run([a.ogx_bin, '-e', a.engine, a.ogx, f'{w}/img.rgb', f'{w}/o'], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-300:]
        files = []
        for l in range(3):
            for kind in ('box', 'cls'):
                files.append(f'{w}/o.{heads[(l, kind)]}')
        r = subprocess.run([a.dec_bin, str(quant.SIZE), '18', '0.05', '0.4', f'{w}/full.bin', f'{w}/dets.txt'] + files, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        d = np.array(open(f'{w}/dets.txt').read().split(), float).reshape(-1, 6)
        R.append((d[:, :4].astype(np.float64), d[:, 4].astype(np.float64), d[:, 5].astype(int)))
        for l in range(3):
            for kind in ('box', 'cls'):
                os.unlink(f'{w}/o.{heads[(l, kind)]}')
        if (k + 1) % 50 == 0:
            print(f'  {k + 1}/{len(ev)}', flush=True)
if a.sim:
    S = pickle.load(open(a.sim, 'rb'))['S'][a.start:a.start + a.first]
print(f'real integer pipeline ({a.engine}) + C decode vs float ONNX, {len(ev)} images, one-to-one matching:')
for t in (0.4, 0.5, 0.6, 0.7):
    r = evalsim.agreement([evalsim.at(f, t) for f in F], [evalsim.at(x, t) for x in R])
    lo, hi = evalsim.wilson(r['hit'], r['n_float_dets'])
    line = (f'   t={t}: float dets {r["n_float_dets"]:4d} recall {100 * r["recall"]:5.1f}% [{100 * lo:.1f}, {100 * hi:.1f}] | new FP/img '
            f'{r["new_fp_per_img"]:.3f} | score delta mean {r["drift_signed"]:+.4f}')
    if a.sim:
        rs = evalsim.agreement([evalsim.at(f, t) for f in F], [evalsim.at(x, t) for x in S])
        line += f' || simulator: recall {100 * rs["recall"]:5.1f}% FP/img {rs["new_fp_per_img"]:.3f}'
    print(line)
