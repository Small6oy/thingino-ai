#!/usr/bin/env python3
# Copyright (C) 2026 Thingino Project
# SPDX-License-Identifier: MIT
"""yoloxn v1 through OGX end to end: image -> .ogx (C executor) -> three float heads -> yolox_dec -> detections,
scored against the FLOAT ONNX model's detections (agreement with the float model on COCO images, NOT mAP;
same matching as evalsim.agreement).

  yolox_eval.py model.onnx model.ogx model.conf evaldir ogx_binary [--start S --first N --engine cpu|oracle]"""
import argparse, os, subprocess, sys, tempfile
import numpy as np
import onnx, onnxruntime as ort
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import evalsim, ogx, quant, yolox_dec as yd

ap = argparse.ArgumentParser()
for x in ('onnx', 'ogx', 'conf', 'evaldir', 'ogx_bin'):
    ap.add_argument(x)
ap.add_argument('--start', type=int, default=400), ap.add_argument('--first', type=int, default=300)
ap.add_argument('--engine', default='cpu')
ap.add_argument('--onnaq', nargs=2, metavar=('ONNAQ_BIN', 'MODEL.bin'), help='also run the legacy onnaq (-e cpu) on the venus .bin and score it the same way')
ap.add_argument('--ojzdl', nargs=2, metavar=('OJZDLRUN_BIN', 'MODEL.bin'), help='also run ojzdlrun on the jzdl .bin and score it the same way')
ap.add_argument('--dump', help='write the detections of both pipelines to this pickle')
a = ap.parse_args()

cf = yd.read_conf(a.conf)
nc = int(cf['num_classes'])
W, H = (int(v) for v in cf['input'].split('x'))
anchors = [[float(v) for v in cf[f'anchors_{s}'].split(',')] for s in (8, 16, 32)]
m = onnx.load(a.onnx)
quant.set_input(m)
assert quant.SIZE_WH == (W, H)
mdl = ogx.read(a.ogx)
outs = [i for i, t in enumerate(mdl.tensors) if t.flags & 2]
assert len(outs) == 3
order = sorted(outs, key=lambda i: -mdl.tensors[i].dims[1])        # strides 8, 16, 32 = grids large to small
fs = ort.InferenceSession(a.onnx)
ev = quant.load_dir(a.evaldir)[a.start:a.start + a.first]
F, R, Q, J = [], [], [], []
with tempfile.TemporaryDirectory() as w:
    for k, im in enumerate(ev):
        fo = fs.run(None, {m.graph.input[0].name: (im.astype(np.float32) / 255).transpose(2, 0, 1)[None]})
        names = [o.name for o in m.graph.output]
        fo = sorted(fo, key=lambda x: -x.shape[2])
        F.append(yd.decode([x[0].transpose(1, 2, 0) for x in fo], (8, 16, 32), anchors, W, H, nc))
        im.tofile(f'{w}/img.rgb')
        r = subprocess.run([a.ogx_bin, '-e', a.engine, a.ogx, f'{w}/img.rgb', f'{w}/o'], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-300:]
        hs = []
        for i in order:
            d = mdl.tensors[i].dims[1:]
            hs.append(np.fromfile(f'{w}/o.{i}', '<f4').reshape(d))
            os.unlink(f'{w}/o.{i}')
        R.append(yd.decode(hs, (8, 16, 32), anchors, W, H, nc))
        if a.onnaq:
            r = subprocess.run([a.onnaq[0], '-e', 'cpu', a.onnaq[1], '-', f'{w}/img.rgb', f'{w}/q'], capture_output=True, text=True)
            assert r.returncode == 0, r.stderr[-300:]
            qh = [np.fromfile(f'{w}/q.{l}.f32', '<f4').reshape(mdl.tensors[order[l]].dims[1:]) for l in range(3)]
            Q.append(yd.decode(qh, (8, 16, 32), anchors, W, H, nc))
        if a.ojzdl:
            r = subprocess.run([a.ojzdl[0], a.ojzdl[1], f'{w}/img.rgb', f'{w}/j'], capture_output=True, text=True)
            assert r.returncode == 0, r.stderr[-300:]
            raw = np.fromfile(f'{w}/j.-999.f32', '<f4')[3:]
            os.unlink(f'{w}/j.-999.f32')
            nb = int(raw[-1])
            dims = raw[-1 - 3 * nb : -1].reshape(nb, 3).astype(int)
            off, jh = 0, []
            for gh, gw, gc in dims:
                jh.append(raw[off : off + gh * gw * gc].reshape(gh, gw, gc))
                off += gh * gw * gc
            jh.sort(key=lambda arr: -arr.shape[0])
            J.append(yd.decode(jh, (8, 16, 32), anchors, W, H, nc))
        if (k + 1) % 50 == 0:
            print(f'  {k + 1}/{len(ev)}', flush=True)
if a.dump:
    import pickle
    pickle.dump(dict(F=F, R=R, Q=Q, J=J), open(a.dump, 'wb'))
print(f'yoloxn through OGX ({a.engine}) vs the float ONNX, {len(ev)} images, one-to-one matching:')
for t in (0.2, 0.3, 0.4, 0.5, 0.6):
    r = evalsim.agreement([evalsim.at(f, t) for f in F], [evalsim.at(x, t) for x in R])
    lo, hi = evalsim.wilson(r['hit'], r['n_float_dets'])
    line = (f'   t={t}: float dets {r["n_float_dets"]:4d} recall {100 * r["recall"]:5.1f}% [{100 * lo:.1f}, {100 * hi:.1f}] | new FP/img '
            f'{r["new_fp_per_img"]:.3f} | score delta mean {r["drift_signed"]:+.4f}')
    if Q:
        rq = evalsim.agreement([evalsim.at(f, t) for f in F], [evalsim.at(x, t) for x in Q])
        lq, hq = evalsim.wilson(rq['hit'], rq['n_float_dets'])
        line += f'\n         onnaq (venus .bin): recall {100 * rq["recall"]:5.1f}% [{100 * lq:.1f}, {100 * hq:.1f}] | new FP/img {rq["new_fp_per_img"]:.3f} | score delta mean {rq["drift_signed"]:+.4f}'
    if J:
        rj = evalsim.agreement([evalsim.at(f, t) for f in F], [evalsim.at(x, t) for x in J])
        lj, hj = evalsim.wilson(rj['hit'], rj['n_float_dets'])
        line += f'\n         ojzdl (jzdl  .bin): recall {100 * rj["recall"]:5.1f}% [{100 * lj:.1f}, {100 * hj:.1f}] | new FP/img {rj["new_fp_per_img"]:.3f} | score delta mean {rj["drift_signed"]:+.4f}'
    print(line)
