#!/usr/bin/env python3
# Copyright (C) 2026 Thingino Project
# SPDX-License-Identifier: MIT
"""The C anchor decode (tools/ogx/ogxdec5.c) against yolox_dec.py on the float ONNX heads:
  dec5_test.py model.onnx model.conf imgdir ogxdec_binary [N] [conf]
Same detections (count, class), boxes within 1e-2 px, scores within 1e-5."""
import os, subprocess, sys, tempfile
import numpy as np
import onnx, onnxruntime as ort
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quant, yolox_dec as yd

model, conf_file, imgdir, exe = sys.argv[1:5]
n = int(sys.argv[5]) if len(sys.argv) > 5 else 30
thr = float(sys.argv[6]) if len(sys.argv) > 6 else 0.05
cf = yd.read_conf(conf_file)
nc = int(cf['num_classes'])
W, H = (int(v) for v in cf['input'].split('x'))
anc = [cf[f'anchors_{s}'] for s in (8, 16, 32)]
m = onnx.load(model)
quant.set_input(m)
sess = ort.InferenceSession(model)
bad = tot = 0
worst = 0.0
with tempfile.TemporaryDirectory() as w:
    for k, im in enumerate(quant.load_dir(imgdir)[:n]):
        outs = sorted(sess.run(None, {m.graph.input[0].name: (im.astype(np.float32) / 255).transpose(2, 0, 1)[None]}), key=lambda x: -x.shape[2])
        hs = [o[0].transpose(1, 2, 0).astype('<f4') for o in outs]
        files = []
        for i, h in enumerate(hs):
            h.tofile(f'{w}/h{i}.bin')
            files.append(f'{w}/h{i}.bin')
        r = subprocess.run([exe, '-m', 'anchor', str(W), str(H), str(nc), str(thr), '0.45', f'{w}/d.txt'] + anc + files, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        c = np.array(open(f'{w}/d.txt').read().split(), float).reshape(-1, 6)
        pb, ps, pc = yd.decode(hs, (8, 16, 32), [[float(v) for v in a.split(',')] for a in anc], W, H, nc, thr)
        tot += len(ps)
        if len(c) != len(ps) or (len(ps) and ((c[:, 5].astype(int) != pc).any() or np.abs(c[:, 4] - ps).max() > 1e-5 or np.abs(c[:, :4] - pb).max() > 1e-2)):
            bad += 1
            print(f'  image {k}: C {len(c)} dets vs Python {len(ps)}')
        elif len(ps):
            worst = max(worst, float(np.abs(c[:, :4] - pb).max()))
print(f'{n} images, {tot} detections at conf {thr}: {bad} images differ; worst box difference {worst:.2e} px')
assert bad == 0
print('ok')
