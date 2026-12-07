#!/usr/bin/env python3
# Copyright (C) 2026 Thingino Project
# SPDX-License-Identifier: MIT
"""What does the camera's preprocessing (NV12 640x360 -> RGB 416x320 stretch through ojzdl_resize_nv12: BT.601 full range, jzdl bilinear)
cost the FLOAT yoloxn, compared with the PIL path every accuracy number in docs/ogx-results.md used?
  prep_cmp.py model.onnx model.conf imgdir nv12cvt_binary [N] [--ogx model.ogx ogx_binary] [--dump out.pkl]
Each image is squash-resized to 640x360, converted to NV12 (BT.601 full range, 2x2 chroma average, the inverse of the camera's decode), then
  A  PIL BILINEAR from the original straight to 416x320 (the reference used so far)
  B  NV12 -> ojzdl_resize_nv12 (what rvd would feed)
  C  PIL BILINEAR from the 640x360 RGB (B without the NV12 round trip and the jzdl filter)
Float model on each; agreement of B and C with A, as in evalsim (same matching). With --ogx the integer model also runs on A and on B,
and --dump writes a pickle for yolox_ap.py (labelled AP50 on COCO ground truth): float(A), float(B), OGX(A), OGX(B)."""
import os, subprocess, sys, tempfile
import numpy as np
import onnx, onnxruntime as ort
from PIL import Image
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import evalsim, ogx, quant, yolox_dec as yd

args = sys.argv[1:]
ogx_pair = dump_to = None
for flag in ('--ogx', '--dump'):
    if flag in args:
        i = args.index(flag)
        if flag == '--ogx':
            ogx_pair = args[i + 1:i + 3]
            del args[i:i + 3]
        else:
            dump_to = args[i + 1]
            del args[i:i + 2]
model, conf, imgdir, cvt = args[:4]
N = int(args[4]) if len(args) > 4 else 200
cf = yd.read_conf(conf)
W, H = (int(v) for v in cf['input'].split('x'))
nc = int(cf['num_classes'])
anchors = [[float(v) for v in cf[f'anchors_{s}'].split(',')] for s in (8, 16, 32)]
m = onnx.load(model)
quant.set_input(m)
sess = ort.InferenceSession(model)


def detect(im):
    o = sess.run(None, {m.graph.input[0].name: (im.astype(np.float32) / 255).transpose(2, 0, 1)[None]})
    o = sorted(o, key=lambda x: -x.shape[2])
    return yd.decode([x[0].transpose(1, 2, 0) for x in o], (8, 16, 32), anchors, W, H, nc)


def to_nv12(rgb):
    r, g, b = (rgb[..., k].astype(np.float64) for k in range(3))
    y = 0.299 * r + 0.587 * g + 0.114 * b
    u = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b
    v = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b
    c = lambda p: p.reshape(p.shape[0] // 2, 2, p.shape[1] // 2, 2).mean((1, 3))
    uv = np.stack([c(u), c(v)], -1).reshape(rgb.shape[0] // 2, rgb.shape[1])
    return np.concatenate([np.clip(np.rint(y), 0, 255).reshape(-1), np.clip(np.rint(uv), 0, 255).reshape(-1)]).astype(np.uint8)


files = sorted(f for f in os.listdir(imgdir) if f.endswith('.jpg'))[:N]
A, B, C, RA, RB = [], [], [], [], []
if ogx_pair:
    mdl = ogx.read(ogx_pair[0])
    order = sorted([i for i, t in enumerate(mdl.tensors) if t.flags & 2], key=lambda i: -mdl.tensors[i].dims[1])


def detect_ogx(im, w):
    im.tofile(f'{w}/i.rgb')
    r = subprocess.run([ogx_pair[1], '-e', 'cpu', ogx_pair[0], f'{w}/i.rgb', f'{w}/o'], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-300:]
    hs = []
    for i in order:
        hs.append(np.fromfile(f'{w}/o.{i}', '<f4').reshape(mdl.tensors[i].dims[1:]))
        os.unlink(f'{w}/o.{i}')
    return yd.decode(hs, (8, 16, 32), anchors, W, H, nc)


with tempfile.TemporaryDirectory() as w:
    for i, f in enumerate(files):
        im = Image.open(os.path.join(imgdir, f)).convert('RGB')
        if i % 4 == 3:                                   # as quant.load_dir: every 4th image grayscale
            im = im.convert('L').convert('RGB')
        big = im.resize((640, 360), Image.BILINEAR)
        A.append(detect(np.asarray(im.resize((W, H), Image.BILINEAR))))
        C.append(detect(np.asarray(big.resize((W, H), Image.BILINEAR))))
        to_nv12(np.asarray(big)).tofile(f'{w}/f.nv12')
        subprocess.run([cvt, '640', '360', str(W), str(H), f'{w}/f.nv12', f'{w}/f.rgb'], check=True)
        imB = np.fromfile(f'{w}/f.rgb', np.uint8).reshape(H, W, 3)
        B.append(detect(imB))
        if ogx_pair:
            RA.append(detect_ogx(np.asarray(im.resize((W, H), Image.BILINEAR)), w))
            RB.append(detect_ogx(imB, w))
print(f'{len(files)} images; float yoloxn, detections of B (NV12 + ojzdl_resize_nv12) and C (PIL from 640x360) against A (PIL from the original):')
for t in (0.2, 0.3, 0.4, 0.5, 0.6):
    row = f'  t={t}:'
    for name, X in (('B', B), ('C', C)):
        r = evalsim.agreement([evalsim.at(f, t) for f in A], [evalsim.at(x, t) for x in X])
        row += f' {name} recall {100 * r["recall"]:5.1f}% newFP/img {r["new_fp_per_img"]:.3f} dscore {r["drift_signed"]:+.4f} |'
    print(row + f' (A dets {r["n_float_dets"]})')
if ogx_pair:
    print('integer OGX (host cpu engine) on the NV12 path (S) vs the float model on the PIL path (A), and OGX on PIL (R):')
    for t in (0.2, 0.3, 0.4, 0.5, 0.6):
        row = f'  t={t}:'
        for name, X in (('R', RA), ('S', RB)):
            r = evalsim.agreement([evalsim.at(f, t) for f in A], [evalsim.at(x, t) for x in X])
            row += f' {name} recall {100 * r["recall"]:5.1f}% newFP/img {r["new_fp_per_img"]:.3f} |'
        print(row)
if dump_to:
    import pickle
    pickle.dump(dict(F=A, R=RA, Q=[], extra=dict(FB=B, RB=RB), files=files), open(dump_to, 'wb'))
