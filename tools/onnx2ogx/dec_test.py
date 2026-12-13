#!/usr/bin/env python3
# Copyright (C) 2026 Thingino Project
# SPDX-License-Identifier: MIT
"""The C head decode (tools/ogx/ogxdec.c) on its own, against onnxruntime:

  dec_test.py model.onnx imgdir ogxdec_binary [N]

Feeds ORT's FLOAT raw head-conv outputs to the C decode and compares with ORT's own decoded
[1, 22, 2100] (tolerance 5e-4 px on the boxes, 1e-6 on the scores). The box difference is the last-ulp
difference between onnxruntime's vectorized exp and libm in the DFL softmax, scaled by the stride (up
to 32): ~1.5e-4 px, six orders below anything a detector resolves; it cannot be bitwise because the two
exps differ, and the C NMS detections with
the Python decode() (evalsim.py) on the same output. First it checks the assumptions the decode
makes (anchor = cell centre, row-major per level, levels in order, strides 8/16/32) against the
anchor / stride constants inside the ONNX.
"""
import os, subprocess, sys, tempfile
import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper as nh
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evalsim, quant

model, imgdir, exe = sys.argv[1:4]
nimg = int(sys.argv[4]) if len(sys.argv) > 4 else 20
m = onnx.load(model)
init = {i.name: nh.to_array(i) for i in m.graph.initializer}
SIZE, NC = quant.SIZE, 18
strides = [8, 16, 32]
# assumptions vs the ONNX's own constants
anchors = [a for a in init.values() if a.shape == (1, 2, 2100)][0]
strv = [a for a in init.values() if a.shape == (1, 2100)][0]
ax, ay, st = [], [], []
for s in strides:
    g = SIZE // s
    yy, xx = np.meshgrid(np.arange(g) + 0.5, np.arange(g) + 0.5, indexing='ij')
    ax.append(xx.ravel()); ay.append(yy.ravel()); st.append(np.full(g * g, float(s)))
assert np.array_equal(anchors[0, 0], np.concatenate(ax)) and np.array_equal(anchors[0, 1], np.concatenate(ay)), 'anchor order'
assert np.array_equal(strv[0], np.concatenate(st)), 'strides'
print('anchor order, row-major levels, strides 8/16/32: match the ONNX constants')

heads = []
for l in range(3):
    heads += [f'/m/model.29/cv2.{l}/cv2.{l}.2/Conv_output_0', f'/m/model.29/cv3.{l}/cv3.{l}.2/Conv_output_0']
mm = onnx.ModelProto(); mm.CopyFrom(m)
for h in heads:
    mm.graph.output.append(onnx.ValueInfoProto(name=h))
sess = ort.InferenceSession(mm.SerializeToString())
imgs = quant.load_dir(imgdir)[:nimg]
worst_box = worst_cls = 0.0
ndet = nmismatch = 0
with tempfile.TemporaryDirectory() as w:
    for k, im in enumerate(imgs):
        outs = sess.run(None, {m.graph.input[0].name: (im.astype(np.float32) / 255).transpose(2, 0, 1)[None]})
        ref, raw = outs[0][0], outs[1:]                    # ref [22, 2100]
        files = []
        for i, r in enumerate(raw):
            p = f'{w}/h{i}.bin'
            r[0].transpose(1, 2, 0).astype('<f4').tofile(p)   # CHW -> HWC
            files.append(p)
        r = subprocess.run([exe, '-m', 'dfl', str(SIZE), str(NC), '0.6', '0.4', f'{w}/full.bin', f'{w}/dets.txt'] + files, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        full = np.fromfile(f'{w}/full.bin', '<f4').reshape(4 + NC, 2100)
        worst_box = max(worst_box, float(np.abs(full[:4] - ref[:4]).max()))
        worst_cls = max(worst_cls, float(np.abs(full[4:] - ref[4:]).max()))
        cd = np.array(open(f'{w}/dets.txt').read().split(), float).reshape(-1, 6)
        pb, ps, pc = evalsim.decode(ref[None], 0.6, 0.4, per_class=True)
        ndet += len(ps)
        if len(cd) != len(ps) or (len(ps) and (np.abs(cd[:, :4] - pb).max() > 1e-3 or np.abs(cd[:, 4] - ps).max() > 1e-5
                                                or (cd[:, 5].astype(int) != pc).any())):
            nmismatch += 1
            print(f'  image {k}: C {len(cd)} dets vs Python {len(ps)}')
# NMS is per class, which real images rarely exercise: two neighbouring stride-8 anchors with (almost) the same box must
# both survive when their classes differ, and the weaker one must go when they share a class
with tempfile.TemporaryDirectory() as w:
    for cls2, want in ((1, 2), (0, 1)):
        files = []
        for s in strides:
            g = SIZE // s
            box = np.zeros((g, g, 64), '<f4')
            box[..., 10::16] = 30                              # every side 10 cells
            cls = np.full((g, g, NC), -20, '<f4')
            if s == 8:
                cls[5, 5, 0], cls[5, 6, cls2] = 3, 2
            for name, a in (('box', box), ('cls', cls)):
                files.append(f'{w}/{name}{s}.bin')
                a.tofile(files[-1])
        r = subprocess.run([exe, '-m', 'dfl', str(SIZE), str(NC), '0.6', '0.4', f'{w}/full.bin', f'{w}/dets.txt'] + files, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        got = len(open(f'{w}/dets.txt').read().split()) // 6
        assert got == want, f'per-class NMS: {got} detections, want {want}'
# at most 100 per class: 120 empty boxes (IoU 0) of one class and one weaker box of another
with tempfile.TemporaryDirectory() as w:
    files = []
    for s in strides:
        g = SIZE // s
        box = np.zeros((g, g, 64), '<f4')
        box[..., 0::16] = 30                                   # every side 0 cells
        cls = np.full((g, g, NC), -20, '<f4')
        if s == 8:
            cls.reshape(-1, NC)[:120, 0] = 3
            cls.reshape(-1, NC)[120, 1] = 2
        for name, a in (('box', box), ('cls', cls)):
            files.append(f'{w}/{name}{s}.bin')
            a.tofile(files[-1])
    r = subprocess.run([exe, '-m', 'dfl', str(SIZE), str(NC), '0.6', '0.4', f'{w}/full.bin', f'{w}/dets.txt'] + files, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    got = len(open(f'{w}/dets.txt').read().split()) // 6
    assert got == 101, f'per-class cap: {got} detections, want 101'
print('per-class NMS: overlapping boxes of two classes both kept, of one class suppressed')
print(f'{len(imgs)} images: full decode worst |C - ORT|: boxes {worst_box:.2e} px, scores {worst_cls:.2e}; '
      f'NMS detections C vs Python: {ndet} dets, {nmismatch} images differ')
assert worst_box <= 5e-4 and worst_cls <= 1e-6 and nmismatch == 0
print('ok')
