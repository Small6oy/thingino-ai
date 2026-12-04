#!/usr/bin/env python3
# Copyright (C) 2026 Thingino Project
# SPDX-License-Identifier: MIT
"""Whole-network int8 fake-quant simulation in onnxruntime + detection agreement vs the float model.

  evalsim.py model.onnx imgdir [--cal 100] [--mode zp128|zpfit] [--pct 99.9] [--gate]

Quantization points follow convert.py's rules: u8 activations after every SiLU conv, Add and
AveragePool (QuantizeLinear -> DequantizeLinear with the class scale/zero point); Slice / Concat /
MaxPool / nearest Resize stay on the grid and put their tensors in ONE scale class (union-find).
Conv weights (head convs too) are per-channel int8, dequantized; head conv outputs stay float
(A_HEAD). The decode (DFL etc.) is float. Only the "body" (ancestors of the head convs' inputs)
is classed/quantized.
Metrics on the evaluation images (disjoint from calibration; 25% grayscale replicated to 3 ch):
  recall of float detections (IoU >= 0.5, same class) at conf 0.6, new false positives per image,
  score drift, head SQNR. Decode as dbro's frigate_shim: rows 0-3 xywh, 4.. class scores, class
  agnostic NMS IoU 0.4.
"""
import argparse, glob, os, sys
import numpy as np
import onnx
from onnx import helper, numpy_helper as nh, TensorProto
import onnxruntime as ort
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import convert as cv

SIZE = 320


def load_images(d, ncal, seed=0):
    from PIL import Image
    files = sorted(glob.glob(d + '/*.jpg'))
    rng = np.random.default_rng(seed)
    rng.shuffle(files)
    out = []
    for i, f in enumerate(files):
        im = Image.open(f).convert('RGB')
        if i % 4 == 3:                                   # 25% grayscale, 3 channels (night IR stand-in)
            im = im.convert('L').convert('RGB')
        out.append(np.asarray(im.resize((SIZE, SIZE), Image.BILINEAR)))   # squash, as Frigate
    return out[:ncal], out[ncal:]


def body_and_classes(m, until=None):
    g = m.graph
    prod = {o: n for n in g.node for o in n.output}
    cons = {}
    for n in g.node:
        for i in n.input:
            cons.setdefault(i, []).append(n)
    init = {i.name for i in g.initializer}
    # SiLU convs: Conv -> Sigmoid -> Mul
    silu_out, silu_nodes = {}, set()
    for n in g.node:
        if n.op_type == 'Conv':
            c = cons[n.output[0]]
            sg = [x for x in c if x.op_type == 'Sigmoid']
            mu = [x for x in c if x.op_type == 'Mul']
            if len(c) == 2 and len(sg) == 1 and len(mu) == 1 and set(mu[0].input) == {n.output[0], sg[0].output[0]}:
                silu_out[mu[0].output[0]] = n
                silu_nodes |= {id(n), id(sg[0]), id(mu[0])}
    head = [n for n in g.node if n.op_type == 'Conv' and id(n) not in silu_nodes]
    # body = ancestors of the head convs' inputs (or of `until`)
    body, stack = set(), [until] if until else [h.input[0] for h in head]
    while stack:
        t = stack.pop()
        if t in body or t not in prod:
            continue
        body.add(t)
        stack += [i for i in prod[t].input if i not in init]
    par = {}

    def find(t):
        par.setdefault(t, t)
        while par[t] != t:
            par[t] = par[par[t]]
            t = par[t]
        return t
    qpoints = []                                         # tensors that get a QDQ
    for t in body:
        n = prod[t]
        ins = [i for i in n.input if i not in init]
        if n.op_type in ('Slice', 'Concat', 'MaxPool', 'Resize'):
            for i in ins[:1] if n.op_type in ('Slice', 'MaxPool', 'Resize') else ins:
                par[find(i)] = find(t)
        elif n.op_type == 'AveragePool':
            par[find(ins[0])] = find(t)
            qpoints.append(t)
        elif n.op_type == 'Add':
            qpoints.append(t)
        elif t in silu_out:
            qpoints.append(t)
    return body, qpoints, find, prod, init


def calibrate(m, qpoints, find, imgs, pct, mode):
    sess_names = qpoints
    mm = onnx.ModelProto(); mm.CopyFrom(m)
    del mm.graph.output[:]
    for t in sess_names:
        mm.graph.output.append(onnx.ValueInfoProto(name=t))
    sess = ort.InferenceSession(mm.SerializeToString())
    rng = np.random.default_rng(1)
    samp = {t: [] for t in sess_names}
    for im in imgs:
        outs = sess.run(sess_names, {m.graph.input[0].name: (im.astype(np.float32) / 255).transpose(2, 0, 1)[None]})
        for t, o in zip(sess_names, outs):
            f = o.ravel()
            samp[t].append(f[rng.integers(0, f.size, 4000)])
            samp[t].append(np.array([f.max(), f.min()], np.float32))
    cls = {}
    for t in sess_names:
        a = np.concatenate(samp[t])
        cls.setdefault(find(t), []).append((float(np.percentile(a, pct)), float(np.percentile(a, 100 - pct))))
    par = {}
    for c, v in cls.items():
        hi = max(h for h, _ in v)
        lo = min(l for _, l in v)
        if mode == 'zp128':
            s, zp = hi / 127, 128
        else:                                            # zpfit: the observed [lo, hi] spans 0..255
            lo = min(lo, 0.0)
            s = (hi - lo) / 255
            zp = int(np.clip(np.rint(-lo / s), 0, 255))
        par[c] = (s, zp)
    return par


def make_sim(m, qpoints, find, scales, init):
    g = m.graph
    mm = onnx.ModelProto(); mm.CopyFrom(m)
    nodes = list(mm.graph.node)
    # int8-quantize every conv weight (per output channel), dequantized
    for i in mm.graph.initializer:
        if len(i.dims) == 4 and i.name.endswith('weight'):
            W = nh.to_array(i)
            sw = cv.wscale(W)
            Wd = np.clip(np.rint(W / sw[:, None, None, None]), -127, 127) * sw[:, None, None, None]
            i.CopyFrom(nh.from_array(Wd.astype(np.float32), i.name))
    new_nodes = []
    qs = set(qpoints)
    for n in nodes:
        outs = [o for o in n.output if o in qs]
        if not outs:
            new_nodes.append(n)
            continue
        o = outs[0]
        s, zp = scales[find(o)]
        pre = o + '_preq'
        n2 = onnx.NodeProto(); n2.CopyFrom(n)
        n2.output[list(n.output).index(o)] = pre
        new_nodes.append(n2)
        sn, zn = o + '_qs', o + '_qz'
        mm.graph.initializer.append(nh.from_array(np.float32(s), sn))
        mm.graph.initializer.append(nh.from_array(np.uint8(zp), zn))
        new_nodes.append(helper.make_node('QuantizeLinear', [pre, sn, zn], [o + '_q'], name=o + '_Q'))
        new_nodes.append(helper.make_node('DequantizeLinear', [o + '_q', sn, zn], [o], name=o + '_DQ'))
    del mm.graph.node[:]
    mm.graph.node.extend(new_nodes)
    return mm


def session(model_proto, extra=()):
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    mm = onnx.ModelProto(); mm.CopyFrom(model_proto)
    for t in extra:
        mm.graph.output.append(onnx.ValueInfoProto(name=t))
    return ort.InferenceSession(mm.SerializeToString(), so)


def decode(out, thr=0.6, iou=0.4):
    p = out[0].T                                          # [N, 22]
    box, sc = p[:, :4], p[:, 4:]
    cid, ms = sc.argmax(1), sc.max(1)
    k = ms >= thr
    box, ms, cid = box[k], ms[k], cid[k]
    xy = np.stack([box[:, 0] - box[:, 2] / 2, box[:, 1] - box[:, 3] / 2, box[:, 0] + box[:, 2] / 2, box[:, 1] + box[:, 3] / 2], 1)
    order = np.argsort(-ms)
    keep = []
    while len(order):
        i = order[0]; keep.append(i)
        if len(order) == 1:
            break
        r = order[1:]
        iw = np.clip(np.minimum(xy[i, 2], xy[r, 2]) - np.maximum(xy[i, 0], xy[r, 0]), 0, None)
        ih = np.clip(np.minimum(xy[i, 3], xy[r, 3]) - np.maximum(xy[i, 1], xy[r, 1]), 0, None)
        inter = iw * ih
        u = (xy[i, 2] - xy[i, 0]) * (xy[i, 3] - xy[i, 1]) + (xy[r, 2] - xy[r, 0]) * (xy[r, 3] - xy[r, 1]) - inter
        order = r[inter / np.maximum(u, 1e-9) <= iou]
    return xy[keep], ms[keep], cid[keep]


def iou1(a, B):
    iw = np.clip(np.minimum(a[2], B[:, 2]) - np.maximum(a[0], B[:, 0]), 0, None)
    ih = np.clip(np.minimum(a[3], B[:, 3]) - np.maximum(a[1], B[:, 1]), 0, None)
    i = iw * ih
    return i / np.maximum((a[2] - a[0]) * (a[3] - a[1]) + (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1]) - i, 1e-9)


def agreement(fl, qs, gray):
    """fl, qs: lists of (xyxy, score, cls) per image; returns dict of metrics"""
    nf = hit = 0; fps = 0; drift = []
    for (fb, fs, fc), (qb, qsc, qc) in zip(fl, qs):
        used = set()
        for b, s, c in zip(fb, fs, fc):
            nf += 1
            if len(qb):
                io = iou1(b, qb); io[qc != c] = 0
                j = int(io.argmax())
                if io[j] >= 0.5:
                    hit += 1; used.add(j); drift.append(abs(float(qsc[j]) - float(s)))
        for j in range(len(qb)):
            if j in used:
                continue
            io = iou1(qb[j], fb) if len(fb) else np.zeros(0)
            if len(io): io[fc != qc[j]] = 0
            if not len(io) or io.max() < 0.5:
                fps += 1
    n = max(len(fl), 1)
    return dict(n_float_dets=nf, recall=hit / max(nf, 1), new_fp_per_img=fps / n,
                drift_med=float(np.median(drift)) if drift else 0.0, drift_max=float(max(drift)) if drift else 0.0)


def run(a):
    m = onnx.load(a.onnx)
    cal, ev = load_images(a.images, a.cal)
    print(f'images: {len(cal)} calibration, {len(ev)} evaluation; ptc {a.pct}, mode {a.mode}')
    cv.PCT = a.pct
    body, qpoints, find, prod, init = body_and_classes(m)
    scales = calibrate(m, qpoints, find, cal, a.pct, a.mode)
    nclass = len(scales)
    print(f'body tensors {len(body)}, quantization points {len(qpoints)}, scale classes {nclass}')
    sim = make_sim(m, qpoints, find, scales, init)
    fs, ss = session(m), session(sim)
    inp = m.graph.input[0].name
    F, S, gray = [], [], []
    sq = {'box': [], 'cls': []}
    for i, im in enumerate(ev):
        x = (im.astype(np.float32) / 255).transpose(2, 0, 1)[None]
        f = fs.run(None, {inp: x})[0]; s = ss.run(None, {inp: x})[0]
        F.append(decode(f)); S.append(decode(s)); gray.append(bool((im[..., 0] == im[..., 1]).all() and (im[..., 1] == im[..., 2]).all()))
        for k, sl in (('box', slice(0, 4)), ('cls', slice(4, 22))):
            ff, ss_ = f[0, sl], s[0, sl]
            sq[k].append(10 * np.log10((ff ** 2).sum() / max(((ff - ss_) ** 2).sum(), 1e-12)))
    gray = np.array(gray)
    for name, sel in (('all', np.ones(len(ev), bool)), ('color', ~gray), ('gray', gray)):
        idx = np.where(sel)[0]
        r = agreement([F[i] for i in idx], [S[i] for i in idx], None)
        print(f'  {name:5s} n={len(idx):3d} float dets {r["n_float_dets"]:4d} | recall {100 * r["recall"]:5.1f}% | new FP/img {r["new_fp_per_img"]:.2f} | '
              f'score drift med {r["drift_med"]:.3f} max {r["drift_max"]:.3f}')
    print(f'  head SQNR: boxes median {np.median(sq["box"]):.1f} dB, class scores median {np.median(sq["cls"]):.1f} dB (worst {min(sq["cls"]):.1f})')
    return m, sim, scales, find, qpoints


def validate(a):
    """sim vs golden on a cut, with the converter's own scales injected"""
    import ogx
    m = onnx.load(a.onnx)
    cal_i, chk_i = cv.real_images(a.images_real, SIZE)
    cv.PCT = a.pct
    mdl, nodes, idx, _ = cv.convert(a.onnx, a.validate, SIZE, 0, cal_i)
    body, qpoints, find, prod, init = body_and_classes(m, a.validate)
    qpoints = [t for t in qpoints if t in idx]
    scales = {find(t): (mdl.tensors[idx[t]].scale, mdl.tensors[idx[t]].zp) for t in qpoints}
    sim = make_sim(m, qpoints, find, scales, init)
    names = [n.out for n in nodes]
    ss = session(sim, [t for t in names if t not in [o.name for o in sim.graph.output]])
    fs = session(m, [t for t in names])
    rows = {}
    for im in chk_i[:4]:
        v = ogx.run(mdl, {0: im})
        x = (im.astype(np.float32) / 255).transpose(2, 0, 1)[None]
        outs = ss.run(names, {m.graph.input[0].name: x})
        fl = fs.run(names, {m.graph.input[0].name: x})
        for n, o, f in zip(nodes, outs, fl):
            t = mdl.tensors[idx[n.out]]
            g = (v[idx[n.out]].astype(np.float64) - t.zp) * t.scale
            o = o[0].transpose(1, 2, 0); f = f[0].transpose(1, 2, 0)
            e = np.abs(o - g) / t.scale
            r = rows.setdefault(n.out, [0.0, 0.0, 1e9, 1e9])
            r[3] = min(r[3], 10 * np.log10((f ** 2).sum() / max(((f - g) ** 2).sum(), 1e-12)))   # golden vs float
            r[0] = max(r[0], float(e.max())); r[1] = max(r[1], float(np.quantile(e, .999)))
            r[2] = min(r[2], 10 * np.log10((f ** 2).sum() / max(((f - o) ** 2).sum(), 1e-12)))
    print('by depth (first 8 tensors, in topological order) [max, p99.9] LSB:', [(round(v[0], 1), round(v[1], 2)) for v in list(rows.values())[:8]])
    worst = sorted(rows.items(), key=lambda kv: -kv[1][0])[:4]
    print(f'sim vs golden over {len(rows)} tensors (LSB of the tensor): worst 4 [max, p99.9, sim-vs-float SQNR dB]')
    for k, (mx, p, sq, _g) in worst:
        print(f'   {mx:5.2f} {p:5.2f} {sq:5.1f}  {k[-40:]}')
    dd = [abs(v[2] - v[3]) for v in rows.values()]
    print(f'per-tensor SQNR vs float, sim vs golden: median |diff| {np.median(dd):.2f} dB, worst {max(dd):.2f} dB over {len(dd)} tensors')
    last = rows[nodes[-1].out]
    print(f'at the cut output: max {last[0]:.2f} LSB, p99.9 {last[1]:.2f}, sim-vs-float SQNR {last[2]:.1f} dB (golden: 16.5)')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('onnx'), ap.add_argument('images')
    ap.add_argument('--cal', type=int, default=100)
    ap.add_argument('--mode', default='zp128', choices=['zp128', 'zpfit'])
    ap.add_argument('--pct', type=float, default=99.9)
    ap.add_argument('--validate', help='tensor name: sim vs golden on this cut')
    ap.add_argument('--images-real', dest='images_real', help='real-image dir for --validate')
    a = ap.parse_args()
    validate(a) if a.validate else run(a)

