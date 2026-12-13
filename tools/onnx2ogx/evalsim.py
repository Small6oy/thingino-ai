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
import quant

SIZE = 320


import quant

body_and_classes = quant.body_and_classes


def silu_lut_q(s, zp, kind, zmin=None, zhi=0.0, fit=False):
    """uint8 code for every table index i (t = i - 1, t in -1 .. 32767) and the (zmin, dz) mapping.
    kind 'pwl': the device's 32-segment table (nna_silu_lut); 'exact': exact SiLU on the same grid."""
    import silu_table as st
    zmin = cv.ZMIN if zmin is None else zmin
    dy, y, zmax = st.silu_table(zmin, zhi, s, zp, fit)
    dz = (zmax - zmin) / (st.NSEG * st.SEG)
    t = np.arange(-1, st.TMAX + 1, dtype=np.int64)
    if kind == 'pwl':
        sc = np.clip(t >> 10, 0, st.NSEG - 1)
        v = y[sc].astype(np.float32) + dy[sc].astype(np.float32) * (np.clip(t, 0, st.TMAX) - sc * st.SEG).astype(np.float32) / np.float32(st.SEG)
        v = np.where(t < 0, np.float32(y[0]), v)
        q = np.clip(np.rint(v / np.float32(128)), 0, 255)
    else:
        q, _ = st.silu_lut(zmin, s, zp)
    return q.astype(np.uint8), dz, zmin


def make_sim(m, qpoints, table, init, act='qdq', prerange=None):
    """act: 'qdq' = exact SiLU then quantize; 'pwl' / 'exactlut' = the conv output goes through the
    device's table lookup (t = rint((z - zmin) / dz), clip, gather), PWL or exact SiLU on that grid"""
    g = m.graph
    mm = onnx.ModelProto(); mm.CopyFrom(m)
    nodes = list(mm.graph.node)
    skip = set()                                         # the float DFL decode conv keeps its exact weights
    for n in g.node:
        if n.op_type == 'Conv' and n.output[0] in quant.body_and_classes.decode_conv:
            skip.add(n.input[1])
    for i in mm.graph.initializer:
        if len(i.dims) == 4 and i.name.endswith('weight') and i.name not in skip:
            W = nh.to_array(i)
            sw = cv.wscale(W)
            Wd = np.clip(np.rint(W / sw[:, None, None, None]), -127, 127) * sw[:, None, None, None]
            i.CopyFrom(nh.from_array(Wd.astype(np.float32), i.name))
    cons = {}
    for n in g.node:
        for i in n.input:
            cons.setdefault(i, []).append(n)
    silu_conv = {}                                       # Mul output -> conv output
    for n in g.node:
        if n.op_type == 'Conv':
            c = cons[n.output[0]]
            mu = [x for x in c if x.op_type == 'Mul']
            if len(c) == 2 and len(mu) == 1 and any(x.op_type == 'Sigmoid' for x in c):
                silu_conv[mu[0].output[0]] = n.output[0]
    new_nodes = []
    qs = set(qpoints)
    for n in nodes:
        outs = [o for o in n.output if o in qs]
        if not outs:
            new_nodes.append(n)
            continue
        o = outs[0]
        s, zp = table[o]
        sn, zn = o + '_qs', o + '_qz'
        mm.graph.initializer.append(nh.from_array(np.float32(s), sn))
        mm.graph.initializer.append(nh.from_array(np.uint8(zp), zn))
        if act != 'qdq' and o in silu_conv:
            new_nodes.append(n)                          # the Mul stays (dead): its output is replaced below
            if n.op_type != 'Mul':
                continue
            zl, zh = prerange[o] if prerange else (None, 0.0)
            zl = None if zl is None else float(np.clip(min(zl, -1.5), -8.0, -1.5))
            q, dz, zmin_ = silu_lut_q(s, zp, 'pwl' if act.startswith('pwl') else 'exact', zl, zh, act.endswith('fit') or act.endswith('fitrange'))
            c = silu_conv[o]
            mm.graph.initializer.append(nh.from_array(q, o + '_lut'))
            for nm, val in (('zmin', zmin_), ('dz', dz), ('lo', -1.0), ('hi', 32767.0)):
                mm.graph.initializer.append(nh.from_array(np.float32(val), f'{o}_{nm}'))
            mm.graph.initializer.append(nh.from_array(np.int64(1), o + '_one'))
            pre = o + '_deadmul'
            new_nodes[-1] = onnx.NodeProto(); new_nodes[-1].CopyFrom(n)
            new_nodes[-1].output[0] = pre
            new_nodes += [helper.make_node('Sub', [c, o + '_zmin'], [o + '_a']),
                          helper.make_node('Div', [o + '_a', o + '_dz'], [o + '_b']),
                          helper.make_node('Round', [o + '_b'], [o + '_c']),
                          helper.make_node('Clip', [o + '_c', o + '_lo', o + '_hi'], [o + '_d']),
                          helper.make_node('Cast', [o + '_d'], [o + '_e'], to=TensorProto.INT64),
                          helper.make_node('Add', [o + '_e', o + '_one'], [o + '_f']),
                          helper.make_node('Gather', [o + '_lut', o + '_f'], [o + '_q'], axis=0),
                          helper.make_node('DequantizeLinear', [o + '_q', sn, zn], [o], name=o + '_DQ')]
            continue
        pre = o + '_preq'
        n2 = onnx.NodeProto(); n2.CopyFrom(n)
        n2.output[list(n.output).index(o)] = pre
        new_nodes.append(n2)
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


def decode(out, thr=0.6, iou=0.4, per_class=False):
    p = out[0].T                                          # [N, 22]
    box, sc = p[:, :4], p[:, 4:]
    cid, ms = sc.argmax(1), sc.max(1)
    k = ms >= thr
    box, ms, cid = box[k], ms[k], cid[k]
    xy = np.stack([box[:, 0] - box[:, 2] / 2, box[:, 1] - box[:, 3] / 2, box[:, 0] + box[:, 2] / 2, box[:, 1] + box[:, 3] / 2], 1)
    order = np.argsort(-ms, kind='stable')           # ties: lower anchor index first (the C decode does the same)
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
        ok = inter / np.maximum(u, 1e-9) <= iou
        if per_class:
            ok |= cid[r] != cid[i]
        order = r[ok]
    if per_class:                                       # at most 100 per class, as the C decode
        keep = [i for n, i in enumerate(keep) if (cid[keep[:n]] == cid[i]).sum() < 100]
    return xy[keep], ms[keep], cid[keep]


def iou1(a, B):
    iw = np.clip(np.minimum(a[2], B[:, 2]) - np.maximum(a[0], B[:, 0]), 0, None)
    ih = np.clip(np.minimum(a[3], B[:, 3]) - np.maximum(a[1], B[:, 1]), 0, None)
    i = iw * ih
    return i / np.maximum((a[2] - a[0]) * (a[3] - a[1]) + (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1]) - i, 1e-9)


def agreement(fl, qs, gray=None):
    """fl, qs: per-image (xyxy, score, cls) lists. One-to-one greedy matching: float detections in
    descending score each take the best still-unused quantized detection of the same class with
    IoU >= 0.5. Returns recall, unmatched quantized detections per image ("new FP"), and the signed
    and absolute score deltas (quantized - float) over matched pairs."""
    nf = hit = fps = 0
    drift, sdrift = [], []
    for (fb, fs, fc), (qb, qsc, qc) in zip(fl, qs):
        used = np.zeros(len(qb), bool)
        for i in np.argsort(-fs):
            nf += 1
            if not len(qb):
                continue
            io = iou1(fb[i], qb)
            io[(qc != fc[i]) | used] = 0
            j = int(io.argmax())
            if io[j] >= 0.5:
                hit += 1
                used[j] = True
                d = float(qsc[j]) - float(fs[i])
                sdrift.append(d)
                drift.append(abs(d))
        fps += int((~used).sum())
    n = max(len(fl), 1)
    return dict(hit=hit, n_float_dets=nf, recall=hit / max(nf, 1), new_fp_per_img=fps / n,
                drift_signed=float(np.mean(sdrift)) if sdrift else 0.0,
                drift_med=float(np.median(drift)) if drift else 0.0, drift_max=float(max(drift)) if drift else 0.0)


def at(dets, t):
    xy, ms, cid = dets
    k = ms >= t
    return xy[k], ms[k], cid[k]


def run(a):
    m = onnx.load(a.onnx)
    table, info = quant.get_scales(m, a.cal, a.kmax, a.zp, a.scales)
    ev = quant.load_dir(a.eval)
    print(f'{len(quant.files_of(a.cal))} calibration images, {len(ev)} evaluation; kmax {a.kmax}, zp {a.zp}, act {a.act}')
    body, qpoints, find, prod, init = quant.body_and_classes(m)
    sim = make_sim(m, qpoints, table, init, a.act, info['pre'] if a.act in ('pwlinterprange', 'pwlfitrange') else None)
    fs, ss = session(m), session(sim)
    inp = m.graph.input[0].name
    F, S, gray = [], [], []
    sq = {'box': [], 'cls': []}
    for i, im in enumerate(ev):
        x = (im.astype(np.float32) / 255).transpose(2, 0, 1)[None]
        f = fs.run(None, {inp: x})[0]; s = ss.run(None, {inp: x})[0]
        # decode at 0.05 once: greedy NMS only lets a higher-scored box suppress a lower one, so
        # filtering these by score >= t equals decoding at t (every threshold t >= 0.05 follows)
        F.append(decode(f, 0.05)); S.append(decode(s, 0.05))
        gray.append(bool((im[..., 0] == im[..., 1]).all() and (im[..., 1] == im[..., 2]).all()))
        for k, sl in (('box', slice(0, 4)), ('cls', slice(4, 22))):
            ff, ss_ = f[0, sl], s[0, sl]
            sq[k].append(10 * np.log10((ff ** 2).sum() / max(((ff - ss_) ** 2).sum(), 1e-12)))
    if a.dump:
        import pickle
        pickle.dump(dict(F=F, S=S, gray=gray, args=vars(a)), open(a.dump, 'wb'))
    gray = np.array(gray)
    n = len(ev)
    first = np.arange(n) < a.split if a.split else np.zeros(n, bool)
    sel_report = ~first                                    # held-out part when --split is given
    print(f'  operating points on the {"held-out " + str(int(sel_report.sum())) if a.split else "all " + str(n)} images, '
          f'float >= t vs quantized >= t (matched: same class, IoU >= 0.5):')
    for name, sel in (('all', sel_report), ('gray', sel_report & gray)):
        for t in (0.4, 0.5, 0.6, 0.7):
            idx = np.where(sel)[0]
            r = agreement([at(F[i], t) for i in idx], [at(S[i], t) for i in idx], None)
            lo, hi = wilson(r['hit'], r['n_float_dets'])
            print(f'   {name:4s} t={t}: float dets {r["n_float_dets"]:4d} recall {100 * r["recall"]:5.1f}% [{100 * lo:.1f}, {100 * hi:.1f}] '
                  f'| new FP/img {r["new_fp_per_img"]:.3f} | score delta (quant - float) mean {r["drift_signed"]:+.4f}, |med| {r["drift_med"]:.3f}')
    idx = np.where(sel_report)[0]
    r6 = agreement([at(F[i], 0.6) for i in idx], [at(S[i], 0.6) for i in idx], None)
    r5 = agreement([at(F[i], 0.6) for i in idx], [at(S[i], 0.5) for i in idx], None)
    r1 = agreement([at(F[i], 0.6) for i in idx], [at(S[i], 0.1) for i in idx], None)
    miss = r6['n_float_dets'] - r6['hit']
    print(f'  float>=.6 vs quantized>=.5: recall {100 * r5["recall"]:.1f}% (asymmetric; a lower quantized threshold alone recovers detections '
          f'whatever the cause); of {miss} misses at .6, a same-class box exists at score >= .1 for {100 * (r1["hit"] - r6["hit"]) / max(miss, 1):.0f}%')
    print(f'  head SQNR: boxes median {np.median(sq["box"]):.1f} dB, class scores median {np.median(sq["cls"]):.1f} dB (worst {min(sq["cls"]):.1f})')


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def validate(a):
    """sim vs golden on a cut; both use quant.scale_table, asserted equal; per-tensor SQNR compared"""
    import ogx
    m = onnx.load(a.onnx)
    scales = quant.get_scales(m, a.cal, a.kmax, a.zp, a.scales)
    ev_i = quant.load_dir(a.eval)
    mdl, nodes, idx, _ = cv.convert(a.onnx, a.validate, quant.SIZE, scales)
    table = scales[0]
    for t, i in idx.items():
        if t in table:
            assert abs(mdl.tensors[i].scale - table[t][0]) <= 1e-7 * table[t][0] and mdl.tensors[i].zp == table[t][1], t
    print(f'converter and simulator scale tables equal on {len(idx)} tensors')
    body, qpoints, find, prod, init = quant.body_and_classes(m)
    qp = [t for t in qpoints if t in idx]
    sim = make_sim(m, qp, table, init, a.act)
    names = [n.out for n in nodes]
    ss = session(sim, [t for t in names if t not in [o.name for o in sim.graph.output]])
    fs = session(m, names)
    rows = {}
    for im in ev_i[:4]:
        v = ogx.run(mdl, {0: im})
        x = (im.astype(np.float32) / 255).transpose(2, 0, 1)[None]
        outs = ss.run(names, {m.graph.input[0].name: x})
        fl = fs.run(names, {m.graph.input[0].name: x})
        for n, o, f in zip(nodes, outs, fl):
            t = mdl.tensors[idx[n.out]]
            g = (v[idx[n.out]].astype(np.float64) - t.zp) * t.scale
            o = o[0].transpose(1, 2, 0); f = f[0].transpose(1, 2, 0)
            r = rows.setdefault(n.out, [1e9, 1e9])
            r[0] = min(r[0], 10 * np.log10((f ** 2).sum() / max(((f - o) ** 2).sum(), 1e-12)))
            r[1] = min(r[1], 10 * np.log10((f ** 2).sum() / max(((f - g) ** 2).sum(), 1e-12)))
    dd = [abs(v[0] - v[1]) for v in rows.values()]
    print(f'per-tensor SQNR vs float, sim vs golden ({a.act}): median |diff| {np.median(dd):.2f} dB, worst {max(dd):.2f} dB '
          f'over {len(dd)} tensors; at the cut: sim {rows[nodes[-1].out][0]:.1f} dB, golden {rows[nodes[-1].out][1]:.1f} dB')


def analyze(path, split):
    """operating points from a --dump pickle (no simulation)"""
    import pickle
    d = pickle.load(open(path, 'rb'))
    F, S, gray = d['F'], d['S'], np.array(d['gray'])
    n = len(F)
    sel = np.arange(n) >= split
    print(f'{path}: {int(sel.sum())} images ({"held-out" if split else "all"}), one-to-one matching')
    for name, sub in (('all', sel), ('gray', sel & gray)):
        for t in (0.4, 0.5, 0.6, 0.7):
            idx = np.where(sub)[0]
            r = agreement([at(F[i], t) for i in idx], [at(S[i], t) for i in idx])
            lo, hi = wilson(r['hit'], r['n_float_dets'])
            print(f'   {name:4s} t={t}: float dets {r["n_float_dets"]:4d} recall {100 * r["recall"]:5.1f}% [{100 * lo:.1f}, {100 * hi:.1f}] '
                  f'| new FP/img {r["new_fp_per_img"]:.3f} | score delta (quant - float) mean {r["drift_signed"]:+.4f}, |med| {r["drift_med"]:.3f}')


if __name__ == '__main__':
    if len(sys.argv) > 2 and sys.argv[1] == 'analyze':
        analyze(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 0)
        sys.exit(0)
    ap = argparse.ArgumentParser()
    ap.add_argument('onnx')
    ap.add_argument('--cal', nargs='+', required=True), ap.add_argument('--eval', nargs='+', required=True)
    ap.add_argument('--scales', help='scale table file (shared with convert.py): read if present, else written')
    ap.add_argument('--kmax', type=int, default=5)
    ap.add_argument('--zp', default='fit', choices=['fit', '128'])
    ap.add_argument('--act', default='pwlfit', choices=['qdq', 'pwlinterp', 'pwlinterprange', 'pwlfit', 'pwlfitrange', 'exactlut'],
                    help='pwlfit (default) = convert.py --act pwl (least-squares-fitted table); exactlut = convert.py --act lut; '
                         'pwlinterp = venus-style interpolated table; qdq = exact SiLU (optimistic)')
    ap.add_argument('--split', type=int, default=0, help='report only the images after the first N (the first N are the tuning part)')
    ap.add_argument('--dump', help='pickle of per-image float and quantized detections (decoded at 0.05)')
    ap.add_argument('--validate', help='tensor name: sim vs golden on this cut')
    a = ap.parse_args()
    validate(a) if a.validate else run(a)
