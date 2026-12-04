#!/usr/bin/env python3
# Copyright (C) 2026 Thingino Project
# SPDX-License-Identifier: MIT
"""Shared quantization setup for convert.py (-> OGX) and evalsim.py (onnxruntime fake-quant):
one image loader, one scale-class analysis over the WHOLE network body, one calibration statistic.
So the converter and the simulator cannot disagree about a scale.

Scale classes: Slice / Concat / MaxPool / nearest Resize / AveragePool tensors share one scale and
zero point (union-find), computed over the whole body even when only a cut is converted (a neck
Concat merges early tensors' classes).
Calibration statistic ("kmax"): for every tensor that gets a QDQ (SiLU conv output, Add output,
AveragePool output), the exact max and min over each calibration image; a class's `hi` is the
k-th LARGEST per-image max over the images (k = kmax; 1 = the single most extreme image), `lo` the
k-th SMALLEST per-image min, taken over all member tensors. Then (zp 'fit') s = (hi - min(lo, 0)) /
255 and zp = rint(-lo / s), or (zp '128') s = hi / 127, zp = 128.
"""
import glob, os
import numpy as np
import onnx
import onnxruntime as ort

SIZE = 320


def load_dir(dirs):
    """SIZE x SIZE RGB uint8 images of every *.jpg in `dirs` (sorted by path, no shuffling),
    squash-resized as Frigate does; every 4th image is grayscale replicated to 3 channels (a
    night-IR stand-in). Calibration and evaluation sets are separate directories, so they are
    disjoint by construction and no tool depends on a shuffle."""
    from PIL import Image
    if isinstance(dirs, str):
        dirs = [dirs]
    out = []
    for i, f in enumerate(sorted(f for d in dirs for f in glob.glob(d + '/*.jpg') + glob.glob(d + '/*.png'))):
        im = Image.open(f).convert('RGB')
        if i % 4 == 3 and not os.environ.get('OGX_NOGRAY'):	# OGX_NOGRAY=1: real camera frames, as captured
            im = im.convert('L').convert('RGB')
        out.append(np.asarray(im.resize((SIZE, SIZE), Image.BILINEAR)))
    return out


def files_of(dirs):
    if isinstance(dirs, str):
        dirs = [dirs]
    return sorted(f for d in dirs for f in glob.glob(d + '/*.jpg'))


def get_scales(m, cal_dirs, kmax, zpmode, path=None):
    """The scale table (+ info), from `path` if that file exists and was made with the same
    calibration files / kmax / zp mode, else calibrated now and written to `path`."""
    import json, hashlib, os
    files = files_of(cal_dirs)
    key = hashlib.sha1(('\n'.join(os.path.basename(f) for f in files) + '|%d|' % SIZE).encode() +
                       m.SerializeToString()).hexdigest()[:12]      # calibration files + input size + the model
    if path and os.path.exists(path):
        j = json.load(open(path))
        if (j['kmax'], j['zp'], j['cal_key']) == (kmax, zpmode, key):
            table = {t: (float(v[0]), int(v[1])) for t, v in j['table'].items()}
            info = dict(pre={t: tuple(v) for t, v in j['pre'].items()},
                        cls={c: tuple(v) for c, v in j['cls'].items()},
                        members={c: [tuple(x) for x in v] for c, v in j['members'].items()}, find=None)
            return table, info
        raise SystemExit(f'{path}: made with kmax {j["kmax"]} zp {j["zp"]} cal {j["cal_key"]}, '
                         f'asked for {kmax} {zpmode} {key}; delete it to recalibrate')
    table, info = scale_table(m, load_dir(cal_dirs), kmax, zpmode)
    if path:
        json.dump(dict(kmax=kmax, zp=zpmode, cal_key=key, n_cal=len(files),
                       table={t: list(v) for t, v in table.items()},
                       pre={t: list(v) for t, v in info['pre'].items()},
                       cls={c: list(v) for c, v in info['cls'].items()},
                       members={c: [list(x) for x in v] for c, v in info['members'].items()}), open(path, 'w'))
    return table, info


def body_and_classes(m, until=None):
    """(body tensors, qpoints, find, prod, init names); `until` cuts the body to its ancestors
    (only used for validation; scales are always taken from the whole body)"""
    g = m.graph
    prod = {o: n for n in g.node for o in n.output}
    cons = {}
    for n in g.node:
        for i in n.input:
            cons.setdefault(i, []).append(n)
    init = {i.name for i in g.initializer}
    silu_out, silu_nodes = {}, set()
    for n in g.node:
        if n.op_type == 'Conv':
            c = cons[n.output[0]]
            sg = [x for x in c if x.op_type == 'Sigmoid']
            mu = [x for x in c if x.op_type == 'Mul']
            if len(c) == 2 and len(sg) == 1 and len(mu) == 1 and set(mu[0].input) == {n.output[0], sg[0].output[0]}:
                silu_out[mu[0].output[0]] = n
                silu_nodes |= {id(n), id(sg[0]), id(mu[0])}
    def after_softmax(t, depth=0):
        """is `t` computed from a Softmax through shape ops only? (the DFL decode conv)"""
        n = prod.get(t)
        if n is None or depth > 8:
            return False
        if n.op_type == 'Softmax':
            return True
        return n.op_type in ('Reshape', 'Transpose', 'Split', 'Slice') and any(
            after_softmax(i, depth + 1) for i in n.input if i not in init)
    decode_conv = {id(n) for n in g.node if n.op_type == 'Conv' and id(n) not in silu_nodes and after_softmax(n.input[0])}
    body_and_classes.decode_conv = {n.output[0] for n in g.node if id(n) in decode_conv}
    # head convs: raw (no SiLU) convs that are not the float DFL decode conv
    head = [n for n in g.node if n.op_type == 'Conv' and id(n) not in silu_nodes and id(n) not in decode_conv]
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
    qpoints = []
    for t in sorted(body):
        n = prod[t]
        ins = [i for i in n.input if i not in init]
        if n.op_type in ('Slice', 'Concat', 'MaxPool', 'Resize'):
            for i in (ins[:1] if n.op_type != 'Concat' else ins):
                par[find(i)] = find(t)
        elif n.op_type == 'AveragePool':
            par[find(ins[0])] = find(t)
            qpoints.append(t)
        elif n.op_type == 'Add' or t in silu_out:
            qpoints.append(t)
    body_and_classes.silu_pre = {t: n.output[0] for t, n in silu_out.items()}
    return body, qpoints, find, prod, init


def tensor_stats(m, names, imgs):
    """exact per-image (max, min) of each named tensor: {name: (max[N], min[N])}"""
    mm = onnx.ModelProto(); mm.CopyFrom(m)
    del mm.graph.output[:]
    for t in names:
        mm.graph.output.append(onnx.ValueInfoProto(name=t))
    sess = ort.InferenceSession(mm.SerializeToString())
    mx = {t: [] for t in names}
    mn = {t: [] for t in names}
    for im in imgs:
        outs = sess.run(names, {m.graph.input[0].name: (im.astype(np.float32) / 255).transpose(2, 0, 1)[None]})
        for t, o in zip(names, outs):
            mx[t].append(float(o.max())); mn[t].append(float(o.min()))
    return {t: (np.array(mx[t]), np.array(mn[t])) for t in names}


def scale_table(m, cal_imgs, kmax=5, zpmode='fit', until=None):
    """{tensor name: (scale, zp)} for every quantized-class tensor of the body, and info:
    {'members': {class: [(member hi, name)]}, 'find': find}"""
    body, qpoints, find, prod, init = body_and_classes(m, until)
    st = tensor_stats(m, qpoints, cal_imgs)
    k = max(1, min(int(kmax), len(cal_imgs)))
    cls, members = {}, {}
    for t in qpoints:
        mx, mn = st[t]
        hi, lo = float(np.sort(mx)[-k]), float(np.sort(mn)[k - 1])
        c = find(t)
        a = cls.setdefault(c, [-1e30, 1e30])
        a[0], a[1] = max(a[0], hi), min(a[1], lo)
        members.setdefault(c, []).append((hi, t))
    sz = {}
    for c, (hi, lo) in cls.items():
        if zpmode == '128':
            sz[c] = (hi / 127, 128)
        else:
            lo = min(lo, 0.0)
            s = (hi - lo) / 255
            sz[c] = (s, int(np.clip(np.rint(-lo / s), 0, 255)))
    table = {}
    for t in body:
        c = find(t)
        if c in sz:
            table[t] = sz[c]
    for t in qpoints:
        table[t] = sz[find(t)]
    # per SiLU conv: the pre-activation range [zlo, zhi] (same k-th extreme statistic), for tight tables
    sp = body_and_classes.silu_pre
    pre = {}
    ps = tensor_stats(m, [sp[t] for t in qpoints if t in sp], cal_imgs)
    for t in qpoints:
        if t in sp:
            mx, mn = ps[sp[t]]
            pre[t] = (float(np.sort(mn)[k - 1]), float(np.sort(mx)[-k]))
    return table, dict(members={c: v for c, v in members.items()}, find=find, cls=cls, pre=pre)
