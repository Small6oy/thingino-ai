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
SIZE_WH = (SIZE, SIZE)      # (width, height) of the model input; set_input() changes it for a non-square model
YUV_IN = False              # the model's input is called yuv: images are fed as Y, U, V bytes (set_input())


def set_input(m):
    """take the image size from the model's input (NCHW), and whether it wants YUV"""
    global SIZE_WH, YUV_IN
    YUV_IN = m.graph.input[0].name == 'yuv'
    d = m.graph.input[0].type.tensor_type.shape.dim
    SIZE_WH = (d[3].dim_value, d[2].dim_value)


def to_yuv(rgb):
    """RGB image -> Y, U, V bytes (full range BT.601), one chroma value per 2x2 pixels, as an NV12 frame of this size"""
    f = rgb.astype(np.float32) @ np.array([[.299, .587, .114], [-.168736, -.331264, .5], [.5, -.418688, -.081312]], np.float32).T
    h, w = rgb.shape[:2]
    f[..., 1:] = (f[..., 1:] + 128).reshape(h // 2, 2, w // 2, 2, 2).mean((1, 3)).repeat(2, 0).repeat(2, 1)
    return np.clip(np.rint(f), 0, 255).astype(np.uint8)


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
        a = np.asarray(im.resize(SIZE_WH, Image.BILINEAR))
        out.append(to_yuv(a) if YUV_IN else a)
    return out


def files_of(dirs):
    if isinstance(dirs, str):
        dirs = [dirs]
    return sorted(f for d in dirs for f in glob.glob(d + '/*.jpg'))


def get_scales(m, cal_dirs, kmax, zpmode, path=None, qmax=255):
    """The scale table (+ info), from `path` if that file exists and was made with the same
    calibration files / kmax / zp mode, else calibrated now and written to `path`."""
    import json, hashlib, os
    files = files_of(cal_dirs)
    key = hashlib.sha1(('\n'.join(os.path.basename(f) for f in files) + '|%d|' % SIZE).encode() +
                       m.SerializeToString()).hexdigest()[:12]      # calibration files + input size + the model
    if SIZE_WH != (SIZE, SIZE):
        key = hashlib.sha1((key + '%dx%d' % SIZE_WH).encode()).hexdigest()[:12]
    if path and os.path.exists(path):
        j = json.load(open(path))
        if (j['kmax'], j['zp'], j['cal_key'], j.get('qmax', 255)) == (kmax, zpmode, key, qmax):
            table = {t: (float(v[0]), int(v[1])) for t, v in j['table'].items()}
            info = dict(pre={t: tuple(v) for t, v in j['pre'].items()},
                        cls={c: tuple(v) for c, v in j['cls'].items()},
                        members={c: [tuple(x) for x in v] for c, v in j['members'].items()}, find=None)
            return table, info
        raise SystemExit(f'{path}: made with kmax {j["kmax"]} zp {j["zp"]} cal {j["cal_key"]} qmax {j.get("qmax", 255)}, '
                         f'asked for {kmax} {zpmode} {key} {qmax}; delete it to recalibrate')
    table, info = scale_table(m, load_dir(cal_dirs), kmax, zpmode, qmax=qmax)
    if path:
        obj = dict(kmax=kmax, zp=zpmode, cal_key=key, n_cal=len(files),
                   table={t: list(v) for t, v in table.items()},
                   pre={t: list(v) for t, v in info['pre'].items()},
                   cls={c: list(v) for c, v in info['cls'].items()},
                   members={c: [list(x) for x in v] for c, v in info['members'].items()})
        if qmax != 255:
            obj['qmax'] = qmax
        json.dump(obj, open(path, 'w'), sort_keys=True)   # canonical: the file is byte-stable (determinism)
    return table, info


class Fusion:
    """one conv with its activation: kind 'silu' (Sigmoid+Mul), 'sigmoid', 'relu' (Relu or Clip(0, t) = ReLU6, ceiling t or None) or
    'lin' (none); `out` is the tensor after the activation, `ids` the ids of every fused node"""
    def __init__(self, kind, conv, out, ids, t=None):
        self.kind, self.conv, self.out, self.ids, self.t = kind, conv, out, ids, t


def clip_bounds(n, init_arr):
    """(min, max) of a Clip node (attributes below opset 11, constant inputs from 11), or None when a bound is
    missing or not a constant"""
    a = {x.name: onnx.helper.get_attribute_value(x) for x in n.attribute}
    lo = a.get('min', None if len(n.input) < 2 else (init_arr.get(n.input[1]) if n.input[1] else None))
    hi = a.get('max', None if len(n.input) < 3 else (init_arr.get(n.input[2]) if n.input[2] else None))
    if lo is None or hi is None:
        return None
    return float(np.asarray(lo).reshape(-1)[0]), float(np.asarray(hi).reshape(-1)[0])


def fusions(m, prod, cons, init_arr):
    """{conv output tensor: Fusion}. The ReLU-with-ceiling chain min(relu(y), t) as the T41 float export
    writes it is  Conv -> Relu(x) -> dw1x1(w=1, b=-t) -> Relu -> dw1x1(w=-1, b=0) -> Add(x, .);
    anything that does not match exactly is left unfused (and then fails loudly as an unsupported op)."""
    def cc(t):
        return cons.get(t, [])

    def dw1(n, w, b):          # a depthwise 1x1 conv with every weight w and every bias b
        a = {x.name: onnx.helper.get_attribute_value(x) for x in n.attribute}
        if n.op_type != 'Conv' or a.get('kernel_shape') != [1, 1] or len(n.input) != 3:
            return None
        W, B = init_arr.get(n.input[1]), init_arr.get(n.input[2])
        if W is None or B is None or a.get('group', 1) != W.shape[0] or not (W == w).all() or not (B == B.flat[0]).all():
            return None
        return float(B.flat[0]) if b is None else (float(B.flat[0]) if B.flat[0] == b else None)
    res = {}
    for n in m.graph.node:
        if n.op_type != 'Conv':
            continue
        c = cc(n.output[0])
        sg = [x for x in c if x.op_type == 'Sigmoid']
        mu = [x for x in c if x.op_type == 'Mul']
        if len(c) == 2 and len(sg) == 1 and len(mu) == 1 and set(mu[0].input) == {n.output[0], sg[0].output[0]}:
            res[mu[0].output[0]] = Fusion('silu', n, mu[0].output[0], {id(n), id(sg[0]), id(mu[0])})
        elif len(c) == 1 and c[0].op_type == 'Sigmoid' and c[0].output[0] not in {o.name for o in m.graph.output}:
            res[c[0].output[0]] = Fusion('sigmoid', n, c[0].output[0], {id(n), id(c[0])})
        elif len(c) == 1 and c[0].op_type == 'Clip' and clip_bounds(c[0], init_arr) is not None and clip_bounds(c[0], init_arr)[0] == 0.0:
            res[c[0].output[0]] = Fusion('relu', n, c[0].output[0], {id(n), id(c[0])}, t=clip_bounds(c[0], init_arr)[1])   # ReLU6
        elif len(c) == 1 and c[0].op_type == 'Relu':
            r1 = c[0]
            x = r1.output[0]
            cx = cc(x)
            if len(cx) == 2 and {k.op_type for k in cx} == {'Conv', 'Add'}:
                o = [k for k in cx if k.op_type == 'Conv'][0]
                ad = [k for k in cx if k.op_type == 'Add'][0]
                tb = dw1(o, 1.0, None)
                r2 = cc(o.output[0])
                nn = cc(r2[0].output[0]) if len(r2) == 1 and r2[0].op_type == 'Relu' else []
                if tb is not None and len(nn) == 1 and dw1(nn[0], -1.0, 0.0) is not None and \
                        len(cc(nn[0].output[0])) == 1 and cc(nn[0].output[0])[0] is ad and \
                        set(ad.input) == {x, nn[0].output[0]}:
                    res[ad.output[0]] = Fusion('relu', n, ad.output[0],
                                               {id(n), id(r1), id(o), id(r2[0]), id(nn[0]), id(ad)}, t=-tb)
                    continue
            res[x] = Fusion('relu', n, x, {id(n), id(r1)})
        else:
            res[n.output[0]] = Fusion('lin', n, n.output[0], {id(n)})
    return res


def is_head(f, cons, outs, depth=0):
    """a raw conv whose result leaves the body: a model output, or nothing the converter does (Add, Conv, ...)
    reads it, even through copy ops (yolov9's head convs go Concat -> Reshape -> decode)"""
    def feeds_body(t, d):
        if t in outs and not cons.get(t):
            return False
        for k in cons.get(t, []):
            if k.op_type in ('Add', 'Conv', 'AveragePool'):
                return True
            if k.op_type in ('Concat', 'Slice', 'Resize', 'MaxPool', 'ConvTranspose') and d < 40 and feeds_body(k.output[0], d + 1):
                return True
        return False
    return f.kind == 'lin' and not feeds_body(f.out, 0)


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
    from onnx import numpy_helper
    init_arr = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    fus = fusions(m, prod, cons, init_arr)
    outs = {o.name for o in g.output}
    silu_out = {t: f.conv for t, f in fus.items() if f.kind == 'silu'}
    silu_nodes = set().union(*[f.ids for f in fus.values() if f.kind == 'silu'], set())
    act_out = {t: f for t, f in fus.items() if f.kind in ('silu', 'relu')}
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
    # head convs: raw (no activation) convs that leave the body and are not the float DFL decode conv
    head = [f.conv for f in fus.values() if is_head(f, cons, outs) and id(f.conv) not in decode_conv]
    body_and_classes.fus, body_and_classes.heads = fus, {h.output[0] for h in head}
    body, stack = set(), [until] if until else [h.input[0] for h in head]
    while stack:
        t = stack.pop()
        if t in body or t not in prod:
            continue
        body.add(t)
        f = fus.get(t)
        stack += [f.conv.input[0]] if f else [i for i in prod[t].input if i not in init]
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
        if t in fus:
            qpoints.append(t)
        elif n.op_type in ('Slice', 'Concat', 'MaxPool', 'Resize', 'ConvTranspose'):
            for i in (ins[:1] if n.op_type != 'Concat' else ins):
                par[find(i)] = find(t)
        elif n.op_type == 'AveragePool':
            par[find(ins[0])] = find(t)
            qpoints.append(t)
        elif n.op_type == 'Add':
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


def scale_table(m, cal_imgs, kmax=5, zpmode='fit', until=None, qmax=255):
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
            s = (hi - lo) / qmax
            sz[c] = (s, int(np.clip(np.rint(-lo / s), 0, qmax)))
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
    ps = tensor_stats(m, [sp[t] for t in qpoints if t in sp], cal_imgs) if any(t in sp for t in qpoints) else {}
    for t in qpoints:
        if t in sp:
            mx, mn = ps[sp[t]]
            pre[t] = (float(np.sort(mn)[k - 1]), float(np.sort(mx)[-k]))
    return table, dict(members={c: v for c, v in members.items()}, find=find, cls=cls, pre=pre)
