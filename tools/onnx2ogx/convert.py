#!/usr/bin/env python3
# Copyright (C) 2026 Thingino Project
# SPDX-License-Identifier: MIT
"""ONNX -> OGX (docs/ogx-format.md). Graph pass: Conv -> Sigmoid -> Mul(x, sig) fused into a SiLU
conv; Slice / Concat (channel axis) / AveragePool become copy-like ops whose tensors share ONE scale
(union-find class), so they are byte copies and need no rescale. Activations are u8, zero point 128
(the image: scale 1/255, zero point 0).

  convert.py model.onnx out.ogx --cal DIR [--eval DIR] [--scales FILE] [--until TENSOR] [--check N] [--strict]

--until: convert only what TENSOR needs, and make it the model output (unsupported ops are an error, listed
by name; the graph is not cut at the first one).
Checks (floats from onnxruntime):
  per layer : each conv fed the dequantized GOLDEN input of that layer vs its float conv + SiLU
              (catches converter bugs without compounding drift; want <= ~1.5 output LSB)
  end to end: the model output vs the float network (accuracy; drifts with depth)
Needs onnx, onnxruntime, numpy.
"""
import argparse
import numpy as np
import onnx
from onnx import numpy_helper, shape_inference
import onnxruntime as ort
import ogx
import silu_table as st
import quant

ZMIN = -8.0


class N:
    def __init__(self, kind, ins, out, **kw):
        self.kind, self.ins, self.out = kind, ins, out
        self.__dict__.update(kw)


WCLIP = False
DW = True            # depthwise convs stay depthwise (groups == oc, ic 1); False: densify to block-diagonal (old files)
PCT = 99.999          # activation scale from this percentile of the calibration activations (100 = max)


def amax(x):
    return float(np.percentile(x, PCT)) if PCT < 100 else float(x.max())


def wscale(W):
    """per-output-channel int8 weight scale: max-abs/127, or (WCLIP) the clip that minimises the
    channel's weight MSE over a few candidates (outlier-heavy channels, e.g. fused RepConvN)"""
    f = np.abs(W).reshape(W.shape[0], -1)
    sw = f.max(1) / 127
    if not WCLIP:
        return sw
    w = W.reshape(W.shape[0], -1)
    best, bs = np.full(len(sw), np.inf), sw.copy()
    for r in np.linspace(1.0, 0.25, 31):
        sc = sw * r
        q = np.clip(np.rint(w / sc[:, None]), -127, 127) * sc[:, None]
        mse = ((q - w) ** 2).sum(1)
        better = mse < best
        best, bs = np.where(better, mse, best), np.where(better, sc, bs)
    return bs


def densify(W, groups):
    """grouped conv weights [oc, ic/g, kh, kw] -> one dense conv [oc, ic, kh, kw] with a block-diagonal
    kernel (zeros elsewhere): exact in float, per-channel max-abs scales unchanged; costs g x the MACs
    on those layers but needs no new op (the NNA does dense or depthwise only)"""
    if groups == 1:
        return W
    oc, icg, kh, kw = W.shape
    D = np.zeros((oc, icg * groups, kh, kw), W.dtype)
    og = oc // groups
    for g in range(groups):
        D[g * og:(g + 1) * og, g * icg:(g + 1) * icg] = W[g * og:(g + 1) * og]
    return D


def bias_of(n, init):
    """a Conv's bias, zeros when it has none"""
    return init[n.input[2]] if len(n.input) > 2 else np.zeros(init[n.input[1]].shape[0], np.float32)


def attrs(n):
    return {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute}


SUPPORTED = ('Conv', 'Slice', 'Concat', 'Add', 'MaxPool', 'Resize', 'ConvTranspose', 'AveragePool')
# activations are supported when they fuse into the Conv that feeds them (quant.fusions):
#   Relu, Clip(0, t) = ReLU6, Sigmoid, SiLU = Sigmoid + Mul; BatchNormalization is folded by normalize()


def normalize(m):
    """Graph rewrite before anything else: fold an inference BatchNormalization into the Conv that feeds it (that
    Conv's only consumer, constant parameters). Returns `m` itself when
    nothing changes (so existing scale files keep their key); a BatchNormalization that cannot be folded stays
    and is refused by name."""
    if not any(n.op_type == 'BatchNormalization' for n in m.graph.node):
        return m
    m2 = onnx.ModelProto()
    m2.CopyFrom(m)
    ini = {i.name: i for i in m2.graph.initializer}
    arr = lambda t: numpy_helper.to_array(ini[t]).astype(np.float64)
    prod = {o: n for n in m2.graph.node for o in n.output}
    ncons = {}
    for n in m2.graph.node:
        for i in n.input:
            ncons[i] = ncons.get(i, 0) + 1
    outs = {o.name for o in m2.graph.output}
    for bn in [n for n in m2.graph.node if n.op_type == 'BatchNormalization']:
        c = prod.get(bn.input[0])
        if len(bn.output) != 1 or any(i not in ini for i in bn.input[1:5]) or c is None or c.op_type != 'Conv' or \
                c.input[1] not in ini or ncons[c.output[0]] != 1 or c.output[0] in outs:
            continue                                    # stays, and is refused by name
        g, be, mu, var = (arr(t) for t in bn.input[1:5])
        eps = next((onnx.helper.get_attribute_value(a) for a in bn.attribute if a.name == 'epsilon'), 1e-5)
        k = g / np.sqrt(var + eps)
        if len(c.input) < 3:                            # bias-less Conv: it gets one from the BN shift
            nm = (c.name or c.output[0]) + '_bn_bias'
            ini[nm] = numpy_helper.from_array(np.zeros(arr(c.input[1]).shape[0], np.float32), nm)
            m2.graph.initializer.append(ini[nm])
            c.input.append(nm)
        for nm, v in ((c.input[1], arr(c.input[1]) * k.reshape(-1, 1, 1, 1)), (c.input[2], (arr(c.input[2]) - mu) * k + be)):
            ini[nm].CopyFrom(numpy_helper.from_array(v.astype(np.float32), nm))
        c.output[0] = bn.output[0]
        m2.graph.node.remove(bn)
    return m2


def load_model(path):
    return normalize(onnx.load(path))


def check_ops(m, until=None):
    """Refuse a model the converter cannot take, BEFORE calibration: exit non-zero naming the first unsupported
    op in graph order (restricted to what `until` needs). Activations count as supported only where they fuse
    into their Conv."""
    prod = {o: n for n in m.graph.node for o in n.output}
    cons = {}
    for n in m.graph.node:
        for i in n.input:
            cons.setdefault(i, []).append(n)
    init_arr = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
    fused = set().union(*[f.ids for f in quant.fusions(m, prod, cons, init_arr).values()], set())
    need, stack = set(), list(until or [o.name for o in m.graph.output])
    while stack:
        t = stack.pop()
        if t in prod and id(prod[t]) not in need:
            need.add(id(prod[t]))
            stack += list(prod[t].input)
    for n in m.graph.node:
        if id(n) in need and n.op_type not in SUPPORTED and id(n) not in fused:
            why = {'Relu': 'only fused right after a Conv', 'Sigmoid': 'only fused right after a Conv (and not as a model output)',
                   'Mul': 'only as SiLU (x * Sigmoid(x)) right after a Conv', 'BatchNormalization': 'it does not follow a Conv it can fold into',
                   'Clip': 'only Clip(0, t) right after a Conv (ReLU6) is supported'}.get(n.op_type, 'no such op in the OGX op set')
            raise SystemExit(f"unsupported op {n.op_type} (node '{n.name or n.output[0]}'): {why}\n"
                             f"supported: {', '.join(SUPPORTED)}; fused into a Conv: Relu, Clip(0,t), Sigmoid, SiLU (Sigmoid+Mul); folded: BatchNormalization")


def build(m, until):
    quant.body_and_classes(m)
    decode_outs = quant.body_and_classes.decode_conv      # the float DFL decode conv: not ours
    shp_c = {v.name: v.type.tensor_type.shape.dim[1].dim_value
             for v in list(m.graph.value_info) + list(m.graph.input)}
    """fused node list in topological order, restricted to the ancestors of `until`"""
    init = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
    prod = {o: n for n in m.graph.node for o in n.output}
    cons = {}
    for n in m.graph.node:
        for i in n.input:
            cons.setdefault(i, []).append(n)
    nodes = []
    byconv = {id(f.conv): f for f in quant.body_and_classes.fus.values()}
    skip = set().union(*[f.ids - {id(f.conv)} for f in byconv.values()], set())     # nodes inside a fusion
    heads = quant.body_and_classes.heads
    for n in m.graph.node:
        a = attrs(n)
        if id(n) in skip:
            continue
        try:
            if n.op_type == 'Conv':
                f = byconv[id(n)]
                grp = a.get('group', 1)
                pd = a['pads']        # [top, left, bottom, right]: symmetric, or only bottom/right extra (TF SAME at stride 2)
                dense_ok = a['dilations'] == [1, 1] and pd[0] == pd[1] and pd[2] == pd[3] and pd[2] >= pd[0] and \
                    init[n.input[1]].shape[0] % grp == 0
                if f.kind == 'lin' and (n.output[0] in decode_outs or n.output[0] in heads):
                    if n.output[0] in decode_outs or not dense_ok:
                        nodes.append(N('unsupported', [n.input[0]], n.output[0], name=f'{n.name} (conv without SiLU: decode)'))
                    else:           # a raw head conv: float output (A_HEAD), grouped ones densified
                        nodes.append(N('head', [n.input[0]], n.output[0], w=densify(init[n.input[1]], grp),
                                       b=bias_of(n, init), s=a['strides'][0], p=a['pads'][0], px=a['pads'][2] - a['pads'][0], name=n.name))
                    continue
                if not (dense_ok and a['strides'][0] == a['strides'][1] and a['kernel_shape'][0] == a['kernel_shape'][1]):
                    nodes.append(N('unsupported', [n.input[0]], f.out, name=f'{n.name} (dilation/asym pad)'))
                    continue
                nodes.append(N('conv', [n.input[0]], f.out, pre=n.output[0], w=densify(init[n.input[1]], grp),
                               b=bias_of(n, init), s=a['strides'][0], p=a['pads'][0], px=a['pads'][2] - a['pads'][0], name=n.name, act=f.kind, t=f.t,
                               dw=DW and grp > 1 and init[n.input[1]].shape[1] == 1 and init[n.input[1]].shape[0] == grp))
            elif n.op_type == 'Slice':
                ax = init[n.input[3]].tolist()
                assert ax == [1], f'{n.name}: slice axis {ax}'
                assert len(n.input) < 5 or init[n.input[4]].tolist() == [1], 'slice steps'
                st0, en = int(init[n.input[1]][0]), int(init[n.input[2]][0])
                en = min(en, shp_c[n.input[0]])          # ends may be an INT64_MAX sentinel
                nodes.append(N('slice', [n.input[0]], n.output[0], c0=st0, c1=en, name=n.name))
            elif n.op_type == 'Concat':
                assert a['axis'] == 1 and len(n.input) <= 4, f'{n.name}: concat axis/arity'
                nodes.append(N('concat', list(n.input), n.output[0], name=n.name))
            elif n.op_type == 'Add':
                assert len(n.input) == 2 and n.input[0] not in init and n.input[1] not in init
                nodes.append(N('add', list(n.input), n.output[0], name=n.name))
            elif n.op_type == 'MaxPool':
                assert a['kernel_shape'][0] == a['kernel_shape'][1] and a['strides'][0] == a['strides'][1] and \
                    len(set(a['pads'])) == 1 and a.get('dilations', [1, 1]) == [1, 1] and a.get('ceil_mode', 0) == 0
                nodes.append(N('maxpool', [n.input[0]], n.output[0], k=a['kernel_shape'][0], s=a['strides'][0],
                               p=a['pads'][0], name=n.name))
            elif n.op_type == 'Resize':
                sc = init.get(n.input[2]) if len(n.input) > 2 else None
                assert a.get('mode') == b'nearest' and a.get('coordinate_transformation_mode') == b'asymmetric' and \
                    a.get('nearest_mode') == b'floor' and n.input[1] == '' and sc is not None and \
                    sc.tolist() == [1.0, 1.0, 2.0, 2.0] and len(n.input) == 3, f'{n.name}: only nearest x2'
                nodes.append(N('resize', [n.input[0]], n.output[0], name=n.name))
            elif n.op_type == 'ConvTranspose':      # all-ones 2x2 stride-2 depthwise, no bias = nearest x2
                w = init[n.input[1]]
                assert len(n.input) == 2 and (w == 1).all() and w.shape[1:] == (1, 2, 2) and a['strides'] == [2, 2] and \
                    a['group'] == w.shape[0] == shp_c[n.input[0]] and a['pads'] == [0, 0, 0, 0] and \
                    a['dilations'] == [1, 1] and a['output_padding'] == [0, 0], f'{n.name}: not a nearest x2'
                nodes.append(N('resize', [n.input[0]], n.output[0], name=n.name))
            elif n.op_type == 'AveragePool':
                assert a['pads'] == [0, 0, 0, 0] and a['kernel_shape'][0] == a['kernel_shape'][1] \
                    and a['strides'][0] == a['strides'][1], n.name
                nodes.append(N('avgpool', [n.input[0]], n.output[0], k=a['kernel_shape'][0], s=a['strides'][0], name=n.name))
            else:
                nodes.append(N('unsupported', list(n.input), n.output[0], name=f'{n.name} ({n.op_type})'))

        except (AssertionError, KeyError, IndexError) as e:
            nodes.append(N('unsupported', list(n.input), n.output[0], name=f'{n.name} ({n.op_type}: {e})'))
    if until:                       # keep ancestors of `until` (a tensor name or a list of them)
        until = [until] if isinstance(until, str) else list(until)
        need, stack = set(), list(until)
        by_out = {n.out: n for n in nodes}
        while stack:
            t = stack.pop()
            if t in by_out and t not in need:
                need.add(t)
                stack += by_out[t].ins
        assert all(u in need for u in until), f'{until}: not a produced tensor'
        nodes = [n for n in nodes if n.out in need]
    bad = [n.name for n in nodes if n.kind == 'unsupported']
    if bad:
        raise SystemExit('not supported yet: ' + ', '.join(bad[:5]) + (' ...' if len(bad) > 5 else ''))
    return nodes


def images(n, size, seed):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        base = rng.integers(0, 256, (size // 16, size // 16, 3)).astype(np.float32)
        img = np.kron(base, np.ones((16, 16, 1), np.float32))            # blocks: sharp edges
        img = 0.7 * img + 0.3 * rng.integers(0, 256, img.shape)           # + noise
        out.append(np.clip(np.rint(img), 0, 255).astype(np.uint8))
    return out


def real_images(path, size):
    """(calibration, check) lists of size x size RGB uint8 arrays from the images in `path`.
    Calibration: each image letterboxed + its mirror. Check: two different crops per image.
    Both come from the same few sources, so they are NOT independent sets."""
    import glob
    from PIL import Image
    cal, chk = [], []
    for f in sorted(glob.glob(path + '/*')):
        try:
            im = Image.open(f).convert('RGB')
        except OSError:
            continue
        w, h = im.size
        box = Image.new('RGB', (max(w, h),) * 2, (114, 114, 114))
        box.paste(im, ((max(w, h) - w) // 2, (max(w, h) - h) // 2))
        a = np.asarray(box.resize((size, size), Image.BILINEAR))
        cal += [a, a[:, ::-1].copy()]
        for dx, dy in ((0, 0), (1, 1)):                   # a 3/4 crop from each side, resized
            c = int(min(w, h) * .75)
            x0, y0 = dx * (w - c), dy * (h - c)
            chk.append(np.asarray(im.crop((x0, y0, x0 + c, y0 + c)).resize((size, size), Image.BILINEAR)))
    assert cal, f'no images in {path}'
    return cal, chk


def float_run(m, names, imgs):
    """float network on RGB images: {tensor name: [N,C,H,W]}"""
    mm = onnx.ModelProto()
    mm.CopyFrom(m)
    del mm.graph.output[:]
    for nme in names:
        mm.graph.output.append(onnx.ValueInfoProto(name=nme))
    sess = ort.InferenceSession(mm.SerializeToString())
    runs = [sess.run(names, {m.graph.input[0].name: (i.astype(np.float32) / 255).transpose(2, 0, 1)[None]})
            for i in imgs]                      # the model's batch is fixed at 1
    return {n: np.concatenate([r[j] for r in runs]) for j, n in enumerate(names)}


QREPORT = []
I16REPORT = []


def convert(path, until, size, scales, act='pwl', qmax=255, i16_budget=False):
    """ONNX -> OGX. Scales/zero points come from quant.scale_table over the WHOLE network body (the
    same table evalsim.py uses), whatever the cut."""
    QREPORT.clear()
    I16REPORT.clear()
    m = shape_inference.infer_shapes(load_model(path))
    nodes = build(m, until)
    img = m.graph.input[0].name
    shp = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
           for v in list(m.graph.value_info) + list(m.graph.input) + list(m.graph.output)}
    table, info = dict(scales[0]), scales[1]
    table[img] = (1 / 255, 0)
    model = ogx.Model()
    model.qmax = qmax
    idx, lutcache = {}, {}
    vrange = {img: (0, 255)}
    head_outs = {n.out for n in nodes if n.kind == 'head'}
    made = {n.out for n in nodes}
    model_outs = (until if isinstance(until, list) else [until]) if until else \
        ([x.name for x in m.graph.output if x.name in made] or [nodes[-1].out])

    def tens(name, flags=0):
        if name in idx:
            return idx[name]
        d = shp[name]                                   # NCHW -> NHWC
        if name in head_outs:                           # a head's raw output: float32, no scale
            model.tensors.append(ogx.Tensor(name[-31:], [d[0], d[2], d[3], d[1]], ogx.F32, flags, 1.0, 0))
        else:
            sc, zp = table[name]
            model.tensors.append(ogx.Tensor(name[-31:], [d[0], d[2], d[3], d[1]], ogx.U8, flags, sc, zp))
        idx[name] = len(model.tensors) - 1
        return idx[name]
    tens(img, 1)
    for n in nodes:
        ii = [tens(i) for i in n.ins]
        o = tens(n.out, 2 if n.out in model_outs else 0)
        if n.kind == 'conv':
            W, bias = n.w, n.b
            oc, ic, kh, kw = W.shape
            s_in, zp_in = table[n.ins[0]]
            s_out, zp_out = table[n.out]
            sw = wscale(W)
            x_lo, x_hi = vrange.get(n.ins[0], (0, 255))
            x_span = x_hi - x_lo
            if n.act in ('relu', 'lin'):
                # QSUM: integer T per channel with 4 s_acc / T = s_out / ... : pick T = floor(4 s_out / (s_in sw)), widen sw to match
                T = np.maximum(np.floor(4 * s_out / (s_in * sw)), 1).astype(np.int64)
                # a dense 3x3 needs the budget per kernel row only: the T31 kernel keeps one 16-bit sum per
                # row and widens it to int32 before the next (conv_mxu2.c, nseg 3)
                k3rows = (not n.dw) and kh == 3 and kw == 3
                if i16_budget and x_span <= 127:
                    w_budget = 65535 // max(x_span, 1)
                    for ch in range(oc):
                        while T[ch] > 1:
                            sw_c = 4.0 * s_out / (s_in * T[ch])
                            wq_c = np.clip(np.rint(W[ch] / sw_c), -127, 127).astype(np.int64)
                            s_abs = int(np.abs(wq_c).sum((0, 2)).max()) if k3rows else int(np.abs(wq_c).sum())
                            if s_abs <= w_budget:
                                break
                            need = max(1, int(np.floor(T[ch] * w_budget / s_abs)))
                            T[ch] = min(T[ch] - 1, need)
                sw = 4 * s_out / (s_in * T)
                n.sw_used = sw          # check() compares against the weights the blob really has
                wq = np.clip(np.rint(W / sw[:, None, None, None]), -127, 127).astype(np.int8)
                s_acc = s_in * sw
                wsum = wq.astype(np.int64).reshape(oc, -1).sum(1)
                # code c = floor((4 (S - zp_in wsum) + T (bias / s_out + zp_out + 1/2)) / T); the NNA gives floor((4 S + B) / T) + 128
                B = np.rint(T * (bias / s_out + zp_out + 0.5 - 128)).astype(np.int64) - 4 * zp_in * wsum
                assert (4 * 255 * np.abs(wq.astype(np.int64)).reshape(oc, -1).sum(1) + np.abs(B)).max() < 2 ** 31, f'{n.name}: 4 S + B can overflow int32'
                post = np.arange(256)
                if n.act == 'relu':
                    post = np.maximum(post, zp_out)
                    if n.t is not None:
                        post = np.minimum(post, int(np.rint(zp_out + n.t / s_out)))
                if qmax < 255:
                    post = np.minimum(post, qmax)
                post = None if (post == np.arange(256)).all() else post.astype(np.uint8)
                vrange[n.out] = (int(post[0]), int(post[255])) if post is not None else (0, 255)
                if i16_budget:
                    _, oh_w = shp[n.out][2], shp[n.out][3]
                    macs = int(oh_w * shp[n.out][2] * oc * (ic // (oc if n.dw else 1)) * kh * kw)
                    wabs = np.abs(wq.astype(np.int64))
                    max_sabs = int(wabs.sum((1, 3)).max()) if k3rows else int(wabs.reshape(oc, -1).sum(1).max())
                    fits_i16 = (not k3rows or (ic % 16 == 0 and oc % 32 == 0)) and (x_hi <= 127) and (x_span * max_sabs <= 65535)
                    I16REPORT.append((n.name, macs, fits_i16, x_hi, x_span * max_sabs))
                QREPORT.append((n.name, int(T.min()), int(T.max()), zp_out, post is not None))
                if n.dw:
                    wo, ic_, grp_ = wq[np.arange(oc), np.arange(oc)].transpose(1, 2, 0).reshape(-1), 1, oc
                else:
                    wo, ic_, grp_ = wq.transpose(2, 3, 0, 1).reshape(-1), ic, 1
                model.ops.append(ogx.Op(act=ogx.A_QSUM, inp=ii, out=[o], kh=kh, kw=kw, stride=n.s, pad=n.p, attr=[n.px, 0, 0, 0],
                                        padval=zp_in, oc=oc, ic=ic_, groups=grp_, w=wo,
                                        B=B.astype('<i4'), Fl=T.astype('<i4'), table=post))
                continue
            wq = np.clip(np.rint(W / sw[:, None, None, None]), -127, 127).astype(np.int8)
            s_acc = s_in * sw
            wsum = wq.astype(np.int64).reshape(oc, -1).sum(1)
            zmin = ZMIN
            if n.act == 'sigmoid':    # plain Sigmoid: 32-segment fit over [ZMIN, -ZMIN] (saturates outside, error < 4e-4)
                # the domain where the output code is not saturated (data-free, like ReLU's): below zmin the table holds
                # code zp (sigmoid(zmin) < half a code), above zmax code 255, so out-of-calibration inputs stay exact
                lg = lambda q: np.log(q / (1.0 - q))
                zmin = max(ZMIN, lg(0.5 * s_out)) if zp_out == 0 else ZMIN
                qhi = (255 - zp_out - 0.5) * s_out
                zmax = min(-ZMIN, lg(qhi)) if qhi < 1.0 else -ZMIN
                assert zmax > zmin, f'{n.name}: empty sigmoid range'
                dy, y = st.act_table(lambda z: 1.0 / (1.0 + np.exp(-z)), zmin, zmax, s_out, zp_out)
                tab, a_ = st.pack_table(dy, y), ogx.A_SILU
            elif act == 'lut':      # exact SiLU through nna_requant_lut (act 5): 32 KB per scale class
                if (s_out, zp_out) not in lutcache:
                    lutcache[(s_out, zp_out)] = st.silu_lut(ZMIN, s_out, zp_out)
                tab, zmax = lutcache[(s_out, zp_out)]
                a_ = ogx.A_SILU_LUT
            else:                   # venus's 32-segment table (act 3, the fast vector requant), least-squares fitted
                dy, y, zmax = st.silu_table(ZMIN, 0.0, s_out, zp_out, fit=True)
                tab, a_ = st.pack_table(dy, y), ogx.A_SILU
            # S sums int8 w * RAW u8 codes: real = s_acc (S - zp_in * sum w) + bias
            B = np.rint((bias - zmin) / s_acc).astype(np.int64) - zp_in * wsum
            _, Fl = st.requant_params(s_acc, zmin, zmax)
            if n.dw:                # depthwise: only the diagonal of the dense block, [ky][kx][oc]
                wo, ic_, grp_ = wq[np.arange(oc), np.arange(oc)].transpose(1, 2, 0).reshape(-1), 1, oc
            else:
                wo, ic_, grp_ = wq.transpose(2, 3, 0, 1).reshape(-1), ic, 1
            vrange[n.out] = (0, qmax)
            model.ops.append(ogx.Op(act=a_, inp=ii, out=[o], kh=kh, kw=kw, stride=n.s, pad=n.p, attr=[n.px, 0, 0, 0],
                                    padval=zp_in, oc=oc, ic=ic_, groups=grp_, w=wo,
                                    B=B.astype('<i4'), Fl=Fl.astype('<f4'), table=tab))
        elif n.kind == 'head':
            W, bias = n.w, n.b
            oc, ic, kh, kw = W.shape
            s_in, zp_in = table[n.ins[0]]
            sw = wscale(W)
            wq = np.clip(np.rint(W / sw[:, None, None, None]), -127, 127).astype(np.int8)
            s_acc = s_in * sw
            wsum = wq.astype(np.int64).reshape(oc, -1).sum(1)
            # out = f32(S + B) * Fl with real = s_acc (S - zp_in sum w) + bias; B carries the bias and the zero point
            B = np.rint(bias / s_acc).astype(np.int64) - zp_in * wsum
            smax = 255 * np.abs(wq.astype(np.int64)).reshape(oc, -1).sum(1)
            assert (smax + np.abs(B)).max() < 2 ** 31, f'{n.name}: S + B can overflow int32'
            model.ops.append(ogx.Op(act=ogx.A_HEAD, inp=ii, out=[o], kh=kh, kw=kw, stride=n.s, pad=n.p, attr=[n.px, 0, 0, 0],
                                    padval=zp_in, oc=oc, ic=ic, w=wq.transpose(2, 3, 0, 1).reshape(-1),
                                    B=B.astype('<i4'), Fl=s_acc.astype('<f4')))
        elif n.kind == 'add':
            # the NNA's QSUM add: q = clip(floor((64 (wA a + wB b) + B) / T) + 128), integer wA, wB <= 255
            (sa, za), (sb, zb), (so, zo) = table[n.ins[0]], table[n.ins[1]], table[n.out]
            wa, wb = (int(np.rint(255 * x / max(sa, sb))) for x in (sa, sb))
            T = int(np.rint(64 * 255 * so / max(sa, sb)))
            B = T * (zo - 128) + T // 2 - 64 * (wa * za + wb * zb)
            alo, ahi = vrange.get(n.ins[0], (0, 255))
            blo, bhi = vrange.get(n.ins[1], (0, 255))
            ylo = int(np.clip((64 * (wa * alo + wb * blo) + B) // T + 128, 0, 255))
            yhi = int(np.clip((64 * (wa * ahi + wb * bhi) + B) // T + 128, 0, 255))
            vrange[n.out] = (ylo, yhi)
            model.ops.append(ogx.Op(type=ogx.T_ADD, inp=ii, out=[o], attr=[wa, wb, B, T]))
        elif n.kind == 'slice':
            vrange[n.out] = vrange.get(n.ins[0], (0, 255))
            model.ops.append(ogx.Op(type=ogx.T_SLICE, inp=ii, out=[o], attr=[n.c0, n.c1 - n.c0, 0, 0]))
        elif n.kind == 'concat':
            vrange[n.out] = (min(vrange.get(i, (0, 255))[0] for i in n.ins), max(vrange.get(i, (0, 255))[1] for i in n.ins))
            model.ops.append(ogx.Op(type=ogx.T_CONCAT, inp=ii, out=[o]))
        elif n.kind == 'avgpool':
            vrange[n.out] = vrange.get(n.ins[0], (0, 255))
            model.ops.append(ogx.Op(type=ogx.T_AVGPOOL, inp=ii, out=[o], kh=n.k, kw=n.k, stride=n.s))
        elif n.kind == 'maxpool':
            vrange[n.out] = vrange.get(n.ins[0], (0, 255))
            model.ops.append(ogx.Op(type=ogx.T_MAXPOOL, inp=ii, out=[o], kh=n.k, kw=n.k, stride=n.s, pad=n.p))
        elif n.kind == 'resize':
            vrange[n.out] = vrange.get(n.ins[0], (0, 255))
            model.ops.append(ogx.Op(type=ogx.T_RESIZE, inp=ii, out=[o], attr=[2, 0, 0, 0]))
    model.classes = {c: [(h, t) for h, t in v if t in idx] for c, v in info.get('members', {}).items()}
    model.classes = {c: v for c, v in model.classes.items() if v}
    model.cls_hi = {c: info['cls'][c][0] for c in model.classes if c in info.get('cls', {})}
    model.table = table
    return model, nodes, idx, m


def fconv_silu(x, W, b, s, p, act='silu', t=None, px=0):
    """float conv (x [H][W][C], W [oc][ic][kh][kw]) + its activation: 'silu', 'relu' (ceiling t) or 'lin' (the raw conv);
    True / False are the old spellings of 'silu' / 'lin'"""
    act = {True: 'silu', False: 'lin'}.get(act, act)
    H, Wd, C = x.shape
    oc, ic, kh, kw = W.shape
    xp = np.zeros((H + 2 * p + px, Wd + 2 * p + px, C))
    xp[p:p + H, p:p + Wd] = x
    OH, OW = (H + 2 * p + px - kh) // s + 1, (Wd + 2 * p + px - kw) // s + 1
    z = np.tile(b.astype(np.float64), (OH, OW, 1))
    for ky in range(kh):
        for kx in range(kw):
            z += np.einsum('hwc,oc->hwo', xp[ky:ky + s * OH:s, kx:kx + s * OW:s], W[:, :, ky, kx].astype(np.float64))
    if act == 'relu':
        z = np.maximum(z, 0.0)
        return z if t is None else np.minimum(z, t)
    if act == 'sigmoid':
        return 1 / (1 + np.exp(-z))
    return z / (1 + np.exp(-z)) if act == 'silu' else z


def check(model, nodes, idx, m, size, n, strict=False, test_imgs=None):
    """per layer: golden vs float with the SAME quantized weights, float clamped to the tensor's
    representable range (clipped values counted apart); copy ops vs their integer definitions"""
    imgs = test_imgs if test_imgs else images(n, size, 99)
    ref = float_run(m, [x.out for x in nodes], imgs)
    worst = {'conv': (0, ''), 'add': (0, '')}
    wq_err, e2e, nclip, bad_copy = [], 0, 0, 0
    sq, cs = [], []
    head_worst, head_excess, head_sq = 0.0, -1.0, []
    for i, img in enumerate(imgs):
        v = ogx.run(model, {0: img})
        T = lambda name: model.tensors[idx[name]]
        deq = lambda name: (v[idx[name]].astype(np.float64) - T(name).zp) * T(name).scale
        for nd in nodes:
            t = T(nd.out)
            if nd.kind == 'head':       # float output: vs a float conv with the same quantized weights, in units of s_acc
                W = nd.w
                sw = wscale(W)
                Wd = np.clip(np.rint(W / sw[:, None, None, None]), -127, 127) * sw[:, None, None, None]
                x = deq(nd.ins[0])
                yw = fconv_silu(x, Wd, nd.b, nd.s, nd.p, act='lin', px=nd.px)
                s_acc = T(nd.ins[0]).scale * sw
                e = np.abs(v[idx[nd.out]].astype(np.float64) - yw) / s_acc
                head_worst = max(head_worst, float(e.max()))
                # the golden is float32: f32(S + B) and the f32 multiply by Fl each round by up to
                # 2^-24 relative, so allow 0.5 (bias rounding) + 2^-22 |y / s_acc| per element
                head_excess = max(head_excess, float((e - 0.5 - 2.0 ** -22 * np.abs(yw) / s_acc).max()))
                f = ref[nd.out][i].transpose(1, 2, 0)
                head_sq.append(10 * np.log10((f ** 2).sum() / max(((f - v[idx[nd.out]]) ** 2).sum(), 1e-12)))
                continue
            lo, hi = (0 - t.zp) * t.scale, (getattr(model, 'qmax', 255) - t.zp) * t.scale
            if nd.kind in ('conv', 'add'):
                if nd.kind == 'conv':
                    W = nd.w
                    sw = getattr(nd, 'sw_used', None)
                    sw = wscale(W) if sw is None else sw
                    Wd = np.clip(np.rint(W / sw[:, None, None, None]), -127, 127) * sw[:, None, None, None]
                    x = deq(nd.ins[0])
                    yw = fconv_silu(x, Wd, nd.b, nd.s, nd.p, nd.act, nd.t, nd.px)       # float, weights as quantized
                    wq_err.append((np.abs(yw - fconv_silu(x, W, nd.b, nd.s, nd.p, nd.act, nd.t, nd.px)).max() / t.scale, nd.name))
                else:
                    yw = deq(nd.ins[0]) + deq(nd.ins[1])
                clipped = (yw < lo - t.scale / 2) | (yw > hi + t.scale / 2)
                nclip += int(clipped.sum())
                e = (np.abs(deq(nd.out) - np.clip(yw, lo, hi)) / t.scale)[~clipped]
                if e.max() > worst[nd.kind][0]:
                    worst[nd.kind] = (float(e.max()), nd.name)
            else:                                       # copy ops: exactly their integer definition
                src = [v[idx[k]] for k in nd.ins]
                if nd.kind == 'maxpool':
                    x = src[0]
                    H, W, _ = x.shape
                    want = np.empty_like(x)
                    for oy in range(H):
                        for ox in range(W):
                            want[oy, ox] = x[max(0, oy - nd.p):oy + nd.p + 1, max(0, ox - nd.p):ox + nd.p + 1].max(axis=(0, 1))
                elif nd.kind == 'resize':
                    want = np.repeat(np.repeat(src[0], 2, axis=0), 2, axis=1)
                elif nd.kind == 'slice':
                    want = src[0][:, :, nd.c0:nd.c1]
                elif nd.kind == 'concat':
                    want = np.concatenate(src, axis=2)
                else:
                    x = src[0].astype(np.int64); k, s_ = nd.k, nd.s
                    OH, OW = (x.shape[0] - k) // s_ + 1, (x.shape[1] - k) // s_ + 1
                    acc = sum(x[a:a + s_ * OH:s_, b:b + s_ * OW:s_] for a in range(k) for b in range(k))
                    want = (acc + k * k // 2) // (k * k)
                bad_copy += int((v[idx[nd.out]] != want).sum())
            e2e = max(e2e, (np.abs(deq(nd.out) - ref[nd.out][i].transpose(1, 2, 0)) / t.scale).max())
            if nd.out == nodes[-1].out:
                f, q = ref[nd.out][i].transpose(1, 2, 0).ravel(), deq(nd.out).ravel()
                sq.append(10 * np.log10((f ** 2).sum() / ((f - q) ** 2).sum()))
                cs.append(float(f @ q / np.sqrt((f @ f) * (q @ q))))
    wq_err.sort(reverse=True)
    print(f'per-layer vs float with the SAME quantized weights, float clamped to the code range '
          f'({nclip} clipped values excluded):')
    print(f'   worst conv {worst["conv"][0]:.2f} LSB ({worst["conv"][1]}), worst add {worst["add"][0]:.2f} LSB '
          f'({worst["add"][1]}); copy ops differing from their integer definition: {bad_copy}')
    if head_sq:
        print(f'head convs (float output): worst |golden - float conv with the same quantized weights| = {head_worst:.3f} s_acc '
              f'(bias rounding <= 0.5 plus float32 rounding: excess over that bound {head_excess:.4f}); head output SQNR vs float, worst {min(head_sq):.1f} dB')
    print('int8 weight quantization alone (accuracy track), worst 3: ' +
          ', '.join(f'{e:.1f} {"/".join(nme.split("/")[-3:-1]) or nme}' for e, nme in wq_err[:3]) + ' LSB')
    if sq:
        print(f'model output vs float: SQNR {min(sq):.1f} dB, cosine {min(cs):.5f} (worst over images)')
    print(f'end to end, worst over tensors: {e2e:.2f} LSB (accuracy; drifts with depth)')
    shared = [(c, ms) for c, ms in model.classes.items() if len(ms) > 1 and c in model.cls_hi]
    qmax = getattr(model, 'qmax', 255)
    print(f'scale classes with >1 producer: {len(shared)}; worst effective positive bits of a member '
          f'(log2(({qmax} - zp) * member_hi / class_hi)):')
    rows = sorted(((np.log2(max(1.0, (qmax - model.table[nme][1]) * y / max(model.cls_hi[c], 1e-9))), nme)
                   for c, ms in shared for y, nme in ms))
    for bits, nme in rows[:4]:
        print(f'   {bits:4.1f} bits  {nme}')
    if strict:
        if any(n.kind in ('slice', 'concat', 'avgpool', 'maxpool', 'resize') for n in nodes):
            assert shared, 'the cut has copy ops but the class report is empty (scale file without class data?)'
        assert head_excess <= 0.01, f'head float output off by {head_worst} s_acc ({head_excess} over the bias + float32 bound)'
        assert worst['conv'][0] <= 1.05 and worst['add'][0] <= 1.0 and bad_copy == 0, 'per-layer assertions failed'
    return worst['conv'][0]


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('onnx'), ap.add_argument('out')
    ap.add_argument('--until', nargs='+', help='convert only what these tensors need, each a model output (scales are still from the whole body)')
    ap.add_argument('--cal', nargs='+', required=True, help='dirs of *.jpg: calibration images')
    ap.add_argument('--eval', nargs='+', help='dirs of *.jpg: images for the per-layer checks (needed unless --check 0)')
    ap.add_argument('--scales', help='scale table file: read if present, else calibrated and written (shared with evalsim.py)')
    ap.add_argument('--kmax', type=int, default=5, help='class hi = k-th largest per-image max (quant.py)')
    ap.add_argument('--zp', default='fit', choices=['fit', '128'])
    ap.add_argument('--act', default='pwl', choices=['pwl', 'lut'], help='pwl: fitted 32-segment table (fast vector requant); lut: exact 32 KB LUT')
    ap.add_argument('--check', type=int, default=3, help='images for the per-layer check (0: skip)')
    ap.add_argument('--strict', action='store_true')
    ap.add_argument('--wclip', action='store_true', help='MSE-optimal per-channel weight clipping')
    ap.add_argument('--no-dw', action='store_true', help='densify depthwise convs to block-diagonal (the old behaviour)')
    ap.add_argument('--target', default='default', choices=['default', 't31'],
                    help='default: universal 8-bit; t31: 6-bit activations + per-channel int16 weight budget')
    ap.add_argument('--abits', type=int, help='activation bitwidth (default: 6 for --target t31, 8 otherwise)')
    a = ap.parse_args()
    if a.check and not a.eval:
        ap.error('--eval is needed for the per-layer check (or pass --check 0)')
    WCLIP = a.wclip
    DW = not a.no_dw
    abits = a.abits if a.abits is not None else (6 if a.target == 't31' else 8)
    qmax = (1 << abits) - 1
    m0 = load_model(a.onnx)
    check_ops(m0, a.until)
    quant.set_input(m0)
    scales = quant.get_scales(m0, a.cal, a.kmax, a.zp, a.scales, qmax=qmax)
    mdl, nodes, idx, m = convert(a.onnx, a.until, quant.SIZE, scales, a.act, qmax=qmax, i16_budget=(a.target == 't31'))
    ogx.write(mdl, a.out)
    if QREPORT:
        print(f'qsum: {len(QREPORT)} convs, T min {min(r[1] for r in QREPORT)} max {max(r[2] for r in QREPORT)}, '
              f'zp_out != 0: {sum(r[3] != 0 for r in QREPORT)}, post tables: {sum(r[4] for r in QREPORT)}')
    if I16REPORT:
        tot_macs = sum(r[1] for r in I16REPORT)
        fit_convs = sum(1 for r in I16REPORT if r[2])
        fit_macs = sum(r[1] for r in I16REPORT if r[2])
        print(f'i16_budget ({abits}-bit, qmax {qmax}): {fit_convs}/{len(I16REPORT)} qsum convs fit int16 '
              f'({100.0 * fit_macs / max(tot_macs, 1):.1f}% of qsum MACs)')
    print(f'{a.out}: {len(mdl.ops)} ops, {len(mdl.tensors)} tensors; kmax {a.kmax}, zp {a.zp}, act {a.act}, abits {abits}')
    if a.check:
        ev = quant.load_dir(a.eval)[:a.check]
        check(mdl, nodes, idx, m, quant.SIZE, a.check, a.strict, ev)
