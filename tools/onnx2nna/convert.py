#!/usr/bin/env python3
# Copyright (C) 2026 Thingino Project
# SPDX-License-Identifier: MIT
"""ONNX -> OGX (docs/ogx-format.md). Graph pass: Conv -> Sigmoid -> Mul(x, sig) fused into a SiLU
conv; Slice / Concat (channel axis) / AveragePool become copy-like ops whose tensors share ONE scale
(union-find class), so they are byte copies and need no rescale. Activations are u8, zero point 128
(the image: scale 1/255, zero point 0).

  convert.py model.onnx out.ogx [--until TENSOR] [--size 320] [--calib 8] [--check 4]

--until: convert only what TENSOR needs, and make it the model output (default: --layers-like cut
at the first unsupported op is NOT done: unsupported ops are an error, listed by name).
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

ZMIN = -8.0


class N:
    def __init__(self, kind, ins, out, **kw):
        self.kind, self.ins, self.out = kind, ins, out
        self.__dict__.update(kw)


def attrs(n):
    return {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute}


def build(m, until):
    """fused node list in topological order, restricted to the ancestors of `until`"""
    init = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
    prod = {o: n for n in m.graph.node for o in n.output}
    cons = {}
    for n in m.graph.node:
        for i in n.input:
            cons.setdefault(i, []).append(n)
    nodes, fused = [], set()
    for n in m.graph.node:
        a = attrs(n)
        try:
            if n.op_type == 'Conv':
                sg = [c for c in cons[n.output[0]] if c.op_type == 'Sigmoid']
                mu = [c for c in cons[n.output[0]] if c.op_type == 'Mul']
                if not (len(sg) == 1 and len(mu) == 1 and len(cons[n.output[0]]) == 2 and
                        set(mu[0].input) == {n.output[0], sg[0].output[0]}):
                    nodes.append(N('unsupported', [n.input[0]], n.output[0], name=f'{n.name} (conv without SiLU: head)'))
                    continue
                if not (a.get('group', 1) == 1 and a['dilations'] == [1, 1] and len(set(a['pads'])) == 1 and
                        a['strides'][0] == a['strides'][1] and a['kernel_shape'][0] == a['kernel_shape'][1]):
                    nodes.append(N('unsupported', [n.input[0]], mu[0].output[0], name=f'{n.name} (group/dilation/asym)'))
                    fused |= {sg[0].output[0], mu[0].output[0], n.output[0]}
                    continue
                nodes.append(N('conv', [n.input[0]], mu[0].output[0], pre=n.output[0], w=init[n.input[1]],
                               b=init[n.input[2]], s=a['strides'][0], p=a['pads'][0], name=n.name))
                fused |= {sg[0].output[0], mu[0].output[0], n.output[0]}
            elif n.op_type in ('Sigmoid', 'Mul') and n.output[0] in fused:
                continue
            elif n.op_type == 'Slice':
                ax = init[n.input[3]].tolist()
                assert ax == [1], f'{n.name}: slice axis {ax}'
                st0, en = int(init[n.input[1]][0]), int(init[n.input[2]][0])
                nodes.append(N('slice', [n.input[0]], n.output[0], c0=st0, c1=en, name=n.name))
            elif n.op_type == 'Concat':
                assert a['axis'] == 1 and len(n.input) <= 4, f'{n.name}: concat axis/arity'
                nodes.append(N('concat', list(n.input), n.output[0], name=n.name))
            elif n.op_type == 'Add':
                assert len(n.input) == 2 and n.input[0] not in init and n.input[1] not in init
                nodes.append(N('add', list(n.input), n.output[0], name=n.name))
            elif n.op_type == 'AveragePool':
                assert a['pads'] == [0, 0, 0, 0] and a['kernel_shape'][0] == a['kernel_shape'][1] \
                    and a['strides'][0] == a['strides'][1], n.name
                nodes.append(N('avgpool', [n.input[0]], n.output[0], k=a['kernel_shape'][0], s=a['strides'][0], name=n.name))
            else:
                nodes.append(N('unsupported', list(n.input), n.output[0], name=f'{n.name} ({n.op_type})'))

        except (AssertionError, KeyError, IndexError) as e:
            nodes.append(N('unsupported', list(n.input), n.output[0], name=f'{n.name} ({n.op_type}: {e})'))
    if until:                       # keep ancestors of `until`
        need, stack = set(), [until]
        by_out = {n.out: n for n in nodes}
        while stack:
            t = stack.pop()
            if t in by_out and t not in need:
                need.add(t)
                stack += by_out[t].ins
        assert until in need, f'{until}: not a produced tensor'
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


def convert(path, until, size, ncalib):
    m = shape_inference.infer_shapes(onnx.load(path))
    nodes = build(m, until)
    img = m.graph.input[0].name
    shp = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
           for v in list(m.graph.value_info) + list(m.graph.input) + list(m.graph.output)}
    # scale classes: copy-like ops share one scale
    par = {}

    def find(t):
        par.setdefault(t, t)
        while par[t] != t:
            par[t] = par[par[t]]
            t = par[t]
        return t
    for n in nodes:
        if n.kind in ('slice', 'concat', 'avgpool'):
            for i in n.ins:
                par[find(i)] = find(n.out)
    # calibrate: ymax per class from every SiLU conv output; zmax from each pre-activation
    need = [n.pre for n in nodes if n.kind == 'conv'] + [n.out for n in nodes if n.kind in ('conv', 'add')]
    cal = float_run(m, need, images(ncalib, size, 1))
    ymax = {}
    for n in nodes:
        if n.kind in ('conv', 'add'):
            c = find(n.out)
            ymax[c] = max(ymax.get(c, 0), float(cal[n.out].max()))
    scale = {t: ymax[find(t)] / 127 for t in {x for n in nodes for x in n.ins + [n.out]} if t != img}
    scale[img] = 1 / 255
    model = ogx.Model()
    idx = {}

    def tens(name, flags=0):
        if name in idx:
            return idx[name]
        d = shp[name]                                   # NCHW -> NHWC
        zp = 0 if name == img else 128
        model.tensors.append(ogx.Tensor(name[-31:], [d[0], d[2], d[3], d[1]], ogx.U8, flags, scale[name], zp))
        idx[name] = len(model.tensors) - 1
        return idx[name]
    tens(img, 1)
    for n in nodes:
        ii = [tens(i) for i in n.ins]
        o = tens(n.out, 2 if n.out == (until or nodes[-1].out) else 0)
        if n.kind == 'conv':
            W, bias = n.w, n.b
            oc, ic, kh, kw = W.shape
            s_in, zp_in = scale[n.ins[0]], 0 if n.ins[0] == img else 128
            sw = np.abs(W).reshape(oc, -1).max(1) / 127
            wq = np.clip(np.rint(W / sw[:, None, None, None]), -127, 127).astype(np.int8)
            s_acc = s_in * sw
            dy, y, zmax = st.silu_table(ZMIN, float(cal[n.pre].max()), scale[n.out])
            wsum = wq.astype(np.int64).reshape(oc, -1).sum(1)
            B = np.rint((bias - ZMIN) / s_acc).astype(np.int64) - zp_in * wsum
            _, Fl = st.requant_params(s_acc, ZMIN, zmax)
            model.ops.append(ogx.Op(act=ogx.A_SILU, inp=ii, out=[o], kh=kh, kw=kw, stride=n.s, pad=n.p,
                                    padval=zp_in, oc=oc, ic=ic, w=wq.transpose(2, 3, 0, 1).reshape(-1),
                                    B=B.astype('<i4'), Fl=Fl.astype('<f4'), table=st.pack_table(dy, y)))
        elif n.kind == 'add':
            # the NNA's QSUM add: out = clip(floor((64 (wA a + wB b) + B) / T) + 128), integer wA, wB <= 255
            sa, sb, so = scale[n.ins[0]], scale[n.ins[1]], scale[n.out]
            wa, wb = (int(np.rint(255 * x / max(sa, sb))) for x in (sa, sb))
            T = int(np.rint(64 * 255 * so / max(sa, sb)))
            B = T // 2 - 8192 * (wa + wb)
            model.ops.append(ogx.Op(type=ogx.T_ADD, inp=ii, out=[o], attr=[wa, wb, B, T]))
        elif n.kind == 'slice':
            model.ops.append(ogx.Op(type=ogx.T_SLICE, inp=ii, out=[o], attr=[n.c0, n.c1 - n.c0, 0, 0]))
        elif n.kind == 'concat':
            model.ops.append(ogx.Op(type=ogx.T_CONCAT, inp=ii, out=[o]))
        elif n.kind == 'avgpool':
            model.ops.append(ogx.Op(type=ogx.T_AVGPOOL, inp=ii, out=[o], kh=n.k, kw=n.k, stride=n.s))
    return model, nodes, idx, m


def fconv_silu(x, W, b, s, p):
    """float conv (x [H][W][C], W [oc][ic][kh][kw]) + SiLU"""
    H, Wd, C = x.shape
    oc, ic, kh, kw = W.shape
    xp = np.zeros((H + 2 * p, Wd + 2 * p, C))
    xp[p:p + H, p:p + Wd] = x
    OH, OW = (H + 2 * p - kh) // s + 1, (Wd + 2 * p - kw) // s + 1
    z = np.tile(b.astype(np.float64), (OH, OW, 1))
    for ky in range(kh):
        for kx in range(kw):
            z += np.einsum('hwc,oc->hwo', xp[ky:ky + s * OH:s, kx:kx + s * OW:s], W[:, :, ky, kx].astype(np.float64))
    return z / (1 + np.exp(-z))


def check(model, nodes, idx, m, size, n):
    imgs = images(n, size, 99)
    ref = float_run(m, [x.out for x in nodes], imgs)
    perlayer, wq_err, e2e = [], [], 0
    for i, img in enumerate(imgs):
        v = ogx.run(model, {0: img})
        deq = lambda name: (v[idx[name]].astype(np.float64) - model.tensors[idx[name]].zp) * model.tensors[idx[name]].scale
        for nd in nodes:
            t = model.tensors[idx[nd.out]]
            if nd.kind == 'conv':
                x = deq(nd.ins[0])
                W = nd.w
                sw = np.abs(W).reshape(W.shape[0], -1).max(1) / 127
                Wd = np.clip(np.rint(W / sw[:, None, None, None]), -127, 127) * sw[:, None, None, None]
                y = fconv_silu(x, W, nd.b, nd.s, nd.p)
                yw = fconv_silu(x, Wd, nd.b, nd.s, nd.p)                       # float, weights as quantized
                e = np.abs(deq(nd.out) - yw) / t.scale                         # converter + kernel only
                perlayer.append((e.max(), np.quantile(e, .999), nd.name))
                wq_err.append((np.abs(yw - y).max() / t.scale, nd.name))        # int8 weights alone
            if nd.kind == 'add':
                e = np.abs(deq(nd.out) - deq(nd.ins[0]) - deq(nd.ins[1])) / t.scale
                perlayer.append((e.max(), np.quantile(e, .999), nd.name + ' (add)'))
            f = ref[nd.out][i].transpose(1, 2, 0)
            e2e = max(e2e, (np.abs(deq(nd.out) - f) / t.scale).max())
    perlayer.sort(reverse=True)
    wq_err.sort(reverse=True)
    print(f'per-layer, {len(perlayer)} layer-runs, golden vs float conv with the SAME quantized weights '
          f'(converter + kernel + requant only; must be <= ~1 LSB, adds ~0.5): worst 3 [max, p99.9 LSB]')
    for e, q, nme in perlayer[:3]:
        print(f'   {e:5.2f} {q:5.2f}  {nme}')
    print(f'int8 weight quantization alone (accuracy track), worst 3: ' +
          ', '.join(f'{e:.1f} {nme.split("/")[-3] + "/" + nme.split("/")[-2]}' for e, nme in wq_err[:3]) + ' LSB')
    print(f'end to end, worst over tensors: {e2e:.2f} LSB (drifts with depth; accuracy only)')
    return perlayer[0][0]


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('onnx'), ap.add_argument('out')
    ap.add_argument('--until'), ap.add_argument('--size', type=int, default=320)
    ap.add_argument('--calib', type=int, default=8), ap.add_argument('--check', type=int, default=3)
    a = ap.parse_args()
    mdl, nodes, idx, m = convert(a.onnx, a.until, a.size, a.calib)
    ogx.write(mdl, a.out)
    print(f'{a.out}: {len(mdl.ops)} ops, {len(mdl.tensors)} tensors')
    if a.check:
        check(mdl, nodes, idx, m, a.size, a.check)
