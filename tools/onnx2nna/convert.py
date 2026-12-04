#!/usr/bin/env python3
# Copyright (C) 2026 Thingino Project
# SPDX-License-Identifier: MIT
"""ONNX -> OGX, M1 vertical slice: the first N Conv+SiLU layers of a network (a plain chain).

  convert.py model.onnx out.ogx [--layers N] [--size 320] [--calib 8] [--check 4]

Per layer: per-output-channel symmetric int8 weights, activations u8 with zero point 128 (the image
input: scale 1/255, zero point 0, padval 0), pre-activation range and SiLU output max from float
calibration (onnxruntime) on synthetic images, and the SiLU table / B / Fl from silu_table.py.
--check compares the dequantized golden output with the float network (in output LSBs).
Needs onnx, onnxruntime, numpy.
"""
import argparse
import numpy as np
import onnx
from onnx import numpy_helper
import onnxruntime as ort
import ogx
import silu_table as st

ZMIN = -8.0


def chain(m, n):
    """[(conv node, mul node)] for the first n Conv -> Sigmoid -> Mul(x, sigmoid(x)) layers"""
    init = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
    out, prev = [], m.graph.input[0].name
    nodes = list(m.graph.node)
    for k in range(n):
        c, s, mu = nodes[3 * k:3 * k + 3]
        assert c.op_type == 'Conv' and s.op_type == 'Sigmoid' and mu.op_type == 'Mul', (k, c.op_type)
        assert c.input[0] == prev and s.input[0] == c.output[0] and set(mu.input) == {c.output[0], s.output[0]}
        a = {x.name: onnx.helper.get_attribute_value(x) for x in c.attribute}
        assert a.get('group', 1) == 1 and a['dilations'] == [1, 1] and len(set(a['pads'])) == 1 \
            and a['strides'][0] == a['strides'][1] and a['kernel_shape'][0] == a['kernel_shape'][1]
        out.append((c, mu, init[c.input[1]], init[c.input[2]], a))
        prev = mu.output[0]
    return out


def images(n, size, seed):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        base = rng.integers(0, 256, (size // 16, size // 16, 3)).astype(np.float32)
        img = np.kron(base, np.ones((16, 16, 1), np.float32))            # blocks: sharp edges
        img = 0.7 * img + 0.3 * rng.integers(0, 256, img.shape)           # + noise
        out.append(np.clip(np.rint(img), 0, 255).astype(np.uint8))
    return out


def float_run(m, layers, imgs):
    """float network on RGB images: {tensor name: [N,C,H,W]} of every layer's conv and SiLU output"""
    mm = onnx.ModelProto()
    mm.CopyFrom(m)
    names = []
    for c, mu, *_ in layers:
        names += [c.output[0], mu.output[0]]
    for nme in names:
        mm.graph.output.append(onnx.ValueInfoProto(name=nme))
    del mm.graph.output[0]       # the original output
    sess = ort.InferenceSession(mm.SerializeToString())
    runs = [sess.run(names, {m.graph.input[0].name: (i.astype(np.float32) / 255).transpose(2, 0, 1)[None]})
            for i in imgs]                      # the model's batch is fixed at 1
    return {n: np.concatenate([r[j] for r in runs]) for j, n in enumerate(names)}


def convert(path, nlayers, size, ncalib):
    m = onnx.load(path)
    layers = chain(m, nlayers)
    cal = float_run(m, layers, images(ncalib, size, 1))
    model = ogx.Model()
    s_in, zp_in = 1 / 255, 0
    hw = size
    model.tensors.append(ogx.Tensor('images', [1, hw, hw, 3], ogx.U8, 1, s_in, zp_in))
    for k, (c, mu, W, bias, a) in enumerate(layers):
        oc, ic, kh, kw = W.shape
        sw = np.abs(W).reshape(oc, -1).max(1) / 127
        wq = np.clip(np.rint(W / sw[:, None, None, None]), -127, 127).astype(np.int8)
        s_acc = s_in * sw
        pre, post = cal[c.output[0]], cal[mu.output[0]]
        s_out = float(post.max()) / 127
        dy, y, zmax = st.silu_table(ZMIN, float(pre.max()), s_out)
        wsum = wq.astype(np.int64).reshape(oc, -1).sum(1)
        B = np.rint((bias - ZMIN) / s_acc).astype(np.int64) - zp_in * wsum
        _, Fl = st.requant_params(s_acc, ZMIN, zmax)
        s, p = a['strides'][0], a['pads'][0]
        hw = (hw + 2 * p - kh) // s + 1
        o = ogx.Op(act=ogx.A_SILU, inp=[k], out=[k + 1], kh=kh, kw=kw, stride=s, pad=p, padval=zp_in,
                   oc=oc, ic=ic, w=wq.transpose(2, 3, 0, 1).reshape(-1),         # [ky][kx][oc][ic]
                   B=B.astype('<i4'), Fl=Fl.astype('<f4'), table=st.pack_table(dy, y))
        model.ops.append(o)
        model.tensors.append(ogx.Tensor(f'l{k}', [1, hw, hw, oc], ogx.U8, 2 if k == nlayers - 1 else 0, s_out, 128))
        s_in, zp_in = s_out, 128
    return model


def check(model, path, nlayers, size, n):
    m = onnx.load(path)
    layers = chain(m, nlayers)
    imgs = images(n, size, 99)
    ref = float_run(m, layers, imgs)[layers[-1][1].output[0]]
    t = model.tensors[-1]
    worst = 0
    for i, img in enumerate(imgs):
        q = ogx.run(model, {0: img})[len(model.tensors) - 1].astype(np.float64)
        f = ref[i].transpose(1, 2, 0)
        err = np.abs((q - 128) * t.scale - f) / t.scale             # in output LSBs
        print(f'  img {i}: |err| mean {err.mean():.3f} LSB, p99.9 {np.quantile(err, .999):.2f}, max {err.max():.2f}')
        worst = max(worst, err.max())
    return worst


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('onnx'), ap.add_argument('out')
    ap.add_argument('--layers', type=int, default=1), ap.add_argument('--size', type=int, default=320)
    ap.add_argument('--calib', type=int, default=8), ap.add_argument('--check', type=int, default=4)
    a = ap.parse_args()
    mdl = convert(a.onnx, a.layers, a.size, a.calib)
    ogx.write(mdl, a.out)
    print(f'{a.out}: {a.layers} layer(s), scales {[round(t.scale, 5) for t in mdl.tensors]}')
    if a.check:
        print('worst |err| vs float:', check(mdl, a.onnx, a.layers, a.size, a.check), 'LSB')
