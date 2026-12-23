#!/usr/bin/env python3
# Copyright (C) 2026 Thingino Project
# SPDX-License-Identifier: MIT
"""rv_onnx.py on a small random net, no model or dataset needed:
  rv_test.py ogx_binary
1. the exported ONNX equals the net it was made from (convs, bilinear x2 and all, written out in NumPy), for the RGB and the YUV input: exactly at
   the first conv, and at the heads away from the border ring where the x2 differs;
2. both convert --strict with --target t31, and `ogx -e cpu` and `-e mxu2-ref` give the NumPy golden's bytes;
3. the runtime refuses that model at load, by name, when an op's own fields or shapes are wrong (a file is not trusted)."""
import os, subprocess, sys, tempfile
import numpy as np
import onnx, onnxruntime as ort
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ogx, quant, rv_onnx

W, H = 160, 128
rng = np.random.default_rng(3)


def net():
    steps, arr, at = [], [], 0

    def conv(i, o, cin, cout, k, s, p, relu=True):
        nonlocal at
        w = rng.normal(0, 1.2 / np.sqrt(cin * k * k), (cout, cin, k, k)).astype(np.float32)
        b = rng.normal(0.1, 0.1, cout).astype(np.float32)
        steps.append(dict(op='conv', out=o, k=k, s=s, p=p, cin=cin, cout=cout, relu=relu, w=at, b=at + w.size, **{'in': [i]}))
        arr.extend((w.ravel(), b))
        at += w.size + b.size
    conv(0, 1, 3, 32, 4, 4, 0), conv(1, 2, 32, 32, 3, 2, 1), conv(2, 3, 32, 32, 3, 2, 1), conv(3, 4, 32, 32, 3, 2, 1)
    steps.extend(({'op': 'up2', 'in': [4], 'out': 5}, {'op': 'cat', 'in': [3, 5], 'out': 6}))
    conv(6, 7, 64, 8, 1, 1, 0, False), conv(4, 8, 32, 8, 1, 1, 0, False)
    return dict(net='rv_test', steps=steps, outputs=[7, 8], strides=[16, 32], inputs=3), np.concatenate(arr)


def bilinear2(x):
    """half-pixel bilinear x2 (align_corners false), edges repeated"""
    for ax in (1, 2):
        n = x.shape[ax]
        i = np.arange(2 * n)
        near, other = i // 2, np.clip(i // 2 + np.where(i % 2, 1, -1), 0, n - 1)
        x = 0.75 * x.take(near, ax) + 0.25 * x.take(other, ax)
    return x


def direct(g, w, planes):
    """the net as trained: planes [3, H, W] of Y, U, V values 0..255"""
    t = {0: (planes / 255 - 0.5) / 0.25}
    for s in g['steps']:
        a = [t[i] for i in s['in']]
        if s['op'] == 'cat':
            y = np.concatenate(a)
        elif s['op'] == 'up2':
            y = bilinear2(a[0])
        else:
            k, st, p = s['k'], s['s'], s['p']
            wt = w[s['w']:s['w'] + s['cout'] * s['cin'] * k * k].reshape(s['cout'], s['cin'], k, k).astype(np.float64)
            x = np.pad(a[0], ((0, 0), (p, p), (p, p)))
            v = np.lib.stride_tricks.sliding_window_view(x, (k, k), (1, 2))[:, ::st, ::st]
            y = np.einsum('ihwyx,oiyx->ohw', v, wt, optimize=True) + w[s['b']:s['b'] + s['cout']][:, None, None]
            if s['relu']:
                y = np.maximum(y, 0)
        t[s['out']] = y
    return [t[1]] + [t[o] for o in g['outputs']]


def damaged(exe, t):
    up = next(i for i, o in enumerate(ogx.read(t + '/m.ogx').ops) if o.type == ogx.T_RESIZE)
    P = lambda i, **k: lambda m: m.ops[i].__dict__.update(k)
    for name, edit, want in (
            ('one-input add', P(up, type=ogx.T_ADD, attr=[1, 1, 0, 1]), 'add'), ('avgpool stride 0', P(up, type=ogx.T_AVGPOOL, stride=0, attr=[0] * 4), 'avgpool'),
            ('slice past the end', P(up, type=ogx.T_SLICE, attr=[0x7ffffff0, 32, 0, 0]), 'slice range'), ('resize x3', P(up, attr=[3, 0, 0, 0]), 'resize'),
            ('conv extra padding', P(1, attr=[1 << 30, 0, 0, 0]), 'conv padding'), ('conv pad value', P(1, padval=-5), 'conv padding'),
            ('conv output height', lambda m: m.tensors[m.ops[1].out[0]].dims.__setitem__(1, 7), 'conv shape'),
            ('concat channels', lambda m: m.tensors[m.ops[up + 2].out[0]].dims.__setitem__(3, 65), 'concat channels')):
        m = ogx.read(t + '/m.ogx')
        assert m.ops[up + 2].type == ogx.T_CONCAT
        edit(m)
        ogx.write(m, t + '/bad.ogx')
        r = subprocess.run([exe, t + '/bad.ogx', t + '/in', t + '/o'], capture_output=True, text=True)
        assert r.returncode > 0 and want in r.stderr.splitlines()[0], (name, r.returncode, r.stderr[:200])
    print('8 damaged models refused at load')


def main():
    exe = os.path.abspath(sys.argv[1])
    g, w = net()
    img = np.kron(rng.integers(0, 256, (H // 8, W // 8, 3)), np.ones((8, 8, 1))).astype(np.uint8)
    img = np.clip(img + rng.integers(-20, 21, img.shape), 0, 255).astype(np.uint8)
    f = img @ rv_onnx.YUV.T + np.array([0, 128, 128])                   # not rounded: the fold is exact, 8-bit planes are not
    f[..., 1:] = f[..., 1:].reshape(H // 2, 2, W // 2, 2, 2).mean((1, 3)).repeat(2, 0).repeat(2, 1)
    want = direct(g, w, f.transpose(2, 0, 1))
    with tempfile.TemporaryDirectory() as t:
        os.mkdir(t + '/cal')
        for i in range(8):
            Image.fromarray(np.roll(img, 13 * i, 1)).save(t + '/cal/%d.png' % i)
        for yuv in (False, True):
            m = rv_onnx.build(g, w, W, H, True, yuv)
            onnx.save(m, t + '/m.onnx')
            m.graph.output.append(onnx.ValueInfoProto(name='t1'))
            x = (f if yuv else img.astype(np.float64)) / 255
            got = ort.InferenceSession(m.SerializeToString()).run(['t1', 'ltrb16', 'ltrb32'], {m.graph.input[0].name: x.transpose(2, 0, 1)[None].astype(np.float32)})
            d = [np.abs(a[0] - b) for a, b in zip(got, want)]
            assert d[0].max() < 1e-4 and d[2].max() < 1e-3 and d[1][:, 1:-1, 1:-1].max() < 1e-3, [float(v.max()) for v in d]
            r = subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'convert.py'), t + '/m.onnx', t + '/m.ogx', '--cal', t + '/cal',
                                '--eval', t + '/cal', '--check', '1', '--strict', '--target', 't31'], capture_output=True, text=True)
            assert r.returncode == 0, r.stdout + r.stderr
            quant.set_input(m)
            code = quant.load_dir(t + '/cal')[1]
            assert quant.YUV_IN == yuv
            code.tofile(t + '/in')
            model = ogx.read(t + '/m.ogx')
            gold = ogx.run(model, {0: code})
            for e in ('cpu', 'mxu2-ref'):
                subprocess.run([exe, '-e', e, t + '/m.ogx', t + '/in', t + '/o'], check=True, capture_output=True)
                for i, q in enumerate(model.tensors):
                    if q.flags & 2:
                        assert open(t + '/o.%d' % i, 'rb').read() == np.asarray(gold[i], '<f4').tobytes(), (e, q.name)
            print('%s input: ONNX = the net (largest difference %.1e), cpu and mxu2-ref = golden' % ('YUV' if yuv else 'RGB', max(d[0].max(), d[2].max())))
        damaged(exe, t)
    print('ok')


if __name__ == '__main__':
    main()
