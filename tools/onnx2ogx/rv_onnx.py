#!/usr/bin/env python3
# Copyright (C) 2026 Thingino Project
# SPDX-License-Identifier: MIT
"""RV net (graph .json + float32 weights .bin) -> the float ONNX that convert.py takes.

  rv_onnx.py NET.json out.onnx [--input 384x224] [--yuv] [--no-blur]

The .json / .bin pair is the format the browser demo runs: plain steps (conv + ReLU, x2 upsample, concat) after every training-time
branch has been folded into its 3x3, and the weights as one little-endian float32 array. No PyTorch is needed here.

Two things change on the way, both so that the result runs on an unmodified OGX:
  input     The net was trained on full-range BT.601 YUV with 4:2:0 chroma, scaled to -2..2. That conversion is linear and the first conv is
            a 4x4 with stride 4, so its chroma averaging (2x2 blocks) falls inside one kernel: the whole conversion folds into the weights
            of that conv. The ONNX takes RGB / 255, as every other model here does. Exact but for the rounding of Y, U and V to 8 bits.
            --yuv keeps the trained input: Y, U, V bytes / 255, chroma repeated over its 2x2 pixels, for a camera that has NV12 anyway
            (ojzdl_resize_nv12_yuv). The input tensor is then called yuv instead of image, so a runtime can tell.
  upsample  The net uses a bilinear x2, which OGX does not have. It becomes a nearest x2 followed by a fixed depthwise
            [1/4 1/2 1/4] x [1/4 1/2 1/4] conv: the same numbers everywhere but in the outermost ring of pixels (zero padding instead of
            repeated edges). --no-blur leaves the conv out: faster by a little, but not what the net was trained with.

Outputs, one per stride (ltrb16, ltrb32; HWC after conversion): 5 + classes channels = objectness, left, top, right, bottom, class scores.
Decode: ogx_decode_ltrb_nms in tools/ogx/ogxdec5.h."""
import argparse, json, os
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

# R, G, B weights of Y, U, V (full range BT.601, as in JPEG); U and V are centred on 128
YUV = np.array([[0.299, 0.587, 0.114], [-0.168736, -0.331264, 0.5], [0.5, -0.418688, -0.081312]])


def stem(w, b, yuv):
    """first conv on (YUV / 255 - 0.5) / 0.25 -> the same conv on YUV / 255 or RGB / 255. The chroma weights are averaged over the 2x2 blocks
    the net saw one chroma value for: no change on such a block, and a camera frame whose chroma varies within one is averaged as in training"""
    oc, ic, kh, kw = w.shape
    assert (ic, kh, kw) == (3, 4, 4), 'the first conv is not a 3-channel 4x4: the 2x2 chroma blocks do not fall inside it'
    w = w.astype(np.float64)
    for c in (1, 2):
        m = w[:, c].reshape(oc, 2, 2, 2, 2).mean((2, 4))
        w[:, c] = m.repeat(2, 1).repeat(2, 2)
    if yuv:
        return 4 * w, b - 2 * w.sum((1, 2, 3))
    off = 4 * np.array([0.0, 128 / 255, 128 / 255]) - 2
    return 4 * np.einsum('ocyx,cr->oryx', w, YUV), b + np.einsum('ocyx,c->o', w, off)


def build(g, weights, W, H, blur=True, yuv=False):
    k1 = np.array([0.25, 0.5, 0.25])
    nodes, inits, name, ch = [], [], {0: 'yuv' if yuv else 'image'}, {0: g['inputs']}
    act = {}

    def init(n, a):
        inits.append(numpy_helper.from_array(np.asarray(a), n))
        return n
    heads = {o: 'ltrb%d' % s for o, s in zip(g['outputs'], g['strides'])}
    scales = init('x2', np.array([1, 1, 2, 2], np.float32))
    first = True
    for s in g['steps']:
        o, src = s['out'], [name[i] for i in s['in']]
        out = heads.get(o, 't%d' % o)
        if s['op'] == 'conv':
            n = s['cout'] * s['cin'] * s['k'] ** 2
            w = weights[s['w']:s['w'] + n].reshape(s['cout'], s['cin'], s['k'], s['k'])
            b = weights[s['b']:s['b'] + s['cout']]
            if first:
                assert s['in'] == [0] and s['s'] == 4 and s['p'] == 0
                w, b = stem(w, b, yuv)
                first = False
            raw = out + '_raw' if s['relu'] else out
            nodes.append(helper.make_node('Conv', [src[0], init('w%d' % o, w.astype(np.float32)), init('b%d' % o, b.astype(np.float32))], [raw],
                                          name='conv%d' % o, kernel_shape=[s['k']] * 2, strides=[s['s']] * 2, pads=[s['p']] * 4,
                                          dilations=[1, 1], group=1))
            if s['relu']:
                nodes.append(helper.make_node('Relu', [raw], [out], name='relu%d' % o))
            ch[o] = s['cout']
        elif s['op'] == 'up2':
            c = ch[o] = ch[s['in'][0]]
            near = out + '_near' if blur else out
            nodes.append(helper.make_node('Resize', [src[0], '', scales], [near], name='up%d' % o, mode='nearest',
                                          coordinate_transformation_mode='asymmetric', nearest_mode='floor'))
            if blur:
                bw = np.tile(np.outer(k1, k1), (c, 1, 1, 1)).astype(np.float32)
                nodes.append(helper.make_node('Conv', [near, init('w%d' % o, bw), init('b%d' % o, np.zeros(c, np.float32))], [out], name='blur%d' % o,
                                              kernel_shape=[3, 3], strides=[1, 1], pads=[1] * 4, dilations=[1, 1], group=c))
        elif s['op'] == 'cat':
            nodes.append(helper.make_node('Concat', src, [out], name='cat%d' % o, axis=1))
            ch[o] = sum(ch[i] for i in s['in'])
        else:
            raise SystemExit('unknown step %s' % s['op'])
        name[o] = out
    vi = lambda n, c, d: helper.make_tensor_value_info(n, TensorProto.FLOAT, [1, c, H // d, W // d])
    gr = helper.make_graph(nodes, g['net'], [vi(name[0], 3, 1)], [vi(heads[o], ch[o], s) for o, s in zip(g['outputs'], g['strides'])], inits)
    m = helper.make_model(gr, opset_imports=[helper.make_opsetid('', 13)], producer_name='thingino-ai rv_onnx.py')
    m.ir_version = 8
    onnx.checker.check_model(m, full_check=True)
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('net'), ap.add_argument('out')
    ap.add_argument('--input', default='384x224', help='WIDTHxHEIGHT, multiples of 32 (the net has no fixed size; an .ogx has)')
    ap.add_argument('--yuv', action='store_true', help='input = Y, U, V bytes instead of RGB')
    ap.add_argument('--no-blur', action='store_true')
    a = ap.parse_args()
    W, H = map(int, a.input.split('x'))
    if W % 32 or H % 32:
        ap.error('--input: multiples of 32')
    g = json.load(open(a.net))
    raw = open(os.path.join(os.path.dirname(os.path.abspath(a.net)), g['weights']['file']), 'rb').read()
    if len(raw) != g['weights']['bytes'] or g['dtype'] != 'f32' or len(raw) != 4 * g['params']:
        raise SystemExit('the weights file is not the one the .json describes')
    onnx.save(build(g, np.frombuffer(raw, '<f4'), W, H, not a.no_blur, a.yuv), a.out)
    print('%s: %s, input %dx%d %s, outputs %s' % (a.out, g['net'], W, H, 'YUV' if a.yuv else 'RGB', ' '.join('ltrb%d' % s for s in g['strides'])))


if __name__ == '__main__':
    main()
