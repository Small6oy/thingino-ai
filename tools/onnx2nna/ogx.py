#!/usr/bin/env python3
# Copyright (C) 2026 Thingino Project
# SPDX-License-Identifier: MIT
"""OGX model format (docs/ogx-format.md): writer, reader, and the NumPy golden executor.

The executor imports the kernel arithmetic from silu_table.kernel (== nna_requant_silu, checked
bit-exact against nnacpu.c by silu_cmp.py); the integer conv is the NNA's: sums of int8 w * uint8
RAW code, padding with padval.
"""
import struct
import numpy as np
import silu_table as st

U8, I8, I32, F32, F16 = range(5)
T_CONV, T_SLICE, T_CONCAT, T_AVGPOOL, T_ADD, T_MAXPOOL, T_RESIZE = 1, 2, 3, 4, 5, 6, 7
A_NONE, A_RELU, A_SILU, A_HEAD, A_SILU_LUT, A_QSUM = 0, 1, 3, 4, 5, 6
TENSOR_SZ, OP_SZ = 96, 128


class Tensor:
    def __init__(self, name, dims, dtype=U8, flags=0, scale=1.0, zp=128, view=(-1, 0, 0)):
        self.name, self.dims, self.dtype, self.flags, self.scale, self.zp, self.view = \
            name, list(dims), dtype, flags, scale, zp, view


class Op:
    def __init__(self, **k):
        d = dict(type=T_CONV, act=A_NONE, inp=[], out=[], kh=1, kw=1, stride=1, pad=0, padval=128,
                 groups=1, oc=0, ic=0, w=None, B=None, Fl=None, table=None, attr=[0, 0, 0, 0])
        d.update(k)
        self.__dict__.update(d)


class Model:
    def __init__(self):
        self.tensors, self.ops = [], []


def _align(n, a=64):
    return (n + a - 1) // a * a


def write(m, path):
    blobs, seen = [], {}

    def blob(arr):
        if arr is None:
            return -1
        b = np.ascontiguousarray(arr).tobytes()
        if len(b) > 4096 and b in seen:             # big shared tables (LUTs) are stored once
            return seen[b]
        blobs.append(b)
        seen[b] = len(blobs) - 1
        return len(blobs) - 1
    ops = b''
    for o in m.ops:
        wb, bb, fb, tb = blob(o.w), blob(o.B), blob(o.Fl), blob(o.table)
        inp = (list(o.inp) + [-1] * 4)[:4]
        out = (list(o.out) + [-1] * 2)[:2]
        r = struct.pack('<III4iI2i', o.type, o.act, len(o.inp), *inp, len(o.out), *out)
        r += struct.pack('<IIIIiIII4i', o.kh, o.kw, o.stride, o.pad, o.padval, o.groups, o.oc, o.ic,
                         wb, bb, fb, tb)
        r += struct.pack('<4i', *o.attr)
        ops += r.ljust(OP_SZ, b'\0')
    ts = b''
    for t in m.tensors:
        d = (t.dims + [0] * 6)[:6]
        r = struct.pack('<32sI6IBBxxfiiII', t.name.encode()[:31], len(t.dims), *d, t.dtype, t.flags,
                        t.scale, t.zp, *t.view)
        ts += r.ljust(TENSOR_SZ, b'\0')
    off_t = 64
    off_o = off_t + len(ts)
    off_b = off_o + len(ops)
    data0 = _align(off_b + 16 * len(blobs))
    tab, body, pos = b'', b'', data0
    for b in blobs:
        tab += struct.pack('<QQ', pos, len(b))
        pad = _align(pos + len(b)) - pos - len(b)
        body += b + b'\0' * pad
        pos += len(b) + pad
    hdr = struct.pack('<4sIIIIIQQQ', b'OGX1', 1, len(m.tensors), len(m.ops), len(blobs), 0, off_t, off_o, off_b)
    out = hdr.ljust(64, b'\0') + ts + ops + tab
    out = out.ljust(data0, b'\0') + body
    open(path, 'wb').write(out)


def read(path):
    b = open(path, 'rb').read()
    magic, ver, nt, no, nb, _, off_t, off_o, off_b = struct.unpack_from('<4sIIIIIQQQ', b, 0)
    assert magic == b'OGX1' and ver == 1
    blobs = [struct.unpack_from('<QQ', b, off_b + 16 * i) for i in range(nb)]

    def blob(i, dt):
        return None if i < 0 else np.frombuffer(b, dt, offset=blobs[i][0], count=blobs[i][1] // np.dtype(dt).itemsize)
    m = Model()
    for i in range(nt):
        f = struct.unpack_from('<32sI6IBBxxfiiII', b, off_t + TENSOR_SZ * i)
        m.tensors.append(Tensor(f[0].rstrip(b'\0').decode(), f[2:2 + f[1]], f[8], f[9], f[10], f[11], tuple(f[12:15])))
    for i in range(no):
        base = off_o + OP_SZ * i
        ty, act, nin, i0, i1, i2, i3, nout, o0, o1 = struct.unpack_from('<III4iI2i', b, base)
        kh, kw, s, p, pv, g, oc, ic, wb, bb, fb, tb = struct.unpack_from('<IIIIiIII4i', b, base + 40)
        attr = list(struct.unpack_from('<4i', b, base + 88))
        m.ops.append(Op(attr=attr, type=ty, act=act, inp=[i0, i1, i2, i3][:nin], out=[o0, o1][:nout], kh=kh, kw=kw,
                        stride=s, pad=p, padval=pv, groups=g, oc=oc, ic=ic, w=blob(wb, np.int8),
                        B=blob(bb, '<i4'), Fl=blob(fb, '<i4' if act == A_QSUM else '<f4'),
                        table=blob(tb, np.uint8 if act in (A_SILU_LUT, A_QSUM) else '<i2')))
    return m


def conv_int(x, w, o):
    """sums of int8 w * uint8 RAW codes, padded with padval; x [H][W][C], w [ky][kx][oc][ic]"""
    H, W, C = x.shape
    pd, s, kh, kw, px = o.pad, o.stride, o.kh, o.kw, o.attr[0]      # attr[0]: extra padding at the bottom/right only
    xp = np.full((H + 2 * pd + px, W + 2 * pd + px, C), o.padval, np.int64)
    xp[pd:pd + H, pd:pd + W] = x
    OH, OW = (H + 2 * pd + px - kh) // s + 1, (W + 2 * pd + px - kw) // s + 1
    S = np.zeros((OH, OW, o.oc), np.int64)
    w = w.reshape(kh, kw, o.oc, o.ic).astype(np.int64)
    for ky in range(kh):
        for kx in range(kw):
            if o.groups > 1:        # depthwise (groups == oc, ic == 1)
                S += xp[ky:ky + s * OH:s, kx:kx + s * OW:s, :] * w[ky, kx, :, 0]
            else:
                S += np.einsum('hwc,oc->hwo', xp[ky:ky + s * OH:s, kx:kx + s * OW:s, :], w[ky, kx])
    return S


def run(m, inputs):
    """inputs: {tensor index: uint8 HWC array}; returns {tensor index: array} for all tensors"""
    v = dict(inputs)
    for o in m.ops:
        if o.type == T_CONV:
            assert o.act in (A_SILU, A_HEAD, A_SILU_LUT, A_QSUM)
            S = conv_int(v[o.inp[0]], o.w, o)
            if o.act == A_QSUM:     # the NNA's QSUM requant (nna_qsum in nnacpu.c): u = clamp(floor((4 S + B) / T) + 128, 0, 255), then the post table
                u = np.clip((4 * S + o.B.astype(np.int64)) // o.Fl.astype(np.int64) + 128, 0, 255)
                v[o.out[0]] = (u if o.table is None else o.table.astype(np.int64)[u]).astype(np.uint8)
            elif o.act == A_SILU_LUT:
                v[o.out[0]] = st.kernel_lut(S, o.B.astype(np.int64), o.Fl, o.table.view(np.uint8)).astype(np.uint8)
            elif o.act == A_SILU:
                tb = o.table.astype(np.int16)
                dy = np.concatenate([tb[0:32:2], tb[1:32:2]])
                y = np.concatenate([tb[32::2], tb[33::2]])
                v[o.out[0]] = st.kernel(S, o.B.astype(np.int64), o.Fl, dy, y).astype(np.uint8)
            else:
                v[o.out[0]] = ((S + o.B).astype(np.float32) * o.Fl).astype(np.float32)
        elif o.type == T_SLICE:
            v[o.out[0]] = v[o.inp[0]][:, :, o.attr[0]:o.attr[0] + o.attr[1]].copy()
        elif o.type == T_CONCAT:
            v[o.out[0]] = np.concatenate([v[i] for i in o.inp], axis=2)
        elif o.type == T_AVGPOOL:       # q = (sum + n/2) // n : round half up, integer
            x = v[o.inp[0]].astype(np.int64)
            H, W, C = x.shape
            OH, OW = (H - o.kh) // o.stride + 1, (W - o.kw) // o.stride + 1
            acc = np.zeros((OH, OW, C), np.int64)
            for ky in range(o.kh):
                for kx in range(o.kw):
                    acc += x[ky:ky + o.stride * OH:o.stride, kx:kx + o.stride * OW:o.stride]
            n = o.kh * o.kw
            v[o.out[0]] = ((acc + n // 2) // n).astype(np.uint8)
        elif o.type == T_ADD:           # the NNA's QSUM add (nna_add_ref); attr = wA, wB, B, T
            wa, wb, B, T = o.attr
            a, b = v[o.inp[0]].astype(np.int64), v[o.inp[1]].astype(np.int64)
            v[o.out[0]] = np.clip((64 * (wa * a + wb * b) + B) // T + 128, 0, 255).astype(np.uint8)
        elif o.type == T_MAXPOOL:       # window clamped to the image: padding never wins (any zero point)
            x = v[o.inp[0]]
            H, W, C = x.shape
            OH, OW = (H + 2 * o.pad - o.kh) // o.stride + 1, (W + 2 * o.pad - o.kw) // o.stride + 1
            out = np.empty((OH, OW, C), np.uint8)
            for oy in range(OH):
                y0, y1 = max(0, oy * o.stride - o.pad), min(H, oy * o.stride - o.pad + o.kh)
                for ox in range(OW):
                    x0, x1 = max(0, ox * o.stride - o.pad), min(W, ox * o.stride - o.pad + o.kw)
                    out[oy, ox] = x[y0:y1, x0:x1].max(axis=(0, 1))
            v[o.out[0]] = out
        elif o.type == T_RESIZE:        # nearest, asymmetric, floor, scale 2 (attr[0])
            assert o.attr[0] == 2
            v[o.inp[0]] = v[o.inp[0]]
            v[o.out[0]] = np.repeat(np.repeat(v[o.inp[0]], 2, axis=0), 2, axis=1)
        else:
            raise ValueError(o.type)
    return v
