#!/usr/bin/env python3
# Copyright (C) 2026 Thingino Project
# SPDX-License-Identifier: MIT
"""Generate the T41 CPU-requant SiLU table (nna_requant_silu) from scales, without a venus .bin.

The kernel (tools/onna/nnacpu.c, docs/nna-runtime.md "CPU requant + SiLU"):
    t   = rint(f32(S + B) * Fl)                     S = the NNA's int32 sum, per output channel
    seg = t >> 10  (clip 0..31);  y = y[seg] + dy[seg] * (clip(t, 0, 32767) - 1024*seg) / 1024
    q   = clip(rint(y / 128), 0, 255)               t < 0 -> y[0]; 16384 / 128 = 128 = zero point
So the table covers pre-activation z in [zmin, zmax] linearly: z = zmin + t*dz, dz = (zmax-zmin)/32767.
Everything else is per channel and falls out of that mapping:
    Fl = s_acc / dz        (s_acc = real value of one accumulator unit = s_in * s_w[c])
    B  = rint(-zmin / s_acc)
    y  = 16384 + SiLU(z) * 128 / s_out
The table is per layer (output scale), identical for all channels; zmin/zmax are per layer too, so
Fl, B differ per channel only through s_acc. zmin below ~-8 buys nothing (SiLU(-8) = -0.0027).

  silu_table(zmin, zmax_cal, s_out) -> (dy[32], y[32], zmax); zmax is derived: where q reaches 255
  pack_table(dy, y)             -> int16[64] raw order for nna_silu_load
  requant_params(s_acc, zmin, zmax) -> (B int32[], Fl float32[])
Self-test: python3 silu_table.py   (max |q - q_exact| over a dense z grid; must be <= 1)
"""
import numpy as np

SEG, NSEG, TMAX = 1024, 32, 32767


def silu(z):
    return z / (1.0 + np.exp(-z))


def zmax_for(s_out, zmax_cal=0.0):
    """smallest zmax whose table can reach q = 255 (SiLU(z) / s_out = 127), or the calibrated max"""
    lo, hi = 0.0, 1e4
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if silu(mid) / s_out < 127.5 else (lo, mid)
    return max(hi, zmax_cal)


def silu_table(zmin, zmax_cal, s_out):
    """The table spans [zmin, zmax] with zmax = the z that reaches q = 255 (zmax_cal is ignored:
    nothing above it can matter, the output saturates). The saturation knee is then the END of the
    last segment, never inside one (a clamp mid-segment costs 2-6 LSB). Returns (dy, y, zmax)."""
    zmax = zmax_for(s_out, 0.0)
    dz = (zmax - zmin) / (NSEG * SEG)                  # 32 segments of 1024 t-units: t = 32768 at zmax
    z = zmin + np.arange(NSEG + 1) * SEG * dz          # segment edges
    v = np.clip(16384.0 + silu(z) * 128.0 / s_out, 0.0, 32640.0)   # venus tables saturate at 255 * 128
    y = np.clip(np.rint(v[:NSEG]), -32768, 32767)
    dy = np.rint(v[1:] - y)                            # end of segment = start of next, exact in int16
    # int16 range: |dy| <= 32767 holds for any sane s_out; check rather than wrap
    assert np.abs(dy).max() <= 32767 and y.max() <= 32767
    assert np.rint(v[-1] / 128) >= 255 or v[-1] >= 255 * 128 - 64, 'q = 255 unreachable'
    return dy.astype(np.int16), y.astype(np.int16), zmax


def pack_table(dy, y):
    """raw int16[64]: (dy_i, dy_16+i) x16 then (y_i, y_16+i) x16 (see nna_silu_load)"""
    raw = np.empty(64, np.int16)
    raw[0:32:2], raw[1:32:2] = dy[:16], dy[16:]
    raw[32::2], raw[33::2] = y[:16], y[16:]
    return raw


def requant_params(s_acc, zmin, zmax):
    s_acc = np.asarray(s_acc, np.float64)
    dz = (zmax - zmin) / (NSEG * SEG)
    return np.rint(-zmin / s_acc).astype(np.int32), (s_acc / dz).astype(np.float32)


def kernel(S, B, Fl, dy, y):
    """nna_requant_silu in float32, as tools/nnaop/rqall.py"""
    f32 = np.float32
    t = np.rint((S + B).astype(f32) * Fl).astype(np.int64)
    seg = t >> 10
    sc = np.clip(seg, 0, NSEG - 1)
    v = y[sc].astype(f32) + dy[sc].astype(f32) * (np.clip(t, 0, TMAX) - sc * SEG).astype(f32) / f32(SEG)
    v = np.where(seg < 0, f32(y[0]), v)
    return np.clip(np.rint(v / f32(128)), 0, 255).astype(np.int64)


def selftest():
    worst = 0
    for zmin, zmax, s_out, s_acc in [(-8, 8, 0.1, 1e-3), (-8, 16, 0.07, 5e-4), (-6, 6, 0.05, 2e-3),
                                     (-8, 24, 0.2, 1e-3), (-4, 4, 0.02, 1e-3)]:
        dy, y, zmax = silu_table(zmin, zmax, s_out)
        zs = np.linspace(zmin - 4, zmax + 4, 200001)
        S = np.rint(zs / s_acc).astype(np.int64)
        B, Fl = requant_params([s_acc], zmin, zmax)
        q = kernel(S[:, None], B, Fl, dy, y)[:, 0]
        ref = np.clip(np.rint(128 + silu(np.clip(S * s_acc, -1e9, 1e9)) / s_out), 0, 255)
        # beyond zmax the table saturates (SiLU(z) ~ z there): only compare inside the range
        ok = (S * s_acc >= zmin) & (S * s_acc <= zmax)
        err = np.abs(q - ref)[ok].max()
        # below zmin: y[0] = SiLU(zmin) vs true SiLU(z) -> |error| <= SiLU(zmin) - min(SiLU) in q
        lo = zs < zmin
        err_lo = np.abs(q - ref)[lo].max()
        print(f"zmin={zmin:5} zmax={zmax:4} s_out={s_out:5}: max |dq| in range {err}, below zmin {err_lo}, "
              f"raw int16[64] ok={pack_table(dy, y).shape == (64,)}")
        worst = max(worst, err)
    assert worst <= 1, worst
    print("ok")


if __name__ == "__main__":
    selftest()
