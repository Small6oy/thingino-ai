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
    y  = zp * 128 + SiLU(z) * 128 / s_out        (zp = 128 gives venus's 16384)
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


def zmax_for(s_out, zp=128):
    """the z where the output reaches q = 255: SiLU(z) / s_out = 255.5 - zp"""
    lo, hi = 0.0, 1e4
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if silu(mid) / s_out < 255.5 - zp else (lo, mid)
    return hi


def silu_table(zmin, zmax_cal, s_out, zp=128, fit=False):
    """The table spans [zmin, zmax] with zmax = the z that reaches q = 255, or the smaller calibrated
    zmax_cal (> 0: values above it saturate there, as calibration says nothing larger occurs). The saturation knee is then the END of the
    last segment, never inside one (a clamp mid-segment costs 2-6 LSB). Returns (dy, y, zmax)."""
    zmax = zmax_for(s_out, zp)
    if zmax_cal > 0:                                   # a tight table: the conv's own calibrated range
        zmax = min(zmax, max(zmax_cal, zmin + 1.0))
    dz = (zmax - zmin) / (NSEG * SEG)                  # 32 segments of 1024 t-units: t = 32768 at zmax
    z = zmin + np.arange(NSEG + 1) * SEG * dz          # segment edges
    v = np.clip(zp * 128.0 + silu(z) * 128.0 / s_out, 0.0, 32640.0)   # venus tables saturate at 255 * 128
    y = np.clip(np.rint(v[:NSEG]), -32768, 32767)
    dy = np.rint(v[1:] - y)                            # end of segment = start of next, exact in int16
    # int16 range: |dy| <= 32767 holds for any sane s_out; check rather than wrap
    assert np.abs(dy).max() <= 32767 and y.max() <= 32767
    assert zmax_cal > 0 or np.rint(v[-1] / 128) >= 255 or v[-1] >= 255 * 128 - 64, 'q = 255 unreachable'
    if fit:     # each segment's line is the least-squares fit over its 1024 t-points (segments need not join)
        tt = np.arange(SEG, dtype=np.float64)
        yf, dyf = np.empty(NSEG), np.empty(NSEG)
        for k in range(NSEG):
            zz = zmin + (k * SEG + tt) * dz
            vv = np.clip(zp * 128.0 + silu(zz) * 128.0 / s_out, 0.0, 32640.0)
            slope, icpt = np.polyfit(tt, vv, 1)
            yf[k], dyf[k] = icpt, slope * SEG
        y, dy = np.clip(np.rint(yf), -32768, 32767), np.clip(np.rint(dyf), -32768, 32767)
    return dy.astype(np.int16), y.astype(np.int16), zmax


def act_table(fn, zmin, zmax, s_out, zp):
    """A 32-segment table of ANY activation fn over [zmin, zmax] (same format, same kernel as the SiLU one):
    every segment is the least-squares line over its 1024 t-points. ReLU with a ceiling, a plain
    linear conv, ... are piecewise linear: put their kinks on the domain edges (zmin = 0 for ReLU, zmax =
    the ceiling) and the fit is exact up to int16 rounding. Below zmin the table holds fn(zmin), above
    zmax it saturates at fn(zmax). Returns (dy, y)."""
    dz = (zmax - zmin) / (NSEG * SEG)
    tt = np.arange(SEG, dtype=np.float64)
    yf, dyf = np.empty(NSEG), np.empty(NSEG)
    for k in range(NSEG):
        zz = zmin + (k * SEG + tt) * dz
        vv = np.clip(zp * 128.0 + fn(zz) * 128.0 / s_out, 0.0, 32640.0)
        slope, icpt = np.polyfit(tt, vv, 1)
        yf[k], dyf[k] = icpt, slope * SEG
    y, dy = np.clip(np.rint(yf), -32768, 32767), np.clip(np.rint(dyf), -32768, 32767)
    return dy.astype(np.int16), y.astype(np.int16)


def silu_lut(zmin, s_out, zp=128):
    """The exact-SiLU table for nna_requant_lut: uint8[32769], index t + 1 (t = -1 .. 32767),
    t = rint(f32(S + B) * Fl). z = zmin + t * dz with dz = (zmax - zmin) / 32768, zmax = where q
    reaches 255. t < 0 holds the value at zmin. Returns (lut, zmax). Needs no 32-segment
    interpolation, so it has none of its error (a segment can be wider than SiLU's curved region)."""
    zmax = zmax_for(s_out, zp)
    dz = (zmax - zmin) / (NSEG * SEG)
    t = np.arange(-1, TMAX + 1, dtype=np.float64)
    z = zmin + np.maximum(t, 0) * dz
    return np.clip(np.rint(zp + silu(z) / s_out), 0, 255).astype(np.uint8), zmax


def kernel_lut(S, B, Fl, lut):
    """nna_requant_lut: q = lut[clip(rint(f32(S + B) * Fl), -1, 32767) + 1]"""
    t = np.rint((S + B).astype(np.float32) * Fl).astype(np.int64)
    return lut[np.clip(t, -1, TMAX) + 1].astype(np.int64)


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
    worst = {False: 0, True: 0}
    for fit, (zmin, zmax, s_out, s_acc, zp) in [(f, c) for f in (False, True) for c in [(-8, 8, 0.1, 1e-3, 128), (-8, 16, 0.07, 5e-4, 128), (-6, 6, 0.05, 2e-3, 128),
                                         (-8, 24, 0.2, 1e-3, 128), (-4, 4, 0.02, 1e-3, 128),
                                         (-8, 8, 0.05, 1e-3, 6), (-8, 8, 0.03, 1e-3, 9), (-8, 8, 0.1, 1e-3, 3),
                                         (-8, 8, 0.53, 1e-3, 1)]]:
        dy, y, zmax = silu_table(zmin, 0.0, s_out, zp, fit=fit)
        zs = np.linspace(zmin - 4, zmax + 4, 200001)
        S = np.rint(zs / s_acc).astype(np.int64)
        B, Fl = requant_params([s_acc], zmin, zmax)
        q = kernel(S[:, None], B, Fl, dy, y)[:, 0]
        ref = np.clip(np.rint(zp + silu(np.clip(S * s_acc, -1e9, 1e9)) / s_out), 0, 255)
        # beyond zmax the table saturates (SiLU(z) ~ z there): only compare inside the range
        ok = (S * s_acc >= zmin) & (S * s_acc <= zmax)
        err = np.abs(q - ref)[ok].max()
        # below zmin: y[0] = SiLU(zmin) vs true SiLU(z) -> |error| <= SiLU(zmin) - min(SiLU) in q
        lo = zs < zmin
        err_lo = np.abs(q - ref)[lo].max()
        print(f"fit={fit!s:5} zmin={zmin:5} zmax={zmax:6.2f} s_out={s_out:5} zp={zp:3}: max |dq| in range {err}, below zmin {err_lo}, "
              f"raw int16[64] ok={pack_table(dy, y).shape == (64,)}")
        worst[fit] = max(worst[fit], err)
    assert worst[True] <= 1 and worst[False] <= 2, worst     # the fitted table is within 1 code of exact SiLU
    print("ok")


if __name__ == "__main__":
    selftest()
