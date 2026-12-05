#!/usr/bin/env python3
# Copyright (C) 2026 Thingino Project
# SPDX-License-Identifier: MIT
"""Bit-equality of silu_table.kernel() vs the compiled tools/onna/nnacpu.c (nna_requant_silu and
nna_silu_lut + nna_requant_lut) on generated tables and random sums, incl. t < 0 and t > 32767.

  silu_cmp.py [workdir]      (builds silu_cmp.c with cc into workdir, default a temp dir)
"""
import os, subprocess, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import silu_table as st

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    wd = sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp()
    exe = os.path.join(wd, 'silu_cmp')
    subprocess.check_call(['cc', '-O2', '-o', exe, os.path.join(HERE, 'silu_cmp.c'),
                           os.path.join(HERE, '..', 'onna', 'nnacpu.c'), '-lm'])
    rng = np.random.default_rng(1)
    bad = tot = 0
    for zmin, zmaxc, s_out, zp in [(-8, 8, .1, 128), (-8, 16, .07, 128), (-10, 6, .05, 128), (-8, 24, .2, 128), (-8, 3, .02, 128),
                                   (-12, 40, .5, 128), (-8, 8, .05, 6), (-8, 8, .03, 9), (-8, 8, .1, 3), (-8, 8, .2, 40), (-8, 8, .53, 1)]:
        dy, y, zmax = st.silu_table(zmin, 0.0, s_out, zp, fit=True)
        noc, npx = 48, 4000
        s_acc = 10 ** rng.uniform(-4, -2.5, noc)
        B, Fl = st.requant_params(s_acc, zmin, zmax)
        z = rng.uniform(zmin - 6, zmax + 6, (npx, noc))
        S = np.rint(z / s_acc).astype(np.int32)
        S[:50] = rng.integers(-2**30, 2**30, (50, noc))            # far out of range, incl. int32 sums
        buf = st.pack_table(dy, y).tobytes() + np.array([npx, noc], '<i4').tobytes() + \
            B.astype('<i4').tobytes() + Fl.astype('<f4').tobytes() + S.astype('<i4').tobytes()
        out = np.frombuffer(subprocess.run([exe], input=buf, capture_output=True, check=True).stdout, np.uint8)
        qc, ql = out[:npx * noc].reshape(npx, noc), out[npx * noc:].reshape(npx, noc)
        qp = st.kernel(S.astype(np.int64), B, Fl, dy, y)
        nb = int((qc != qp).sum() + (ql != qp).sum())
        # code range: the top code must be reachable
        print(f's_out={s_out}: zmax={zmax:.3f} q max={qp.max()} mismatches vs C: {nb}')
        bad += nb; tot += qp.size
        assert qp.max() == 255
    # the exact-SiLU LUT (act 5) through nna_requant_lut
    for zmin, s_out, zp in [(-8, .1, 128), (-8, .05, 6), (-8, .53, 1), (-8, .02, 20)]:
        lut, zmax = st.silu_lut(zmin, s_out, zp)
        noc, npx = 48, 4000
        s_acc = 10 ** rng.uniform(-4, -2.5, noc)
        B, Fl = st.requant_params(s_acc, zmin, zmax)
        z = rng.uniform(zmin - 6, zmax + 6, (npx, noc))
        S = np.rint(z / s_acc).astype(np.int32)
        S[:50] = rng.integers(-2**30, 2**30, (50, noc))
        buf = lut.tobytes() + np.array([npx, noc], '<i4').tobytes() + B.astype('<i4').tobytes() + \
            Fl.astype('<f4').tobytes() + S.astype('<i4').tobytes()
        out = np.frombuffer(subprocess.run([exe, 'lut'], input=buf, capture_output=True, check=True).stdout, np.uint8).reshape(npx, noc)
        want = st.kernel_lut(S.astype(np.int64), B, Fl, lut)
        nb = int((out != want).sum())
        print(f'LUT s_out={s_out} zp={zp}: zmax={zmax:.2f} q max={want.max()} mismatches vs C: {nb}')
        bad += nb; tot += out.size
    assert bad == 0, bad
    print('ok: bit-exact with nna_requant_silu and the LUT path on', tot, 'values')


if __name__ == '__main__':
    main()
