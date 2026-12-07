#!/usr/bin/env python3
# Copyright (C) 2026 Thingino Project
# SPDX-License-Identifier: MIT
"""golden (ogx.py) vs the C executor, bit-exact:  ogx_cmp.py model.ogx ogx_binary [-e cpu|oracle] img.rgb...
(oracle: the binary must be built with `make ORACLE=1 ogx`; it also runs -c, the engine sums vs the CPU conv)"""
import subprocess, sys, tempfile, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ogx

args = sys.argv[1:]
eng = 'cpu'
if '-e' in args:
    i = args.index('-e'); eng = args[i + 1]; del args[i:i + 2]
model, exe, imgs = args[0], args[1], args[2:]
m = ogx.read(model)
h, w, c = m.tensors[0].dims[1:]
outs = [i for i, t in enumerate(m.tensors) if t.flags & 2]
for p in imgs:
    img = np.fromfile(p, np.uint8).reshape(h, w, c)
    gold = ogx.run(m, {0: img})
    out = tempfile.mktemp()
    cmd = [exe, '-e', eng] + (['-c'] if eng != 'cpu' else []) + [model, p, out]
    r = subprocess.run(cmd, capture_output=True, text=True)
    sys.stderr.write(r.stderr)
    assert r.returncode == 0, r.returncode
    for t in outs:
        d = m.tensors[t].dims[1:]
        f32 = m.tensors[t].dtype == ogx.F32
        q = np.fromfile(f'{out}.{t}', '<f4' if f32 else np.uint8).reshape(d)
        os.unlink(f'{out}.{t}')
        # f32 heads are compared bitwise (both sides are float32 with -ffp-contract=off)
        nbad = int((q.view('<u4') != gold[t].astype('<f4').view('<u4')).sum()) if f32 else int((q != gold[t]).sum())
        print(f'{os.path.basename(p)} {m.tensors[t].name}: {eng} vs golden: {nbad} of {q.size} differ')
        assert nbad == 0
print('ok')
