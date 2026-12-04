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
last = len(m.tensors) - 1
for p in imgs:
    img = np.fromfile(p, np.uint8).reshape(h, w, c)
    gold = ogx.run(m, {0: img})[last]
    out = tempfile.mktemp()
    cmd = [exe, '-e', eng] + (['-c'] if eng != 'cpu' else []) + [model, p, out]
    r = subprocess.run(cmd, capture_output=True, text=True)
    sys.stderr.write(r.stderr)
    assert r.returncode == 0, r.returncode
    q = np.fromfile(out, np.uint8).reshape(gold.shape)
    os.unlink(out)
    nbad = int((q != gold).sum())
    print(f'{os.path.basename(p)}: {eng} vs golden: {nbad} of {q.size} differ')
    assert nbad == 0
print('ok')
