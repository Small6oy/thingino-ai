#!/usr/bin/env python3
# Copyright (C) 2026 Thingino Project
# SPDX-License-Identifier: MIT
"""ONNX inventory for OGX: op histogram, Conv MACs, I/O, op coverage.

  inventory.py model.onnx [model2.onnx ...]

Prints per model: inputs/outputs with shapes, op histogram (SiLU = Sigmoid*x counted apart),
Conv MACs (needs shape inference; Cout*Cin/groups*kh*kw*Hout*Wout), and which ops fall outside
the executor's planned op set (COVERED: lowered by the converter and executor; FLOAT_CPU:
float32 CPU fallback; anything else = needs work or export-time refusal).
Needs the `onnx` package.
"""
import collections
import sys

import onnx
from onnx import shape_inference

# Ops the OGX converter and executor handle (int8 NNA conv + CPU kernels in nnacpu.c), plus a few it folds or does not support yet
# (Pad, Reshape, Transpose: convert.py refuses them by name).
COVERED = {'Conv', 'ConvTranspose', 'Add', 'Mul', 'Sigmoid', 'Concat', 'Slice', 'Split', 'MaxPool',
           'AveragePool', 'Resize', 'Relu', 'Clip', 'Pad', 'Reshape', 'Transpose', 'Identity',
           'BatchNormalization'}
# Float32 CPU fallback (audio and heads); not accelerated.
FLOAT_CPU = {'GRU', 'LSTM', 'MatMul', 'Gemm', 'PRelu', 'Tanh', 'Softmax', 'Sub', 'Div', 'Sqrt', 'Pow',
             'ReduceMean', 'ScatterND', 'Gather', 'Einsum', 'Log', 'Reciprocal', 'Constant'}


def dims(v):
    return [d.dim_value if d.HasField('dim_value') else d.dim_param for d in v.type.tensor_type.shape.dim]


def inventory(path):
    m = shape_inference.infer_shapes(onnx.load(path))
    g = m.graph
    sh = {v.name: dims(v) for v in list(g.value_info) + list(g.input) + list(g.output)}
    init = {i.name: list(i.dims) for i in g.initializer}
    hist = collections.Counter(n.op_type for n in g.node)
    macs = 0
    for n in g.node:
        if n.op_type == 'Conv' and n.input[1] in init and n.output[0] in sh and len(sh[n.output[0]]) == 4:
            w, o = init[n.input[1]], sh[n.output[0]]
            macs += w[0] * w[1] * w[2] * w[3] * o[2] * o[3]   # w[1] is already Cin/groups
    print(f'== {path}')
    print('  in :', [(v.name, dims(v)) for v in g.input if v.name not in init])
    print('  out:', [(v.name, dims(v)) for v in g.output])
    print('  ops:', dict(hist.most_common()))
    print(f'  Conv MACs: {macs / 1e9:.3f} G')
    unk = sorted(o for o in hist if o not in COVERED | FLOAT_CPU)
    fl = sorted(o for o in hist if o in FLOAT_CPU)
    print('  float CPU fallback:', fl or '-')
    print('  UNSUPPORTED:', unk or '-')
    return hist, macs


if __name__ == '__main__':
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for p in sys.argv[1:]:
        inventory(p)
