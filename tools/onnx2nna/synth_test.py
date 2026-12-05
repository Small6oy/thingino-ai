# Copyright (C) 2026 Thingino Project
# SPDX-License-Identifier: MIT
"""Op-coverage test on synthetic one-feature graphs (no model download): synth_test.py caldir evaldir ogx_binary
  positive: ReLU6 (Clip as attributes, opset 10, and as inputs, opset 13), Sigmoid, BatchNormalization folded into its Conv,
            a bias-less Conv (alone and under BatchNorm): convert --strict (golden vs float per layer), C -e cpu == golden, head SQNR vs float >= 15 dB
  negative: an op outside the set (Gather, LSTM, Reshape, Transpose, Pad), a BatchNormalization with nothing to fold into,
            Clip(-1, 1): convert must exit non-zero and NAME the op (#2367: "reports the first unsupported op and exits non-zero")"""
import os, re, subprocess, sys, tempfile
import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper as nh

HERE = os.path.dirname(os.path.abspath(__file__))
CAL, EVAL, OGX = sys.argv[1:4]
ENGINES = (sys.argv[4] if len(sys.argv) > 4 else 'cpu').split(',')     # e.g. cpu,oracle (the oracle needs an ORACLE=1 build)
rng = np.random.default_rng(7)
SZ = 64


def W(name, *shape, scale=0.15):
    return nh.from_array((rng.standard_normal(shape) * scale).astype(np.float32), name)


def conv(i, o, ic, oc, k=3, s=1, bias=True, inits=None):
    p = k // 2
    inits += [W(o + '_w', oc, ic, k, k)] + ([nh.from_array((rng.standard_normal(oc) * 0.1).astype(np.float32), o + '_b')] if bias else [])
    return h.make_node('Conv', [i, o + '_w'] + ([o + '_b'] if bias else []), [o], name=o, kernel_shape=[k, k], strides=[s, s],
                       pads=[p] * 4, dilations=[1, 1], group=1)


def model(mid, opset, extra_inits=(), nobias=()):
    """input -> conv1 -> mid(conv1 out) -> conv2 -> conv3 head; `mid` = (nodes, out name, inits) placed after conv1"""
    inits = list(extra_inits)
    nodes = [conv('x', 'c1', 3, 16, bias='c1' not in nobias, inits=inits)]
    mnodes, last = mid(inits)
    nodes += mnodes + [conv(last, 'c2', 16, 16, s=2, bias='c2' not in nobias, inits=inits), conv('c2', 'c3', 16, 8, k=1, inits=inits)]
    g = h.make_graph(nodes, 'g', [h.make_tensor_value_info('x', T.FLOAT, [1, 3, SZ, SZ])],
                     [h.make_tensor_value_info('c3', T.FLOAT, [1, 8, SZ // 2, SZ // 2])], inits)
    m = h.make_model(g, opset_imports=[h.make_opsetid('', opset)])
    m.ir_version = 8
    return m


def bn(inits):
    for n, v in (('g', 1 + 0.3 * rng.standard_normal(16)), ('b', 0.2 * rng.standard_normal(16)),
                 ('m', 0.1 * rng.standard_normal(16)), ('v', 0.5 + rng.random(16))):
        inits.append(nh.from_array(v.astype(np.float32), 'bn_' + n))
    return h.make_node('BatchNormalization', ['c1', 'bn_g', 'bn_b', 'bn_m', 'bn_v'], ['bn1'], epsilon=1e-3, name='bn1')


def clip_attr(lo, hi):                       # opset < 11
    return lambda inits: ([h.make_node('Clip', ['c1'], ['a1'], min=lo, max=hi, name='clip1')], 'a1')


def clip_in(lo, hi):                         # opset >= 11
    def f(inits):
        inits += [nh.from_array(np.float32(lo), 'lo'), nh.from_array(np.float32(hi), 'hi')]
        return [h.make_node('Clip', ['c1', 'lo', 'hi'], ['a1'], name='clip1')], 'a1'
    return f


def one(op, **kw):
    return lambda inits: ([h.make_node(op, ['c1'], ['a1'], name=op.lower() + '1', **kw)], 'a1')


def run(args):
    return subprocess.run([sys.executable, os.path.join(HERE, 'convert.py')] + args, capture_output=True, text=True)


T_DIR = tempfile.mkdtemp()
fails = []


def positive(name, m, extra=()):
    p = f'{T_DIR}/{name}.onnx'
    onnx.save(m, p)
    r = run([p, f'{T_DIR}/{name}.ogx', '--cal', CAL, '--eval', EVAL, '--scales', f'{T_DIR}/{name}.json', '--check', '2', '--strict'] + list(extra))
    ok = r.returncode == 0
    sq = re.search(r'head output SQNR vs float, worst ([\d.]+) dB', r.stdout)
    ok = ok and sq is not None and float(sq.group(1)) >= 15
    if ok:
        img = f'{T_DIR}/img.rgb'
        sys.path.insert(0, HERE)
        import quant
        quant.set_input(m)
        quant.load_dir(EVAL)[0].tofile(img)
        res = []
        for e in ENGINES:
            c = subprocess.run([sys.executable, '-I', os.path.join(HERE, 'ogx_cmp.py'), '-e', e, f'{T_DIR}/{name}.ogx', OGX, img],
                               capture_output=True, text=True)
            ok = ok and c.returncode == 0 and ' 0 of ' in c.stdout + c.stderr
            res.append((c.stdout + c.stderr).strip().splitlines()[-1])
        print(f'  {name}: head SQNR {sq.group(1)} dB; ' + '; '.join(res))
    else:
        print(f'  {name}: FAILED\n' + (r.stdout + r.stderr)[-800:])
    if not ok:
        fails.append(name)


def negative(name, m, op):
    p = f'{T_DIR}/{name}.onnx'
    onnx.save(m, p)
    r = run([p, f'{T_DIR}/{name}.ogx', '--cal', CAL, '--eval', EVAL, '--check', '0'])
    ok = r.returncode != 0 and f'unsupported op {op}' in r.stderr
    print(f"  {name}: exit {r.returncode}, {(r.stderr.strip().splitlines() or ['(no message)'])[0][:110]}")
    if not ok:
        fails.append(name)


print('positive')
positive('relu6_attr', model(lambda i: clip_attr(0.0, 6.0)(i), 10))
positive('relu6_input', model(clip_in(0.0, 6.0), 13))
positive('sigmoid', model(one('Sigmoid'), 13))
positive('relu', model(one('Relu'), 13))
positive('batchnorm_relu6', model(lambda i: ([bn(i), h.make_node('Clip', ['bn1', 'lo', 'hi'], ['a1'], name='clip1')], 'a1'), 13,
                                  [nh.from_array(np.float32(0), 'lo'), nh.from_array(np.float32(6), 'hi')]))
positive('conv_without_bias', model(one('Relu'), 13, nobias=('c1', 'c2')))
positive('batchnorm_on_biasless_conv', model(lambda i: ([bn(i), h.make_node('Relu', ['bn1'], ['a1'], name='relu1')], 'a1'), 13, nobias=('c1',)))
# QSUM (act 6, --qsum): the NNA's integer requant for ReLU / linear convs; ReLU6 has a ceiling, so it carries a post table
positive('qsum_relu', model(one('Relu'), 13), ['--qsum'])
positive('qsum_relu6_attr', model(lambda i: clip_attr(0.0, 6.0)(i), 10), ['--qsum'])
positive('qsum_relu6_input', model(clip_in(0.0, 6.0), 13), ['--qsum'])
positive('qsum_batchnorm_relu6', model(lambda i: ([bn(i), h.make_node('Clip', ['bn1', 'lo', 'hi'], ['a1'], name='clip1')], 'a1'), 13,
                                       [nh.from_array(np.float32(0), 'lo'), nh.from_array(np.float32(6), 'hi')]), ['--qsum'])
print('negative')
negative('gather', model(lambda i: (i.append(nh.from_array(np.array([0, 1, 2, 3], np.int64), 'ix')) or
                                    [h.make_node('Gather', ['c1', 'ix'], ['a1'], axis=1, name='gather1')], 'a1'), 13), 'Gather')
negative('transpose', model(one('Transpose', perm=[0, 1, 3, 2]), 13), 'Transpose')
negative('reshape', model(lambda i: (i.append(nh.from_array(np.array([1, 16, SZ, SZ], np.int64), 'shp')) or
                                     [h.make_node('Reshape', ['c1', 'shp'], ['a1'], name='reshape1')], 'a1'), 13), 'Reshape')
negative('pad', model(lambda i: (i.append(nh.from_array(np.array([0, 0, 1, 1, 0, 0, 1, 1], np.int64), 'pads')) or
                                 [h.make_node('Pad', ['c1', 'pads'], ['a1'], name='pad1')], 'a1'), 13), 'Pad')
negative('clip_symmetric', model(clip_in(-1.0, 1.0), 13), 'Clip')
negative('batchnorm_alone', model(lambda i: ([bn(i), h.make_node('Add', ['bn1', 'c1'], ['a1'], name='add1')], 'a1'), 13), 'BatchNormalization')
def sig_out():       # Conv -> Sigmoid as the model output (YOLOX/YOLOv5 score heads): refused by name, not a crash or an empty model
    inits = []
    nodes = [conv('x', 'c1', 3, 8, inits=inits), h.make_node('Sigmoid', ['c1'], ['s1'], name='sigmoid_out')]
    g = h.make_graph(nodes, 'g', [h.make_tensor_value_info('x', T.FLOAT, [1, 3, SZ, SZ])],
                     [h.make_tensor_value_info('s1', T.FLOAT, [1, 8, SZ, SZ])], inits)
    m = h.make_model(g, opset_imports=[h.make_opsetid('', 13)])
    m.ir_version = 8
    return m


negative('sigmoid_model_output', sig_out(), 'Sigmoid')
negative('tanh', model(lambda i: ([h.make_node('Tanh', ['c1'], ['a1'], name='tanh1')], 'a1'), 13), 'Tanh')
# a QSUM blob with a bad divisor or post table is refused at load (a file from flash or an OTA package is not trusted)
sys.path.insert(0, HERE)
import ogx as ogxf
qm = ogxf.read(f'{T_DIR}/qsum_relu6_attr.ogx')
for label, edit, want in [('qsum_T_zero', lambda o: o.Fl.__setitem__(0, 0), 'divisor'), ('qsum_T_2pow26', lambda o: o.Fl.__setitem__(0, 1 << 26), 'divisor'),
                          ('qsum_post_size', lambda o: setattr(o, 'table', np.zeros(255, np.uint8)), 'QSUM blobs')]:
    qm = ogxf.read(f'{T_DIR}/qsum_relu6_attr.ogx')
    o = next(o for o in qm.ops if o.act == ogxf.A_QSUM)
    o.Fl = np.array(o.Fl, np.int32)
    edit(o)
    ogxf.write(qm, f'{T_DIR}/{label}.ogx')
    r = subprocess.run([OGX, f'{T_DIR}/{label}.ogx', f'{T_DIR}/img.rgb', f'{T_DIR}/{label}.out'], capture_output=True, text=True)
    ok = r.returncode != 0 and want in r.stderr
    print(f"  {label}: exit {r.returncode}, {(r.stderr.strip().splitlines() or ['(no message)'])[0][:100]}")
    if not ok:
        fails.append(label)
print('SYNTH FAILED: ' + ', '.join(fails) if fails else 'synth_test ok')
sys.exit(1 if fails else 0)
