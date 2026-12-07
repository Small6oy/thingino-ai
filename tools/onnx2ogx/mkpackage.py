#!/usr/bin/env python3
# Copyright (C) 2026 Thingino Project
# SPDX-License-Identifier: MIT
"""Build and verify a model package in the layout of thingino-firmware#2367 (a proposal), with one OGX target for both chips:

  mkpackage.py build  --onnx M.onnx --conf M.conf --cal DIR --eval DIR --license FILE --out PKGDIR [--name N] [--version V]
  mkpackage.py verify PKGDIR --cal DIR [--nntest tools/ogx/nntest] [--engine cpu]

  PKGDIR/manifest.json  LICENSE  SHA256SUMS
         source/model.onnx  source/convert.json   (tool commit, library versions, command, a sha256 per calibration file, blob hash)
         targets/ogx/model.ogx                    (one blob serves T31 and T41; the venus and jzdl .bin files are NOT part of the package)
         golden/in<i>.rgb  golden/out<i>.<k>      (inputs and the NumPy golden's outputs, raw bytes; k = output order)

`verify` = sha256sum -c, then re-converts source/model.onnx with the recorded parameters (fresh calibration) and `cmp`s the blob
(#2367: "nnc ... must produce a byte-identical target blob"), then loads the package through nn_load and compares every golden
output (nntest -G). The blob is deterministic on one host; across hosts it is NOT checked (calibration runs float ORT).
No timestamps are written, so the same inputs give the same package bytes (apart from the tool commit)."""
import argparse, hashlib, json, os, platform, subprocess, sys, tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ogx


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def cal_files(d):
    return sorted(f for f in os.listdir(d) if f.lower().endswith(('.jpg', '.png')))


def versions():
    import onnx, onnxruntime, PIL
    return dict(python=platform.python_version(), onnx=onnx.__version__, onnxruntime=onnxruntime.__version__,
                numpy=np.__version__, pillow=PIL.__version__)


def git_state():
    try:
        c = subprocess.run(['git', '-C', HERE, 'rev-parse', 'HEAD'], capture_output=True, text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(['git', '-C', HERE, 'status', '--porcelain', '--', HERE, os.path.join(HERE, '..', 'ogx'), os.path.join(HERE, '..', 'onna')],
                                    capture_output=True, text=True).stdout.strip())
        return dict(commit=c, dirty=dirty)
    except (OSError, subprocess.CalledProcessError):
        return dict(commit='unknown', dirty=True)


def convert_args(onnx_path, out, cal, scales, p):
    return [sys.executable, os.path.join(HERE, 'convert.py'), onnx_path, out, '--cal', cal, '--scales', scales,
            '--kmax', str(p['kmax']), '--zp', p['zp'], '--act', p['act']]


def read_conf(path):
    cf = {}
    for l in open(path):
        l = l.split('#')[0].strip()
        if '=' in l:
            k, v = (x.strip() for x in l.split('=', 1))
            cf[k] = v
    return cf


def build(a):
    out = a.out
    if os.path.exists(out) and os.listdir(out):
        sys.exit(f'{out} is not empty: remove it first (stale files would end up in SHA256SUMS)')
    for d in ('source', 'targets/ogx', 'golden'):
        os.makedirs(os.path.join(out, d), exist_ok=True)
    src = os.path.join(out, 'source/model.onnx')
    open(src, 'wb').write(open(a.onnx, 'rb').read())
    open(os.path.join(out, 'LICENSE'), 'wb').write(open(a.license, 'rb').read())
    p = dict(kmax=5, zp='fit', act='pwl')
    blob = os.path.join(out, 'targets/ogx/model.ogx')
    with tempfile.TemporaryDirectory() as w:
        r = subprocess.run(convert_args(src, blob, a.cal, os.path.join(w, 's.json'), p) + ['--eval', a.eval, '--check', '2', '--strict'],
                           capture_output=True, text=True)
        if r.returncode:
            sys.exit('convert failed:\n' + r.stdout[-1500:] + r.stderr[-1500:])
        scales_sha = sha(os.path.join(w, 's.json'))
    import onnx
    m_onnx = onnx.load(src)
    opset = max(o.version for o in m_onnx.opset_import if o.domain in ('', 'ai.onnx'))
    files = cal_files(a.cal)
    cj = dict(tool=dict(name='thingino-ai tools/onnx2ogx convert.py', **git_state()), versions=versions(),
              onnx_sha256=sha(src), parameters=p, scales_sha256=scales_sha,
              command=['convert.py', 'source/model.onnx', 'targets/ogx/model.ogx', '--cal', '<CALDIR>', '--scales', '<TMP>',
                       '--kmax', str(p['kmax']), '--zp', p['zp'], '--act', p['act']],
              calibration=dict(count=len(files), list_sha256=hashlib.sha256('\n'.join(f'{f} {sha(os.path.join(a.cal, f))}' for f in files).encode()).hexdigest(),
                               files={f: sha(os.path.join(a.cal, f)) for f in files},
                               recipe='tools/onnx2ogx/fetch_eval.py (COCO val2017, seeded) -> cal100'),
              target_sha256=sha(blob))
    json.dump(cj, open(os.path.join(out, 'source/convert.json'), 'w'), indent=1, sort_keys=True)
    open(os.path.join(out, 'source/convert.json'), 'a').write('\n')
    # golden: two synthetic inputs (no third-party image in the package); outputs from the NumPy golden executor
    m = ogx.read(blob)
    h, w_, c = m.tensors[0].dims[1:]
    outs = [i for i, t in enumerate(m.tensors) if t.flags & 2]
    gold = []
    for i, seed in enumerate((1, 2)):
        rng = np.random.default_rng(seed)
        base = rng.integers(0, 256, (h // 16, w_ // 16, c)).astype(np.float32)
        img = np.kron(base, np.ones((16, 16, 1), np.float32))
        img = np.clip(np.rint(0.7 * img + 0.3 * rng.integers(0, 256, img.shape)), 0, 255).astype(np.uint8)
        img.tofile(os.path.join(out, f'golden/in{i}.rgb'))
        g = ogx.run(m, {0: img})
        for k, t in enumerate(outs):
            g[t].astype('<f4' if m.tensors[t].dtype == ogx.F32 else np.uint8).tofile(os.path.join(out, f'golden/out{i}.{k}'))
        gold.append(dict(input=f'golden/in{i}.rgb', outputs=[f'golden/out{i}.{k}' for k in range(len(outs))]))
    cf = read_conf(a.conf)
    t0 = m.tensors[0]
    man = dict(
        format=1, name=a.name, version=a.version, license='Apache-2.0',
        license_note='from the model-yoloxn-v1 release notes (Small6oy/thingino-ai): fine-tuned from Megvii YOLOX-Nano (Apache-2.0) on COCO 2017, '
                     'Open Images and open Roboflow sets; the LICENSE file here is the Apache-2.0 text',
        source=dict(onnx='source/model.onnx', opset=int(opset), sha256=cj['onnx_sha256'], convert='source/convert.json'),
        input=dict(w=int(w_), h=int(h), c=int(c), layout='HWC', dtype='uint8', preprocess=cf.get('preprocess', 'stretch'), channel_order='RGB',
                   normalize='x/255 (the input tensor is u8 codes, scale 1/255, zero point 0)', scale=t0.scale, zero_point=t0.zp),
        outputs=[dict(name=m.tensors[t].name, shape=[int(d) for d in m.tensors[t].dims[1:]],
                      dtype='f32' if m.tensors[t].dtype == ogx.F32 else 'u8') for t in outs],
        postprocess=dict(type='yolo_anchor', classes=cf['class_names'].split(','), input=cf['input'],
                         anchors={s: [int(v) for v in cf[f'anchors_{s}'].split(',')] for s in (8, 16, 32)},
                         nms_iou=0.45, decoder='tools/ogx/ogxdec5.c'),
        thresholds=dict(class_thresholds_percent=[int(v) for v in cf['class_thresholds'].split(',')], tuned_for='legacy venus/jzdl .bin scores',
                        note='UNVERIFIED for OGX: OGX scores run about 0.06 above the legacy runtimes; retune before relying on them (docs/ogx-results.md)'),
        quant=dict(scheme='activations u8 asymmetric (scale class + zero point per tensor group), weights int8 per output channel',
                   calibration=cj['calibration']['list_sha256'], calibration_count=len(files)),
        targets=dict(ogx='targets/ogx/model.ogx'),
        golden=gold, open=True)
    json.dump(man, open(os.path.join(out, 'manifest.json'), 'w'), indent=1, sort_keys=True)
    open(os.path.join(out, 'manifest.json'), 'a').write('\n')
    lines = []
    for root, _, fs in os.walk(out):
        for f in fs:
            rel = os.path.relpath(os.path.join(root, f), out)
            if rel != 'SHA256SUMS':
                lines.append(f'{sha(os.path.join(root, f))}  {rel}')
    open(os.path.join(out, 'SHA256SUMS'), 'w').write('\n'.join(sorted(lines, key=lambda l: l.split('  ', 1)[1])) + '\n')
    print(f'{out}: built, blob {cj["target_sha256"][:16]}, {len(files)} calibration files, {len(outs)} outputs')


def verify(a):
    pk = a.pkg
    r = subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=pk, capture_output=True, text=True)
    if r.returncode:
        sys.exit('SHA256SUMS: ' + r.stdout + r.stderr)
    cj = json.load(open(os.path.join(pk, 'source/convert.json')))
    man = json.load(open(os.path.join(pk, 'manifest.json')))
    for f in ('LICENSE', 'manifest.json', 'SHA256SUMS', 'source/model.onnx', 'source/convert.json'):
        if not os.path.exists(os.path.join(pk, f)):
            sys.exit('missing ' + f)
    if man['format'] != 1 or not man.get('license') or cj['onnx_sha256'] != sha(os.path.join(pk, 'source/model.onnx')):
        sys.exit('manifest/convert.json inconsistent')
    files = cal_files(a.cal)
    want = cj['calibration']['files']
    if sorted(files) != sorted(want) or any(sha(os.path.join(a.cal, f)) != want[f] for f in files):
        sys.exit(f'{a.cal} is not the calibration set the package was built from (names or sha256 differ)')
    with tempfile.TemporaryDirectory() as w:
        r = subprocess.run(convert_args(os.path.join(pk, 'source/model.onnx'), os.path.join(w, 'm.ogx'), a.cal, os.path.join(w, 's.json'),
                                        cj['parameters']) + ['--check', '0'], capture_output=True, text=True, env=dict(os.environ, PYTHONHASHSEED='4242'))
        if r.returncode:
            sys.exit('rebuild failed:\n' + r.stdout[-800:] + r.stderr[-800:])
        if sha(os.path.join(w, 'm.ogx')) != cj['target_sha256'] or sha(os.path.join(w, 'm.ogx')) != sha(os.path.join(pk, man['targets']['ogx'])):
            sys.exit('REBUILD DIFFERS from the packaged blob (not deterministic, or other tool/library versions)')
        if sha(os.path.join(w, 's.json')) != cj['scales_sha256']:
            sys.exit('rebuilt scales differ')
    if cj['versions'] != versions():
        print('note: library versions differ from those recorded:', cj['versions'], '->', versions())
    for g in man['golden']:
        prefix = os.path.join(pk, g['outputs'][0].rsplit('.', 1)[0])
        r = subprocess.run([a.nntest, '-e', a.engine, '-G', prefix, os.path.join(pk, g['input']), os.path.join(pk, man['targets']['ogx'])],
                           capture_output=True, text=True)
        if r.returncode or 'nntest ok' not in r.stdout:
            sys.exit('golden check failed for ' + g['input'] + '\n' + r.stdout[-800:] + r.stderr[-400:])
    print(f'package {man["name"]} {man["version"]}: SHA256SUMS ok, rebuild byte-identical, {len(man["golden"])} golden inputs match through nn_load ({a.engine})')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    b = sp.add_parser('build')
    for k in ('onnx', 'conf', 'cal', 'eval', 'license', 'out'):
        b.add_argument('--' + k, required=True)
    b.add_argument('--name', default='yoloxn-v1')
    b.add_argument('--version', default='1.0.0')
    v = sp.add_parser('verify')
    v.add_argument('pkg')
    v.add_argument('--cal', required=True)
    v.add_argument('--nntest', default=os.path.join(HERE, '..', 'ogx', 'nntest'))
    v.add_argument('--engine', default='cpu')
    a = ap.parse_args()
    {'build': build, 'verify': verify}[a.cmd](a)
