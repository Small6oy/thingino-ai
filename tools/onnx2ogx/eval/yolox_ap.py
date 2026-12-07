#!/usr/bin/env python3
# Copyright (C) 2026 Thingino Project
# SPDX-License-Identifier: MIT
"""AP50 on COCO val2017 ground truth for yoloxn's float / OGX / onnaq detections (a yolox_eval.py --dump pickle).
  yolox_ap.py dump.pkl instances_val2017.json evaldir
COCO -> model classes: person -> person, cat/dog -> pet, car/motorcycle/bus/truck -> vehicle; `package` has no COCO
class (not scored). Boxes are scaled to the 416x320 squash; crowd boxes are ignored. VOC all-point AP at IoU 0.5 over
every detection with score >= 0.05. Caveat: COCO is not the model's training domain (it was trained on COCO/Open Images
subsets plus its own data), so absolute numbers are not the release's AP50s; the point is the comparison of the runtimes."""
import gzip, json, os, pickle, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import quant, evalsim

dump, ann, evd = sys.argv[1:4]
P = pickle.load(open(dump, 'rb'))
W, H = 416, 320
gt = {}
if ann.endswith('.tsv.gz'):
    with gzip.open(ann, 'rt') as f:
        for line in f:
            parts = line.rstrip('\n').split('\t')
            if not parts[0].startswith('coco_') or len(parts) < 2 or not parts[1]:
                continue
            imid = int(parts[0].split('_')[1])
            for box in parts[1].split('|'):
                c, cx, cy, bw, bh = box.split()
                c = int(c)
                if c in (0, 1, 3):
                    cx, cy, bw, bh = float(cx) * W, float(cy) * H, float(bw) * W, float(bh) * H
                    gt.setdefault(imid, []).append((c, [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2]))
else:
    j = json.load(open(ann))
    cmap = {1: 0, 17: 1, 18: 1, 3: 3, 4: 3, 6: 3, 8: 3}
    info = {i['id']: i for i in j['images']}
    for a in j['annotations']:
        if a['iscrowd'] or a['category_id'] not in cmap:
            continue
        im = info[a['image_id']]
        x, y, w, h = a['bbox']
        sx, sy = W / im['width'], H / im['height']
        gt.setdefault(a['image_id'], []).append((cmap[a['category_id']], [x * sx, y * sy, (x + w) * sx, (y + h) * sy]))
files = quant.files_of(evd)
ids = [int(os.path.basename(f).split('.')[0]) for f in files]
n = len(P['F'])


def ap(dets, c):
    sc, tp, npos = [], [], 0
    for k in range(n):
        g = [b for cc, b in gt.get(ids[k], []) if cc == c]
        npos += len(g)
        g = np.array(g).reshape(-1, 4)
        used = np.zeros(len(g), bool)
        b, s, cl = dets[k]
        for i in np.argsort(-s):
            if cl[i] != c:
                continue
            ok = False
            if len(g):
                io = evalsim.iou1(b[i], g)
                io[used] = 0
                jx = int(io.argmax())
                if io[jx] >= 0.5:
                    used[jx], ok = True, True
            sc.append(s[i]), tp.append(ok)
    o = np.argsort(-np.array(sc), kind='stable')
    t = np.array(tp)[o]
    ct = np.cumsum(t)
    rec, prec = ct / max(npos, 1), ct / np.arange(1, len(t) + 1)
    mr, mp = np.concatenate([[0], rec, [1]]), np.concatenate([[0], prec, [0]])
    for i in range(len(mp) - 2, -1, -1):
        mp[i] = max(mp[i], mp[i + 1])
    return float(((mr[1:] - mr[:-1]) * mp[1:]).sum()), npos


names = {0: 'person', 1: 'pet', 3: 'vehicle'}
print(f'AP50 on COCO val2017 ground truth, {n} images:')
res = {}
P.update(P.get('extra', {}))      # prep_cmp.py --dump: FB = float on the NV12 path, RB = OGX on the NV12 path
for key, lab in (('F', 'float ONNX'), ('R', 'OGX'), ('Q', 'onnaq (venus .bin)'), ('J', 'ojzdl (jzdl .bin)'), ('FB', 'float, NV12 path'), ('RB', 'OGX, NV12 path')):
    if not P.get(key):
        continue
    r = {names[c]: ap(P[key], c) for c in names}
    res[key] = r
    print(f'  {lab:20s} ' + '  '.join(f'{k} {100 * v[0]:5.1f}' for k, v in r.items()) + f'   mean {100 * np.mean([v[0] for v in r.values()]):5.1f}')
print('  GT boxes: ' + ', '.join(f'{k} {v[1]}' for k, v in res['F'].items()))
