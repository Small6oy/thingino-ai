#!/usr/bin/env python3
# Copyright (C) 2026 Thingino Project
# SPDX-License-Identifier: MIT
"""Rebuild the calibration / evaluation image sets every number in this directory was measured on.

  fetch_eval.py OUTDIR [--dry-run]

OUTDIR/raw1, raw2: 300 + 1000 COCO val2017 images, chosen from train/manifest/val.tsv.gz by two seeded
draws (seed 7: 240 labelled + 60 empty; seed 11: 800 labelled + 200 empty, none already drawn),
fetched one at a time from the public COCO host; then OUTDIR/cal100 (100 images) and OUTDIR/ev1200
(the other 1200): the union of the two draws shuffled with seed 0. Use `--cal OUTDIR/cal100 --eval
OUTDIR/ev1200`. The scale-table cache key hashes the calibration file names, so a reproduced cal100
gives the same key. The images are not committed (COCO licence), only this recipe.
"""
import gzip, os, random, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
MANIFEST = os.path.join(HERE, '..', '..', 'train', 'manifest', 'val.tsv.gz')


def draws():
    rows = [l.rstrip('\n').split('\t') for l in gzip.open(MANIFEST, 'rt')]
    coco = [(int(r[0].split('_')[1]), r[1] if len(r) > 1 else '') for r in rows if r[0].startswith('coco_')]
    rng = random.Random(7)
    c1 = list(coco)
    rng.shuffle(c1)
    sel1 = [c for c in c1 if c[1]][:240] + [c for c in c1 if not c[1]][:60]
    rng.shuffle(sel1)
    have = {i for i, _ in sel1}
    rng = random.Random(11)
    c2 = [c for c in coco if c[0] not in have]
    rng.shuffle(c2)
    sel2 = [c for c in c2 if c[1]][:800] + [c for c in c2 if not c[1]][:200]
    rng.shuffle(sel2)
    n1 = sorted('%012d.jpg' % i for i, _ in sel1)
    n2 = sorted('%012d.jpg' % i for i, _ in sel2)
    allf = n1 + n2                      # raw1 sorts before raw2 (the original dirs were coco/ and coco2/)
    random.Random(0).shuffle(allf)
    return n1, n2, allf[:100], allf[100:]


def fetch(args):
    name, dst = args
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return
    for url in ('https://s3.amazonaws.com/images.cocodataset.org/val2017/' + name,
                'http://images.cocodataset.org/val2017/' + name):
        try:
            with urllib.request.urlopen(url, timeout=30) as r, open(dst + '.part', 'wb') as f:
                f.write(r.read())
            os.replace(dst + '.part', dst)
            return
        except OSError:
            continue
    raise SystemExit(f'cannot fetch {name}')


if __name__ == '__main__':
    out = sys.argv[1]
    n1, n2, cal, ev = draws()
    print(f'{len(n1)} + {len(n2)} images; calibration {len(cal)}, evaluation {len(ev)}')
    if '--dry-run' in sys.argv:
        for f in sorted(cal)[:3]:
            print('  cal', f)
        sys.exit(0)
    for d in ('raw1', 'raw2', 'cal100', 'ev1200'):
        os.makedirs(os.path.join(out, d), exist_ok=True)
    jobs = [(n, os.path.join(out, 'raw1', n)) for n in n1] + [(n, os.path.join(out, 'raw2', n)) for n in n2]
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(fetch, jobs))
    where = {n: os.path.join('raw1', n) for n in n1}
    where.update({n: os.path.join('raw2', n) for n in n2})
    for names, d in ((cal, 'cal100'), (ev, 'ev1200')):
        for n in names:
            link = os.path.join(out, d, n)
            if not os.path.lexists(link):
                os.symlink(os.path.abspath(os.path.join(out, where[n])), link)
    print('done:', os.path.join(out, 'cal100'), os.path.join(out, 'ev1200'))
