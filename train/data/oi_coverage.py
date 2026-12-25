#!/usr/bin/env python3
"""How many Open Images candidates are fully labelled, per selection group (#120).

  python3 data/oi_coverage.py SRC [--split train|val]

Open Images boxes are exhaustive only for the classes a human verified on an image. A class we
train is "known" on an image when it has a box there (itself or a subcategory), or when it or an
ancestor (Animal, Vehicle, ...) is verified absent (Confidence 0). Anything else may sit in the
image unboxed. Needs, besides build_manifest.py's inputs:
  SRC/oi/bbox_labels_600_hierarchy.json        (openimages/2018_04/)
  SRC/oi/{train,val}-imagelabels.csv            (v5 {train,validation}-annotations-human-imagelabels-boxable.csv)
"""
import csv, json, os, sys
from collections import Counter, defaultdict
from operator import itemgetter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_manifest import CLASSES, OI_MAP, PACKAGE, PET, VEHICLE, arg  # noqa: E402

ROOTS = {'/m/01g317': 'Person', '/m/01yrx': 'Cat', '/m/0bt9lr': 'Dog', '/m/025dyy': 'Box', '/m/0k4j': 'Car',
         '/m/07r04': 'Truck', '/m/01bjv': 'Bus', '/m/0h2r6': 'Van', '/m/04_sv': 'Motorcycle'}


def columns(path, *names):
    """The named columns of a CSV as tuples (csv.DictReader is several times slower on these files)."""
    with open(path) as f:
        r = csv.reader(f)
        head = next(r)
        yield from map(itemgetter(*[head.index(n) for n in names]), r)


def scan(src, split):
    """-> (candidates, has, unknown) for OI split: candidates = image ids with a mapped box and no
    group/depiction box, has[id] = our classes boxed there, unknown(id) = names of the ROOTS that are
    neither boxed nor verified absent on it. Also checks OI_MAP against the hierarchy."""
    parent = defaultdict(set)

    def walk(n):
        for c in n.get('Subcategory', []):
            parent[c['LabelName']].add(n['LabelName']); walk(c)
    walk(json.load(open('%s/oi/bbox_labels_600_hierarchy.json' % src)))

    def up(l):
        out, st = {l}, [l]
        while st:
            for p in parent.get(st.pop(), set()) - out:
                out.add(p); st.append(p)
        return out
    # the map must hold every subcategory of every class it maps
    missing = sorted(l for l in list(parent) if l not in OI_MAP and up(l) & set(OI_MAP))
    if missing:
        raise SystemExit('subcategories missing from OI_MAP: %s' % missing)

    has, boxed, bad = defaultdict(set), defaultdict(set), set()
    ups = {l: up(l) for l in OI_MAP}
    for i, l, group, depiction in columns('%s/oi/%s-bbox.csv' % (src, split),
                                          'ImageID', 'LabelName', 'IsGroupOf', 'IsDepiction'):
        c = OI_MAP.get(l)
        if c is None:
            continue
        if group == '1' or depiction == '1':
            bad.add(i); continue
        has[i].add(c); boxed[i] |= ups[l]
    cand = set(has) - bad
    rel = set().union(*(up(r) for r in ROOTS))
    absent = defaultdict(set)
    for i, l, conf in columns('%s/oi/%s-imagelabels.csv' % (src, split), 'ImageID', 'LabelName', 'Confidence'):
        if conf == '0' and l in rel and i in cand:
            absent[i].add(l)

    def unknown(i):
        return [n for r, n in ROOTS.items() if r not in boxed[i] and not up(r) & absent[i]]
    return cand, has, unknown


def main(a):
    src, split = a[1], arg(a, '--split', 'train')
    cand, has, unknown = scan(src, split)
    print('subcategories missing from OI_MAP: none')
    groups = dict(package=lambda s: PACKAGE in s, pet=lambda s: PET in s and PACKAGE not in s,
                  vehicle=lambda s: VEHICLE in s and not s & {PET, PACKAGE})
    for g, sel in groups.items():
        ids = [i for i in cand if sel(has[i])]
        unk = Counter(); full = person = 0
        for i in ids:
            u = unknown(i); unk.update(u); full += not u; person += 'Person' not in u
        print(json.dumps(dict(split=split, group=g, pool=len(ids), all_known=full, person_known=person,
                              unknown=dict(unk.most_common()))))
    print('classes:', CLASSES)


if __name__ == '__main__':
    main(sys.argv)
