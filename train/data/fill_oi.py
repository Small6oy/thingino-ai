#!/usr/bin/env python3
"""Fill the classes nobody verified on the manifest's Open Images images, with a COCO detector (#120).

  python3 data/fill_oi.py detect WORK [--threads 4] [--jobs 16] [--limit N] [--min-size 800]
  python3 data/fill_oi.py apply SRC WORK [--conf 0.7] [--iou 0.3] [--inside 0.7]

Open Images boxes are exhaustive only for the classes a human verified on an image, so an image
picked for a cat can hold an unboxed person (data/oi_coverage.py counts them).

detect: downloads every oi_ row of manifest/{train,val}.tsv.gz into WORK/<split>/images (the same
  resize as build_model.py; a build_model.py data folder works as WORK) and runs torchvision's
  Faster R-CNN (ResNet-50 FPN v2, COCO, BSD-3) on it. Raw detections (score >= 0.5, our classes
  only) go to WORK/<split>/oi_dets.jsonl; re-running resumes. CPU is fine: ~2-3 s an image.
apply: adds the detector's boxes at --conf where their OI class is neither boxed nor verified absent
  on the image (SRC as for oi_coverage.py). Person, cat and dog go by their own OI class. The
  vehicle types get mixed up (van / car / truck), so any vehicle may be added while one of the OI
  vehicle classes is open. A box is skipped when one of the same class already covers the spot: IoU >
  --iou, or an OI box and it overlap by more than --inside of the smaller one (a dog's head in the
  dog's box). OI's own boxes are never touched; package isn't a COCO class, so it's never filled. Rewrites manifest/{train,val}.tsv.gz in place (run it on a manifest straight
  from build_manifest.py + the bundle rows), updates the stats in classes.json and writes
  manifest/oi_fill.json. Copy WORK/<split>/oi_dets.jsonl to data/oi_dets/<split>.jsonl.gz to keep
  the run reproducible without the detector.
"""
import gzip, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, TRAIN)
from build_manifest import CLASSES, PERSON, PET, VEHICLE, arg, fmt, iou  # noqa: E402

COCO_TO_OURS = {1: PERSON, 17: PET, 18: PET, 3: VEHICLE, 4: VEHICLE, 6: VEHICLE, 8: VEHICLE}  # torchvision ids
VEHICLES = {'Car', 'Truck', 'Bus', 'Van', 'Motorcycle'}
NEEDS = {1: {'Person'}, 17: {'Cat'}, 18: {'Dog'}, 3: VEHICLES, 4: VEHICLES, 6: VEHICLES, 8: VEHICLES}  # one of these open
MODEL = 'torchvision fasterrcnn_resnet50_fpn_v2 COCO_V1'
MANIFEST = os.path.join(TRAIN, 'manifest')
DETS = os.path.join(HERE, 'oi_dets')


def rows(split):
    with gzip.open(os.path.join(MANIFEST, split + '.tsv.gz'), 'rt') as f:
        return [tuple(l.rstrip('\n').split('\t', 1)) for l in f if l.strip()]


def inside(a, b):
    """Overlap of two (class, x0, y0, x1, y1) boxes as a share of the smaller one."""
    w, h = min(a[3], b[3]) - max(a[1], b[1]), min(a[4], b[4]) - max(a[2], b[2])
    small = min((a[3] - a[1]) * (a[4] - a[2]), (b[3] - b[1]) * (b[4] - b[2]))
    return w * h / small if w > 0 and h > 0 and small > 0 else 0.0


def detect(a):
    import torch, torchvision
    from PIL import Image
    from torchvision.transforms.functional import to_tensor
    import build_model
    work = a[2]
    torch.set_num_threads(arg(a, '--threads', 4))
    w = torchvision.models.detection.FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(
        weights=w, box_score_thresh=0.5, min_size=arg(a, '--min-size', 800)).eval()
    for split in ('train', 'val'):
        oi = [(n, l) for n, l in rows(split) if n.startswith('oi_')]
        lim = arg(a, '--limit', 0)
        if lim:
            oi = [oi[i * len(oi) // lim] for i in range(min(lim, len(oi)))]
        for d in ('images', 'labels'):
            os.makedirs(os.path.join(work, split, d), exist_ok=True)
        out = os.path.join(work, split, 'oi_dets.jsonl')
        done = set()
        if os.path.exists(out):
            for l in open(out):
                try:
                    done.add(json.loads(l)['name'])
                except ValueError:
                    pass                                  # a line cut by a kill: redone below
        todo = [(n, l) for n, l in oi if n not in done]
        print('%s: %d OI images, %d done, %d to go' % (split, len(oi), len(done), len(todo)), flush=True)
        t0, failed = time.time(), 0
        with ThreadPoolExecutor(arg(a, '--jobs', 16)) as ex, open(out, 'a') as f, torch.no_grad():
            got = ex.map(lambda r: build_model.save_one(split, work, r[0], r[1].split('|') if r[1] else []), todo)
            for k, ((name, _), ok) in enumerate(zip(todo, got)):
                if not ok:
                    failed += 1; continue
                im = Image.open(os.path.join(work, split, 'images', name + '.jpg')).convert('RGB')
                W, H = im.size
                r = model([to_tensor(im)])[0]
                dets = [[c, round(s, 4), round(x0 / W, 5), round(y0 / H, 5), round(x1 / W, 5), round(y1 / H, 5)]
                        for (x0, y0, x1, y1), c, s in zip(r['boxes'].tolist(), r['labels'].tolist(), r['scores'].tolist())
                        if c in COCO_TO_OURS]
                f.write(json.dumps(dict(name=name, dets=dets)) + '\n'); f.flush()
                if k % 200 == 0 or k == len(todo) - 1:
                    dt = time.time() - t0
                    print('%s %d/%d  %.2f s/img  failed %d  ETA %.1f h' % (
                        split, k + 1, len(todo), dt / (k + 1), failed, dt / (k + 1) * (len(todo) - k - 1) / 3600), flush=True)
        print('%s: finished, %d downloads failed' % (split, failed), flush=True)


def load_dets(work, split):
    for p in (os.path.join(work, split, 'oi_dets.jsonl'), os.path.join(DETS, split + '.jsonl.gz')):
        if os.path.exists(p):
            with (gzip.open(p, 'rt') if p.endswith('.gz') else open(p)) as f:
                return {d['name']: d['dets'] for d in (json.loads(l) for l in f if l.strip())}
    raise SystemExit('no detections for %s: run detect first' % split)


def apply(a):
    from oi_coverage import scan
    src, work = a[2], a[3]
    conf, thr, ins = arg(a, '--conf', 0.7), arg(a, '--iou', 0.3), arg(a, '--inside', 0.7)
    report = dict(model=MODEL, score_threshold=conf, overlap_iou=thr, overlap_inside=ins, splits={})
    stats = {}
    for split in ('train', 'val'):
        dets = load_dets(work, split)
        cand, _, unknown = scan(src, split)
        added = {c: 0 for c in CLASSES}; touched = nodet = 0; out = []
        for name, lab in rows(split):
            if name.startswith('oi_') and name[3:] in cand:
                if name not in dets:
                    nodet += 1
                else:
                    open_ = set(unknown(name[3:]))
                    have = []
                    for b in lab.split('|') if lab else []:
                        c, cx, cy, w, h = b.split(); c, cx, cy, w, h = int(c), float(cx), float(cy), float(w), float(h)
                        have.append((c, cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
                    new = []
                    for cc, s, x0, y0, x1, y1 in dets[name]:
                        b = (COCO_TO_OURS[cc], x0, y0, x1, y1)
                        if s < conf or not NEEDS[cc] & open_:
                            continue
                        if any(o[0] == b[0] and iou(o, b) > thr for o in have + new) or \
                                any(o[0] == b[0] and inside(o, b) > ins for o in have):
                            continue
                        new.append(b)
                    nb = fmt(new)
                    if nb:
                        lab = lab + '|' + nb if lab else nb
                        touched += 1
                        for x in nb.split('|'):
                            added[CLASSES[int(x.split()[0])]] += 1
            out.append((name, lab))
        with gzip.GzipFile(os.path.join(MANIFEST, split + '.tsv.gz'), 'wb', mtime=0) as f:
            f.write(''.join('%s\t%s\n' % r for r in out).encode())
        report['splits'][split] = dict(images_with_added=touched, added_boxes=added, no_detections=nodet)
        n = [0] * len(CLASSES); imgs = [0] * len(CLASSES); k = 0
        for name, lab in out:
            if name.startswith('rf_'):
                continue                                  # classes.json stats count COCO + OI, as build_manifest.py
            k += 1; seen = set()
            for b in lab.split('|') if lab else []:
                c = int(b.split()[0]); n[c] += 1; seen.add(c)
            for c in seen:
                imgs[c] += 1
        stats[split] = dict(images=k, boxes=dict(zip(CLASSES, n)), images_with=dict(zip(CLASSES, imgs)))
        print(split, json.dumps(report['splits'][split]))
    cj = os.path.join(MANIFEST, 'classes.json')
    c = json.load(open(cj)); c['stats'] = stats
    c['oi_fill'] = 'unverified classes on OI images filled by %s at %.2f (data/fill_oi.py, manifest/oi_fill.json)' % (MODEL, conf)
    json.dump(c, open(cj, 'w'), indent=1)
    json.dump(report, open(os.path.join(MANIFEST, 'oi_fill.json'), 'w'), indent=1)


if __name__ == '__main__':
    {'detect': detect, 'apply': apply}[sys.argv[1]](sys.argv)
