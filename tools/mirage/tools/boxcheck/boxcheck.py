#!/usr/bin/env python3
"""Usage: boxcheck.py <events.json> <describe.jsonl>
Matches each snapshot's Frigate event box (data.box = [x, y, w, h], 0..1) with Mirage's boxes of
the same label ([x1, y1, x2, y2], 0..1000) and prints the best IoU per event, read both as
x-first and as y-first, so the coordinate order is confirmed on real frames."""
import json, sys, os, re
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

PERSON = {"person", "people", "man", "men", "woman", "women", "boy", "girl", "child", "children", "kid", "pedestrian", "worker", "adult", "lady", "guy"}
CAR = {"car", "cars", "sedan", "suv", "van", "minivan", "taxi", "hatchback", "vehicle", "jeep", "truck", "pickup"}
GROUP = {"person": PERSON, "car": CAR}

def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy; u = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i
    return i / u if u > 0 else 0.0

events = {e["id"]: e for e in json.load(open(sys.argv[1]))}
rows = []
for line in open(sys.argv[2]):
    r = json.loads(line)
    eid = re.sub(r"^[^_]+_[^_]+_", "", os.path.basename(r["file"]))[:-4]
    e = events.get(eid)
    if not e or not e.get("data", {}).get("box"):
        continue
    x, y, w, h = e["data"]["box"]; fb = [x, y, x + w, y + h]
    words = GROUP.get(e["label"], {e["label"]})
    best_xy = best_yx = 0.0
    for o in r["mirage"]["objects"]:
        if o["name"].split()[-1].lower() not in words or not o.get("bbox"):
            continue
        b = [v / 1000 for v in o["bbox"]]
        best_xy = max(best_xy, iou(fb, b))
        best_yx = max(best_yx, iou(fb, [b[1], b[0], b[3], b[2]]))
    rows.append((e["label"], best_xy, best_yx, r["ms"]))
    print(f"{e['label']:7s} iou_xy={best_xy:.2f} iou_yx={best_yx:.2f} {r['ms']:5d} ms {os.path.basename(r['file'])}")
for lab in sorted({r[0] for r in rows}):
    rs = [r for r in rows if r[0] == lab]
    hit = sum(1 for r in rs if r[1] >= 0.5)
    print(f"{lab}: n={len(rs)} mean_iou_xy={sum(r[1] for r in rs)/len(rs):.2f} mean_iou_yx={sum(r[2] for r in rs)/len(rs):.2f} found(iou>=.5)={hit}/{len(rs)}")
