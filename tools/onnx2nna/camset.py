#!/usr/bin/env python3
# Copyright (C) 2026 Thingino Project
# SPDX-License-Identifier: MIT
"""Turn a raw burst of camera frames into an evaluation set without near-duplicates.

  camset.py model.onnx rawdir outroot [--thr 0.5] [--empty-every 40] [--min-gap 3]

Runs the FLOAT model over every raw frame (squash-resized to 320x320 as everywhere else). A frame is
kept when its float detections (score >= thr) differ from the last kept frame's: a different multiset of
classes, or any box that has no same-class partner with IoU >= 0.5. Frames with no detection are kept
only every `--empty-every`-th empty frame (the false-positive sample). Kept frames go to
outroot/day or outroot/night (night = the R, G, B channels are (nearly) equal, i.e. IR mode), as PNG,
numbered in time order. Prints how many independent frames survived: report THAT as n, not the raw count.
No credentials here; capture is done elsewhere.
"""
import argparse, glob, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import onnxruntime as ort
from PIL import Image
import evalsim, quant

ap = argparse.ArgumentParser()
ap.add_argument('onnx'), ap.add_argument('raw'), ap.add_argument('out')
ap.add_argument('--thr', type=float, default=0.5)
ap.add_argument('--empty-every', type=int, default=40)
a = ap.parse_args()
fs = ort.InferenceSession(a.onnx)
name = fs.get_inputs()[0].name


def same(A, B):
    (ba, ca), (bb, cb) = A, B
    if sorted(ca.tolist()) != sorted(cb.tolist()):
        return False
    for b, c in zip(ba, ca):
        m = bb[cb == c]
        if not len(m) or evalsim.iou1(b, m).max() < 0.5:
            return False
    return True


last, nempty, kept = None, 0, {'day': 0, 'night': 0}
files = sorted(glob.glob(a.raw + '/*.jpg'))
ndet = 0
for f in files:
    im0 = Image.open(f).convert('RGB')
    arr = np.asarray(im0.resize((quant.SIZE, quant.SIZE), Image.BILINEAR), np.uint8)
    out = fs.run(None, {name: (arr.astype(np.float32) / 255).transpose(2, 0, 1)[None]})[0]
    box, sc, cid = evalsim.decode(out, a.thr)
    cur = (box, cid)
    if len(cid):
        ndet += 1
        keep = last is None or not same(cur, last)
        last = cur
    else:
        nempty += 1
        keep = nempty % a.empty_every == 1
        last = cur if keep else last
    if not keep:
        continue
    px = np.asarray(im0.resize((64, 64)), np.int16)
    kind = 'night' if np.abs(px[..., 0] - px[..., 1]).mean() < 2 and np.abs(px[..., 1] - px[..., 2]).mean() < 2 else 'day'
    d = f'{a.out}/{kind}'
    os.makedirs(d, exist_ok=True)
    kept[kind] += 1
    im0.save(f'{d}/{kept[kind]:04d}_{os.path.basename(f)[:-4]}.png')
print(f'{len(files)} raw frames, {ndet} with a float detection >= {a.thr}, {nempty} empty; kept day {kept["day"]}, night {kept["night"]}')
