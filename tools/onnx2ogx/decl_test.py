#!/usr/bin/env python3
# Copyright (C) 2026 Thingino Project
# SPDX-License-Identifier: MIT
"""The C anchor-free decode (tools/ogx/ogxdec5.c, ogx_decode_ltrb_nms) against a NumPy one, on random heads with logits around the threshold:
  decl_test.py ogxdec_binary [cases]
Same detections (count, class), boxes within 1e-2 px, scores within 1e-5. Needs no model."""
import os, subprocess, sys, tempfile
import numpy as np


def decode(hs, strides, nc, conf, iou=0.45, per_class=100):
    sig = lambda v: 1 / (1 + np.exp(-v))
    box, score, cls = [], [], []
    for h, s in zip(hs, strides):
        gh, gw, _ = h.shape
        p = h.reshape(gh * gw, -1).astype(np.float64)
        y, x = np.divmod(np.arange(gh * gw), gw)
        d = np.logaddexp(0, p[:, 1:5]) * s
        c = p[:, 5:].argmax(1)
        box.append(np.stack([(x + .5) * s - d[:, 0], (y + .5) * s - d[:, 1], (x + .5) * s + d[:, 2], (y + .5) * s + d[:, 3]], 1))
        score.append(sig(p[:, 0]) * sig(p[np.arange(len(p)), 5 + c]))
        cls.append(c)
    box, score, cls = np.concatenate(box), np.concatenate(score), np.concatenate(cls)
    keep = []
    for k in range(nc):
        own = []
        for i in sorted(np.nonzero((cls == k) & (score > conf))[0], key=lambda i: -score[i]):
            if len(own) == per_class:
                break
            b, o = box[i], box[own]
            inter = np.clip(np.minimum(b[2:], o[:, 2:]) - np.maximum(b[:2], o[:, :2]), 0, None).prod(1)
            if (inter / ((b[2:] - b[:2]).prod() + (o[:, 2:] - o[:, :2]).prod(1) - inter) <= iou).all():
                own.append(i)
        keep += own
    keep = np.array(sorted(keep, key=lambda i: -score[i]), int)
    return box[keep], score[keep], cls[keep]


def main():
    exe, n = os.path.abspath(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 60
    rng = np.random.default_rng(0)
    bad = tot = 0
    worst = 0.0
    with tempfile.TemporaryDirectory() as w:
        for k in range(n):
            W, H = [(384, 224), (224, 384), (224, 128)][k % 3]
            strides, nc = [(16, 32), (8, 16, 32)][k % 2], 1 + k % 4
            conf = [0.05, 0.3, 0.7][k // 3 % 3]
            t = np.log(conf / (1 - conf))
            hs = [np.concatenate([rng.normal(t - 1, 2, (H // s, W // s, 1)), rng.normal(1, 1.5, (H // s, W // s, 4)),
                                  rng.normal(1, 2, (H // s, W // s, nc))], 2).astype('<f4') for s in strides]
            args = []
            for s, h in zip(strides, hs):
                h.tofile(f'{w}/h{s}')
                args += [str(s), f'{w}/h{s}']
            r = subprocess.run([exe, '-m', 'ltrb', str(W), str(H), str(nc), repr(conf), '0.45', f'{w}/d'] + args, capture_output=True, text=True)
            assert r.returncode == 0, r.stderr
            c = np.array(open(f'{w}/d').read().split(), float).reshape(-1, 6)
            pb, ps, pc = decode(hs, strides, nc, conf)
            tot += len(ps)
            if len(c) != len(ps) or (c[:, 5] != pc).any() or np.abs(c[:, 4] - ps).max(initial=0) > 1e-5 or np.abs(c[:, :4] - pb).max(initial=0) > 1e-2:
                bad += 1
                print(f'  case {k}: C {len(c)} dets vs Python {len(ps)}')
            else:
                worst = max(worst, float(np.abs(c[:, :4] - pb).max(initial=0)))
    print(f'{n} cases, {tot} detections: {bad} differ; worst box difference {worst:.2e} px')
    assert bad == 0 and tot
    print('ok')


if __name__ == '__main__':
    main()
