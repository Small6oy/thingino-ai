#!/usr/bin/env python3
# Copyright (C) 2026 Thingino Project
# SPDX-License-Identifier: MIT
"""Python reference decode for the anchor-based YOLO heads of yoloxn v1 (YOLOv5 style, 3 anchors x (5 + classes)
per cell, channel = anchor * (5 + nc) + k), as train/qat/train.py decode():
    p = sigmoid(raw); cx = (2 p0 - 0.5 + gx) * W / gw; cy likewise; bw = (2 p2)^2 * anchor_w; bh likewise;
    score = p4 * max class prob; keep score > conf; per-class NMS (IoU 0.45), at most 100 per class.
Heads are float arrays [gh, gw, 3 * (5 + nc)] (NHWC, as OGX writes them), one per stride.
The model sidecar (yoloxn-v1.conf) supplies anchors_8/16/32, input WxH and class names."""
import numpy as np


def read_conf(path):
    kv = {}
    for l in open(path):
        l = l.split('#')[0].strip()
        if '=' in l:
            k, v = l.split('=', 1)
            kv[k.strip()] = v.strip()
    return kv


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def decode(heads, strides, anchors, W, H, nc, conf=0.05, iou=0.45, per_class=100):
    """-> (xyxy float64 [N,4], score [N], class [N]) after NMS, sorted by score"""
    rows = []
    for h, s, anc in zip(heads, strides, anchors):
        gh, gw, _ = h.shape
        p = sigmoid(h.astype(np.float32).reshape(gh, gw, 3, 5 + nc))
        gy, gx = np.meshgrid(np.arange(gh), np.arange(gw), indexing='ij')
        cx = (p[..., 0] * 2 - 0.5 + gx[..., None]) * W / gw
        cy = (p[..., 1] * 2 - 0.5 + gy[..., None]) * H / gh
        bw = (p[..., 2] * 2) ** 2 * np.array(anc[0::2], np.float32)
        bh = (p[..., 3] * 2) ** 2 * np.array(anc[1::2], np.float32)
        c = p[..., 5:].argmax(-1)
        sc = p[..., 4] * p[..., 5:].max(-1)
        rows.append(np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2, sc, c.astype(np.float32)], -1).reshape(-1, 6))
    d = np.concatenate(rows).astype(np.float64)
    d = d[d[:, 4] > conf]
    keep = []
    for c in range(nc):
        dc = d[d[:, 5] == c]
        order = np.argsort(-dc[:, 4], kind='stable')
        dc, kc = dc[order], []
        idx = np.arange(len(dc))
        while len(idx) and len(kc) < per_class:
            i = idx[0]
            kc.append(i)
            r = idx[1:]
            iw = np.clip(np.minimum(dc[i, 2], dc[r, 2]) - np.maximum(dc[i, 0], dc[r, 0]), 0, None)
            ih = np.clip(np.minimum(dc[i, 3], dc[r, 3]) - np.maximum(dc[i, 1], dc[r, 1]), 0, None)
            inter = iw * ih
            u = (dc[i, 2] - dc[i, 0]) * (dc[i, 3] - dc[i, 1]) + (dc[r, 2] - dc[r, 0]) * (dc[r, 3] - dc[r, 1]) - inter
            idx = r[inter / np.maximum(u, 1e-9) <= iou]
        keep.append(dc[kc])
    d = np.concatenate(keep) if keep else np.zeros((0, 6))
    d = d[np.argsort(-d[:, 4], kind='stable')]
    return d[:, :4], d[:, 4], d[:, 5].astype(int)
