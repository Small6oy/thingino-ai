/*
 * ogxdec5: the anchor-based YOLO head decode (YOLOv5 style, as yoloxn v1: per level 3 anchors x (5 + nc)
 * channels, channel = anchor * (5 + nc) + k, HWC float32) for ogx models, in C. Mirrors train/qat/train.py
 * decode(): p = sigmoid(raw); cx = (2 p0 - .5 + x) * W / gw; cy likewise; w = (2 p2)^2 * anchor_w;
 * h likewise; score = p4 * max class probability; keep score > conf; per-class greedy NMS.
 *
 * Copyright (C) 2026 Thingino Project
 * SPDX-License-Identifier: MIT
 */
#ifndef OGXDEC5_H
#define OGXDEC5_H
#include "ogxdec.h"

/* h[l]: gh*gw*3*(5+nc) floats; hw[l] = {gh, gw}; anchors[l]: 6 floats (w, h) x 3 in input pixels; W, H: the
 * model input. Detections sorted by score (ties: class, then NMS order), at most `per_class` per class,
 * at most `max` in all. Returns the count, or -1 on out of memory. */
int ogx_decode5_nms(const float *const h[], const int hw[][2], const float anchors[][6], int nlevels, int nc,
		    int W, int H, float conf, float iou, int per_class, struct ogx_det *dets, int max);
#endif
