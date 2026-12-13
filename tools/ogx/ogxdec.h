/*
 * ogxdec: the YOLOv9 (ultralytics-style, DFL reg_max 16) head decode for ogx models, in C.
 * Mirrors the ONNX decode subgraph of dbro's yolov9 v2.2 exports: per level the head gives 64 box
 * logits (4 sides x 16 bins, channel k*16 + b) and nc class logits, HWC float32, pixels row-major;
 * levels are concatenated in order. box side = sum_b b * softmax_b; anchor = (x + .5, y + .5);
 * x1y1 = anchor - (l, t), x2y2 = anchor + (r, b); centre = (x1y1 + x2y2) / 2 * stride; size =
 * (x2y2 - x1y1) * stride; class score = sigmoid(logit).
 *
 * Copyright (C) 2026 Thingino Project
 * SPDX-License-Identifier: MIT
 */
#ifndef OGXDEC_H
#define OGXDEC_H

struct ogx_det {
	float x1, y1, x2, y2;	/* pixels */
	float score;
	int cls;
};

/* every anchor, as the ONNX output [4 + nc][N]: rows cx, cy, w, h (pixels), then nc sigmoid scores.
 * box[l]: H*W*64 floats, cls[l]: H*W*nc, hw[l] = {H, W}, stride[l]; N = sum H*W. */
void ogx_decode_full(const float *const box[], const float *const cls[], const int hw[][2], const int stride[],
		     int nlevels, int nc, float *out);

/* detections with score >= thr after greedy NMS per class (suppress IoU > iou within a class, stable
 * by score then anchor index), at most 100 per class, best first; only candidates above thr are decoded. Returns the count (<= max). */
int ogx_decode_nms(const float *const box[], const float *const cls[], const int hw[][2], const int stride[],
		   int nlevels, int nc, float thr, float iou, struct ogx_det *dets, int max);
#endif
