/*
 * ogxdec test driver: ogxdec size nc thr iou out_full.bin out_dets.txt box0 cls0 box1 cls1 box2 cls2
 * (the six float32 head files, HWC; strides 8/16/32). Writes the full [4 + nc][N] decode and the
 * NMS detections (x1 y1 x2 y2 score cls per line).
 *
 * Copyright (C) 2026 Thingino Project
 * SPDX-License-Identifier: MIT
 */
#include <stdio.h>
#include <stdlib.h>
#include "ogxdec.h"

static float *slurp(const char *p, long want)
{
	FILE *f = fopen(p, "rb");
	float *b = malloc((size_t)want);

	if (!f || !b || fread(b, 1, (size_t)want, f) != (size_t)want) {
		fprintf(stderr, "ogxdec: %s: expected %ld bytes\n", p, want);
		exit(1);
	}
	fclose(f);
	return b;
}

int main(int argc, char **argv)
{
	int size, nc, stride[3] = { 8, 16, 32 }, hw[3][2];
	float thr, iou, *box[3], *cls[3], *full;
	struct ogx_det dets[300];
	long N = 0;
	FILE *f;
	int nd;

	if (argc != 13) {
		fprintf(stderr, "usage: %s size nc thr iou out_full.bin out_dets.txt box0 cls0 box1 cls1 box2 cls2\n", argv[0]);
		return 2;
	}
	size = atoi(argv[1]), nc = atoi(argv[2]), thr = (float)atof(argv[3]), iou = (float)atof(argv[4]);
	for (int l = 0; l < 3; l++) {
		hw[l][0] = hw[l][1] = size / stride[l];
		N += (long)hw[l][0] * hw[l][1];
		box[l] = slurp(argv[7 + 2 * l], 4L * hw[l][0] * hw[l][1] * 64);
		cls[l] = slurp(argv[8 + 2 * l], 4L * hw[l][0] * hw[l][1] * nc);
	}
	full = malloc(sizeof(float) * (size_t)((4 + nc) * N));
	ogx_decode_full((const float *const *)box, (const float *const *)cls, hw, stride, 3, nc, full);
	f = fopen(argv[5], "wb");
	fwrite(full, sizeof(float), (size_t)((4 + nc) * N), f);
	fclose(f);
	nd = ogx_decode_nms((const float *const *)box, (const float *const *)cls, hw, stride, 3, nc, thr, iou, dets, 300);
	f = fopen(argv[6], "w");
	for (int i = 0; i < nd; i++)
		fprintf(f, "%.9g %.9g %.9g %.9g %.9g %d\n", dets[i].x1, dets[i].y1, dets[i].x2, dets[i].y2, dets[i].score, dets[i].cls);
	fclose(f);
	return 0;
}
