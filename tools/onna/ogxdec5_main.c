/*
 * ogxdec5 test driver: ogxdec5 W H nc conf iou out_dets.txt anchors8 anchors16 anchors32 h0 h1 h2
 * (anchors: "w,h,w,h,w,h"; h*: float32 head files, HWC, strides 8/16/32). Writes x1 y1 x2 y2 score cls per line.
 *
 * Copyright (C) 2026 Thingino Project
 * SPDX-License-Identifier: MIT
 */
#include <stdio.h>
#include <stdlib.h>
#include "ogxdec5.h"

static float *slurp(const char *p, long want)
{
	FILE *f = fopen(p, "rb");
	float *b = malloc((size_t)want);

	if (!f || !b || fread(b, 1, (size_t)want, f) != (size_t)want) {
		fprintf(stderr, "ogxdec5: %s: expected %ld bytes\n", p, want);
		exit(1);
	}
	fclose(f);
	return b;
}

int main(int argc, char **argv)
{
	int W, H, nc, hw[3][2], stride[3] = { 8, 16, 32 };
	float conf, iou, anc[3][6], *h[3];
	static struct ogx_det dets[1000];
	FILE *f;
	int nd;

	if (argc != 13) {
		fprintf(stderr, "usage: %s W H nc conf iou out.txt anchors8 anchors16 anchors32 h0 h1 h2\n", argv[0]);
		return 2;
	}
	W = atoi(argv[1]), H = atoi(argv[2]), nc = atoi(argv[3]), conf = (float)atof(argv[4]), iou = (float)atof(argv[5]);
	for (int l = 0; l < 3; l++) {
		if (sscanf(argv[7 + l], "%f,%f,%f,%f,%f,%f", &anc[l][0], &anc[l][1], &anc[l][2], &anc[l][3], &anc[l][4], &anc[l][5]) != 6)
			return 2;
		hw[l][0] = H / stride[l], hw[l][1] = W / stride[l];
		h[l] = slurp(argv[10 + l], 4L * hw[l][0] * hw[l][1] * 3 * (5 + nc));
	}
	nd = ogx_decode5_nms((const float *const *)h, hw, (const float (*)[6])anc, 3, nc, W, H, conf, iou, 100, dets, 1000);
	f = fopen(argv[6], "w");
	for (int i = 0; i < nd; i++)
		fprintf(f, "%.9g %.9g %.9g %.9g %.9g %d\n", dets[i].x1, dets[i].y1, dets[i].x2, dets[i].y2, dets[i].score, dets[i].cls);
	fclose(f);
	return 0;
}
