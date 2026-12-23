/*
 * ogxdec: test driver for the head decoders (one binary).
 *   ogxdec -m dfl    size|WxH nc thr iou out_full.bin out_dets.txt box0 cls0 box1 cls1 box2 cls2
 *       the YOLOv9 DFL heads (ogxdec.c): six float32 head files, HWC, strides 8/16/32; writes the full [4 + nc][N] decode and the NMS detections
 *   ogxdec -m anchor W H nc conf iou out_dets.txt anchors8 anchors16 anchors32 h0 h1 h2
 *       the anchor heads of yoloxn (ogxdec5.c): anchors "w,h,w,h,w,h"; h*: float32 head files, HWC, strides 8/16/32
 *   ogxdec -m ltrb W H nc conf iou out_dets.txt stride0 h0 [stride1 h1 ...]
 *       the anchor-free heads of the RV nets (ogxdec5.c): h*: float32 head files, HWC, one per stride (up to 4)
 * Detections are written as x1 y1 x2 y2 score cls per line.
 *
 * Copyright (C) 2026 Thingino Project
 * SPDX-License-Identifier: MIT
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ogxdec5.h"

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

static int main_dfl(int argc, char **argv)
{
	int size, W = 0, H = 0, nc, stride[3] = { 8, 16, 32 }, hw[3][2];
	float thr, iou, *box[3], *cls[3], *full;
	struct ogx_det dets[300];
	long N = 0;
	FILE *f;
	int nd;

	if (argc != 13) {
		fprintf(stderr, "usage: %s -m dfl size nc thr iou out_full.bin out_dets.txt box0 cls0 box1 cls1 box2 cls2\n", argv[0]);
		return 2;
	}
	size = atoi(argv[1]), nc = atoi(argv[2]), thr = (float)atof(argv[3]), iou = (float)atof(argv[4]);
	if (strchr(argv[1], 'x'))
		sscanf(argv[1], "%dx%d", &W, &H);	/* non-square input: WxH */
	else
		W = H = size;
	for (int l = 0; l < 3; l++) {
		hw[l][1] = W / stride[l], hw[l][0] = H / stride[l];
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

static int main_anchor(int argc, char **argv)
{
	int W, H, nc, hw[3][2], stride[3] = { 8, 16, 32 };
	float conf, iou, anc[3][6], *h[3];
	static struct ogx_det dets[1000];
	FILE *f;
	int nd;

	if (argc != 13) {
		fprintf(stderr, "usage: %s -m anchor W H nc conf iou out.txt anchors8 anchors16 anchors32 h0 h1 h2\n", argv[0]);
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

static int main_ltrb(int argc, char **argv)
{
	int W, H, nc, nl = (argc - 7) / 2, hw[4][2], stride[4];
	float conf, iou, *h[4];
	static struct ogx_det dets[1000];
	FILE *f;
	int nd;

	if (argc < 9 || argc % 2 == 0 || nl > 4) {
		fprintf(stderr, "usage: %s -m ltrb W H nc conf iou out.txt stride0 h0 [stride1 h1 ...]\n", argv[0]);
		return 2;
	}
	W = atoi(argv[1]), H = atoi(argv[2]), nc = atoi(argv[3]), conf = (float)atof(argv[4]), iou = (float)atof(argv[5]);
	if (W < 1 || H < 1 || nc < 1 || nc > 1000)
		return fprintf(stderr, "ogxdec: bad input size or class count\n"), 2;
	for (int l = 0; l < nl; l++) {
		stride[l] = atoi(argv[7 + 2 * l]);
		if (stride[l] < 1)
			return 2;
		hw[l][0] = H / stride[l], hw[l][1] = W / stride[l];
		h[l] = slurp(argv[8 + 2 * l], 4L * hw[l][0] * hw[l][1] * (5 + nc));
	}
	nd = ogx_decode_ltrb_nms((const float *const *)h, hw, stride, nl, nc, conf, iou, 100, dets, 1000);
	f = nd < 0 ? NULL : fopen(argv[6], "w");
	if (!f)
		return fprintf(stderr, "ogxdec: %s\n", nd < 0 ? "out of memory" : "cannot write the output"), 1;
	for (int i = 0; i < nd; i++)
		fprintf(f, "%.9g %.9g %.9g %.9g %.9g %d\n", dets[i].x1, dets[i].y1, dets[i].x2, dets[i].y2, dets[i].score, dets[i].cls);
	fclose(f);
	return 0;
}

int main(int argc, char **argv)
{
	if (argc > 2 && !strcmp(argv[1], "-m")) {
		/* drop "-m MODE": the mode drivers keep their old argv numbering */
		int mode_dfl = !strcmp(argv[2], "dfl"), mode_anchor = !strcmp(argv[2], "anchor"),
		    mode_ltrb = !strcmp(argv[2], "ltrb");

		if (mode_dfl || mode_anchor || mode_ltrb) {
			argv[2] = argv[0], argv += 2, argc -= 2;
			return mode_dfl ? main_dfl(argc, argv) : mode_ltrb ? main_ltrb(argc, argv) : main_anchor(argc, argv);
		}
	}
	fprintf(stderr, "usage: %s -m dfl|anchor|ltrb ... (see the top of ogxdec_main.c)\n", argv[0]);
	return 2;
}
