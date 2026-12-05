/*
 * pipeline: the whole camera-side chain in ONE process, timed per stage: NV12 640x360 -> RGB 416x320 (ojzdl_resize_nv12),
 * nn_run (OGX yoloxn), anchor decode + NMS (ogxdec5). The first real consumer of nn.h.
 *   pipeline [-e cpu|nna|oracle] [-n frames] model.ogx frames.nv12 anchors8 anchors16 anchors32
 * frames.nv12: K NV12 frames of 640x360 back to back (they are cycled). Prints median / p95 / worst per stage over the
 * timed frames (frame 0, which uploads the weights, is excluded and printed alone).
 *
 * Copyright (C) 2026 Thingino Project
 * SPDX-License-Identifier: MIT
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "nn.h"
#include "ogxdec5.h"
#include "../ojzdl/ojzdl.h"

#define SW 640
#define SH 360
#define NSTAGE 4

static double now_ms(void)
{
	struct timespec ts;

	clock_gettime(CLOCK_MONOTONIC, &ts);
	return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

static int cmpd(const void *a, const void *b) { return (*(const double *)a > *(const double *)b) - (*(const double *)a < *(const double *)b); }

int main(int argc, char **argv)
{
	const char *eng = "cpu";
	int ai = 1, nfr = 60;

	for (; ai < argc && argv[ai][0] == '-'; ai++)
		if (!strcmp(argv[ai], "-e") && ai + 1 < argc)
			eng = argv[++ai];
		else if (!strcmp(argv[ai], "-n") && ai + 1 < argc)
			nfr = atoi(argv[++ai]);
		else
			break;
	if (argc - ai != 5 || nfr < 2 || nn_engine_open(eng))
		return fprintf(stderr, "usage: pipeline [-e engine] [-n frames] model.ogx frames.nv12 a8 a16 a32\n"), 2;
	struct nn *h = nn_load(argv[ai]);
	struct nn_tensor in, out[8];
	float anc[3][6];
	size_t fsz = (size_t)SW * SH * 3 / 2 + 2;
	FILE *ff = fopen(argv[ai + 1], "rb");

	if (!h || !ff || nn_inputs(h, &in, 1) != 1 || in.rank < 3)
		return fprintf(stderr, "cannot load model or frames\n"), 1;
	int no = nn_outputs(h, out, 8), W = in.dims[in.rank - 2], H = in.dims[in.rank - 3];

	if (no != 3)
		return fprintf(stderr, "need 3 head outputs\n"), 1;
	for (int l = 0; l < 3; l++)
		if (sscanf(argv[ai + 2 + l], "%f,%f,%f,%f,%f,%f", &anc[l][0], &anc[l][1], &anc[l][2], &anc[l][3], &anc[l][4], &anc[l][5]) != 6)
			return 2;
	fseek(ff, 0, SEEK_END);
	int K = (int)(ftell(ff) / (long)(fsz - 2));

	fseek(ff, 0, SEEK_SET);
	uint8_t *fr = calloc((size_t)K, fsz);

	for (int k = 0; k < K; k++)
		if (fread(fr + (size_t)k * fsz, 1, fsz - 2, ff) != fsz - 2)
			return fprintf(stderr, "short frames file\n"), 1;
	/* heads by grid size, large to small = strides 8, 16, 32 */
	int ord[3] = { 0, 1, 2 };

	for (int i = 0; i < 3; i++)
		for (int j = i + 1; j < 3; j++)
			if (out[ord[j]].dims[out[ord[j]].rank - 3] > out[ord[i]].dims[out[ord[i]].rank - 3])
				ord[i] ^= ord[j], ord[j] ^= ord[i], ord[i] ^= ord[j];
	float *heads[3];
	void *outs[3];
	int hw[3][2];

	for (int i = 0; i < 3; i++) {
		const struct nn_tensor *t = &out[ord[i]];

		outs[ord[i]] = heads[i] = malloc(t->bytes);
		hw[i][0] = t->dims[t->rank - 3], hw[i][1] = t->dims[t->rank - 2];
	}
	uint8_t *rgb = malloc(in.bytes);
	ojzdl_resize *rs = ojzdl_resize_create(SW, SH, W, H);
	static struct ogx_det dets[1000];
	double *t[NSTAGE], first = 0;
	int nd = 0;

	for (int s = 0; s < NSTAGE; s++)
		t[s] = malloc(sizeof(double) * (size_t)nfr);
	for (int f = 0; f < nfr; f++) {
		double t0 = now_ms(), t1, t2, t3;
		const void *inp[1] = { rgb };

		if (ojzdl_resize_nv12(rs, fr + (size_t)(f % K) * fsz, rgb))
			return fprintf(stderr, "resize failed\n"), 1;
		t1 = now_ms();
		if (nn_run(h, inp, outs))
			return fprintf(stderr, "nn_run failed\n"), 1;
		t2 = now_ms();
		nd = ogx_decode5_nms((const float *const *)heads, hw, (const float (*)[6])anc, 3, 4, W, H, 0.2f, 0.45f, 100, dets, 1000);
		t3 = now_ms();
		if (f == 0)
			first = t3 - t0;
		else
			t[0][f - 1] = t1 - t0, t[1][f - 1] = t2 - t1, t[2][f - 1] = t3 - t2, t[3][f - 1] = t3 - t0;
	}
	int n = nfr - 1;
	static const char *nm[NSTAGE] = { "preprocess (NV12 -> RGB, resize)", "nn_run", "decode + NMS", "total" };

	printf("engine %s, %d frames (frame 0, cold: %.1f ms; last frame %d detections at conf 0.2)\n", eng, nfr, first, nd);
	for (int s = 0; s < NSTAGE; s++) {
		qsort(t[s], (size_t)n, sizeof(double), cmpd);
		printf("  %-34s median %6.2f  p95 %6.2f  worst %6.2f ms\n", nm[s], t[s][n / 2], t[s][n * 95 / 100], t[s][n - 1]);
	}
	nn_free(h);
	return 0;
}
