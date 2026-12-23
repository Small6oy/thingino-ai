/*
 * pipeline: the whole camera-side chain in ONE process, timed per stage: NV12 640x360 -> RGB 416x320 (ojzdl_resize_nv12),
 * nn_run (OGX yoloxn), anchor decode + NMS (ogxdec5). The first real consumer of nn.h.
 *   pipeline [-e cpu|nna|oracle] [-n frames] [-r fps] [-p secs] [-u] [--conf c] model.ogx frames.nv12 anchors8 anchors16 anchors32
 *   pipeline ... -d dfl [--conf c] model.ogx frames.nv12      the YOLOv9 DFL heads (box8 cls8 box16 cls16 box32 cls32, ogxdec.c)
 *   pipeline ... -d ltrb [--conf c] model.ogx frames.nv12     the anchor-free RV heads (one per stride, 1 to 3 of them, ogxdec5.c)
 * --conf: score threshold of any decode (default 0.2).
 * -r paces the frames (a detector's rate, as a detector daemon would run it; default: back to back); -p prints a report every
 * secs seconds: frames, per-stage median / worst over that interval, VmRSS / VmHWM, detections (a soak).
 * The class count comes from the heads: 3 anchors x (5 + classes) channels. -u unlinks model and frames once they are
 * read (a camera with no SD card holds them in tmpfs, i.e. RAM).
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
#include <unistd.h>
#include "nn.h"
#include "ogxdec.h"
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

static void memkb(long *rss, long *hwm)
{
	char l[128];
	FILE *f = fopen("/proc/self/status", "r");

	*rss = *hwm = -1;
	while (f && fgets(l, sizeof(l), f))
		if (!strncmp(l, "VmRSS:", 6))
			*rss = atol(l + 6);
		else if (!strncmp(l, "VmHWM:", 6))
			*hwm = atol(l + 6);
	if (f)
		fclose(f);
}

static int cmpd(const void *a, const void *b) { return (*(const double *)a > *(const double *)b) - (*(const double *)a < *(const double *)b); }

/* 64-byte aligned (the NNA/MXU3 word lanes): NULL on out of memory */
static void *alloc64(size_t n)
{
	void *p;

	return posix_memalign(&p, 64, n) ? NULL : p;
}

int main(int argc, char **argv)
{
	const char *eng = "cpu";
	int ai = 1, nfr = 60, unl = 0, dfl = 0, ltrb = 0;
	float conf = 0.2f;
	double fps = 0, every = 0;

	for (; ai < argc && argv[ai][0] == '-'; ai++)
		if (!strcmp(argv[ai], "-e") && ai + 1 < argc)
			eng = argv[++ai];
		else if (!strcmp(argv[ai], "-n") && ai + 1 < argc)
			nfr = atoi(argv[++ai]);
		else if (!strcmp(argv[ai], "-r") && ai + 1 < argc)
			fps = atof(argv[++ai]);
		else if (!strcmp(argv[ai], "-p") && ai + 1 < argc)
			every = atof(argv[++ai]);
		else if (!strcmp(argv[ai], "-u"))
			unl = 1;
		else if (!strcmp(argv[ai], "-d") && ai + 1 < argc) {
			const char *m = argv[++ai];

			if (strcmp(m, "dfl") && strcmp(m, "anchor") && strcmp(m, "ltrb"))
				return fprintf(stderr, "pipeline: -d wants anchor, dfl or ltrb\n"), 2;
			dfl = m[0] == 'd', ltrb = m[0] == 'l';
		}
		else if (!strcmp(argv[ai], "--conf") && ai + 1 < argc)
			conf = (float)atof(argv[++ai]);
		else
			break;
	if (nfr < 2 || nn_engine_open(eng))
		return fprintf(stderr, "usage: pipeline [-e engine] [-n frames] [-r fps] [-p secs] [-u] [-d anchor|dfl|ltrb] [--conf float] model.ogx frames.nv12 [a8 a16 a32]\n"), 2;
	if (dfl || ltrb) {
		if (argc - ai != 2)
			return fprintf(stderr, "usage: pipeline [-e engine] [-n frames] [-r fps] [-p secs] [-u] [-d dfl|ltrb] [--conf float] model.ogx frames.nv12\n"), 2;
	} else if (argc - ai != 5)
		return fprintf(stderr, "usage: pipeline [-e engine] [-n frames] [-r fps] [-p secs] [-u] [-d anchor] [--conf float] model.ogx frames.nv12 a8 a16 a32\n"), 2;
	struct nn *h = nn_load(argv[ai]);
	struct nn_tensor in, out[8];
	float anc[3][6];
	size_t fsz = (size_t)SW * SH * 3 / 2 + 2;
	FILE *ff = fopen(argv[ai + 1], "rb");

	if (!h || !ff || nn_inputs(h, &in, 1) != 1 || in.rank < 3)
		return fprintf(stderr, "cannot load model or frames\n"), 1;
	int no = nn_outputs(h, out, 8), W = in.dims[in.rank - 2], H = in.dims[in.rank - 3];

	if (ltrb ? no < 1 || no > 3 : no != 3 && no != 6)
		return fprintf(stderr, "need 3 anchor heads (anchor mode), 6 DFL head outputs (dfl mode) or 1 to 3 heads (ltrb mode)\n"), 1;
	if (!dfl && !ltrb) {
		if (no != 3)
			return fprintf(stderr, "anchor mode: need 3 head outputs\n"), 1;
		for (int l = 0; l < 3; l++)
			if (sscanf(argv[ai + 2 + l], "%f,%f,%f,%f,%f,%f", &anc[l][0], &anc[l][1], &anc[l][2], &anc[l][3], &anc[l][4], &anc[l][5]) != 6)
				return 2;
	} else if (dfl) {
		if (no != 6)
			return fprintf(stderr, "dfl mode: need 6 outputs (box8 cls8 box16 cls16 box32 cls32)\n"), 1;
	}
	fseek(ff, 0, SEEK_END);
	int K = (int)(ftell(ff) / (long)(fsz - 2));

	fseek(ff, 0, SEEK_SET);
	uint8_t *fr = calloc((size_t)K, fsz);

	for (int k = 0; k < K; k++)
		if (fread(fr + (size_t)k * fsz, 1, fsz - 2, ff) != fsz - 2)
			return fprintf(stderr, "short frames file\n"), 1;
	fclose(ff);
	if (unl)
		unlink(argv[ai]), unlink(argv[ai + 1]);
	float *heads[3] = { NULL, NULL, NULL }, *cls0[3] = { NULL, NULL, NULL };
	void *outs[6] = { NULL, NULL, NULL, NULL, NULL, NULL };
	int hw[3][2] = { { 0, 0 }, { 0, 0 }, { 0, 0 } }, stride[3] = { 8, 16, 32 }, nc = 0;

	if (ltrb) {		/* the stride of a head is the input's width over its own */
		for (int i = 0; i < no; i++) {
			const struct nn_tensor *t = &out[i];
			int C = t->dims[t->rank - 1];

			hw[i][0] = t->dims[t->rank - 3], hw[i][1] = t->dims[t->rank - 2], stride[i] = W / hw[i][1];
			if (t->dtype != NN_F32 || C < 6 || (nc && nc != C - 5) || hw[i][1] * stride[i] != W || hw[i][0] * stride[i] != H)
				return fprintf(stderr, "ltrb mode: output %d is %dx%dx%d: not a float (5 + classes) head of a %dx%d input\n", i, hw[i][0], hw[i][1], C, H, W), 1;
			nc = C - 5;
			if (!(outs[i] = heads[i] = alloc64(t->bytes)))
				return fprintf(stderr, "out of memory\n"), 1;
		}
	} else if (!dfl) {
		/* heads by grid size, large to small = strides 8, 16, 32 */
		int ord[3] = { 0, 1, 2 };

		for (int i = 0; i < 3; i++)
			for (int j = i + 1; j < 3; j++)
				if (out[ord[j]].dims[out[ord[j]].rank - 3] > out[ord[i]].dims[out[ord[i]].rank - 3])
					ord[i] ^= ord[j], ord[j] ^= ord[i], ord[i] ^= ord[j];

		for (int i = 0; i < 3; i++) {
			const struct nn_tensor *t = &out[ord[i]];

			if (t->dtype != NN_F32)
				return fprintf(stderr, "anchor mode: output %s is not float\n", t->name), 1;
			if (!(outs[ord[i]] = heads[i] = alloc64(t->bytes)))
				return fprintf(stderr, "out of memory\n"), 1;
			hw[i][0] = t->dims[t->rank - 3], hw[i][1] = t->dims[t->rank - 2];
		}
		int C8 = out[ord[0]].dims[out[ord[0]].rank - 1];

		nc = C8 / 3 - 5;
		if (C8 % 3 || nc < 1)
			return fprintf(stderr, "stride-8 head has %d channels: not 3 x (5 + classes)\n", C8), 1;
	} else {
		/* box8 cls8 box16 cls16 box32 cls32: group outputs by name prefix, stride from the name */
		for (int i = 0; i < no; i++) {
			if (strncmp(out[i].name, "box", 3) == 0 || strncmp(out[i].name, "cls", 3) == 0) {
				int s = atoi(out[i].name + 3);

				for (int l = 0; l < 3; l++)
					if (stride[l] == s) {
						if (strncmp(out[i].name, "box", 3) == 0) {
							if (!(heads[l] = alloc64(out[i].bytes)))
								return fprintf(stderr, "out of memory\n"), 1;
							outs[i] = heads[l];
						} else {
							if (!(cls0[l] = alloc64(out[i].bytes)))
								return fprintf(stderr, "out of memory\n"), 1;
							outs[i] = cls0[l];
							nc = out[i].dims[out[i].rank - 1];
						}
						hw[l][0] = out[i].dims[out[i].rank - 3];
						hw[l][1] = out[i].dims[out[i].rank - 2];
						break;
					}
			}
		}
		for (int l = 0; l < 3; l++)
			if (!heads[l] || !cls0[l])
				return fprintf(stderr, "dfl mode: output box%d or cls%d missing\n", stride[l], stride[l]), 1;
		for (int l = 0; l < 3; l++)
			if (W / hw[l][1] != stride[l] || H / hw[l][0] != stride[l])
				return fprintf(stderr, "dfl mode: stride-%d level grid %dx%d does not divide %dx%d\n", stride[l], hw[l][0], hw[l][1], H, W), 1;
	}

	uint8_t *rgb = alloc64(in.bytes);
	int yuv = !strcmp(in.name, "yuv");	/* a model that takes YUV says so in its input's name */

	if (!rgb)
		return fprintf(stderr, "out of memory\n"), 1;
	ojzdl_resize *rs = ojzdl_resize_create(SW, SH, W, H);
	static struct ogx_det dets[1000];
	double *t[NSTAGE], first = 0, start = now_ms(), last_rep = start;
	int nd = 0, rep_from = 0;

	for (int s = 0; s < NSTAGE; s++)
		t[s] = malloc(sizeof(double) * (size_t)nfr);
	for (int f = 0; f < nfr; f++) {
		double t0 = now_ms(), t1, t2, t3;
		const void *inp[1] = { rgb };

		if ((yuv ? ojzdl_resize_nv12_yuv : ojzdl_resize_nv12)(rs, fr + (size_t)(f % K) * fsz, rgb))
			return fprintf(stderr, "resize failed\n"), 1;
		t1 = now_ms();
		if (nn_run(h, inp, outs))
			return fprintf(stderr, "nn_run failed\n"), 1;
		t2 = now_ms();
		if (ltrb)
			nd = ogx_decode_ltrb_nms((const float *const *)heads, hw, stride, no, nc, conf, 0.45f, 100, dets, 1000);
		else if (!dfl)
			nd = ogx_decode5_nms((const float *const *)heads, hw, (const float (*)[6])anc, 3, nc, W, H, conf, 0.45f, 100, dets, 1000);
		else {
			const float *const *box = (const float *const *)heads;
			const float *const *cls = (const float *const *)cls0;

			nd = ogx_decode_nms(box, cls, hw, stride, 3, nc, conf, 0.45f, dets, 300);
		}
		t3 = now_ms();
		if (f == 0)
			first = t3 - t0;
		else
			t[0][f - 1] = t1 - t0, t[1][f - 1] = t2 - t1, t[2][f - 1] = t3 - t2, t[3][f - 1] = t3 - t0;
		if (every > 0 && f > rep_from && t3 - last_rep >= every * 1e3) {	/* interval report over frames rep_from+1 .. f */
			int k = f - rep_from;
			double v[2][2] = { { 0, 0 }, { 0, 0 } };	/* nn_run, total: median, worst */
			double *tmp = malloc(sizeof(double) * (size_t)k);
			long rss, hwm;

			for (int s = 0; s < 2; s++) {
				memcpy(tmp, &t[s ? 3 : 1][rep_from], sizeof(double) * (size_t)k);
				qsort(tmp, (size_t)k, sizeof(double), cmpd);
				v[s][0] = tmp[k / 2], v[s][1] = tmp[k - 1];
			}
			free(tmp);
			memkb(&rss, &hwm);
			printf("t=%5.0fs frames %5d (+%d)  nn_run med %6.1f max %6.1f  total med %6.1f max %6.1f ms  rss %ld hwm %ld KB  dets %d\n",
			       (t3 - start) / 1e3, f + 1, k, v[0][0], v[0][1], v[1][0], v[1][1], rss, hwm, nd);
			fflush(stdout);
			rep_from = f, last_rep = t3;
		}
		if (fps > 0) {		/* pace: frame f + 1 starts at start + (f + 1) / fps */
			double wait = start + (f + 1) * 1e3 / fps - now_ms();

			if (wait > 0) {
				struct timespec ts = { (time_t)(wait / 1e3), (long)((wait - (long)(wait / 1e3) * 1e3) * 1e6) };

				nanosleep(&ts, NULL);
			}
		}
	}
	int n = nfr - 1;
	static const char *nm[NSTAGE] = { "preprocess (NV12 -> input, resize)", "nn_run", "decode + NMS", "total" };
	if (ltrb)
		printf("ltrb decode: %d levels from stride %d, %d classes (conf %.2f, iou 0.45)\n", no, stride[0], nc, conf);
	else
		printf("%s decode: 3 levels stride 8/16/32, %d classes (conf %.2f, iou 0.45)\n", dfl ? "dfl" : "anchor", nc, conf);

	long rss, hwm;

	memkb(&rss, &hwm);
	printf("engine %s, %d frames, %d classes (frame 0, cold: %.1f ms; last frame %d detections at conf %g); rss %ld hwm %ld KB\n",
	       eng, nfr, nc, first, nd, conf, rss, hwm);
	for (int s = 0; s < NSTAGE; s++) {
		qsort(t[s], (size_t)n, sizeof(double), cmpd);
		printf("  %-34s median %6.2f  p95 %6.2f  worst %6.2f ms\n", nm[s], t[s][n / 2], t[s][n * 95 / 100], t[s][n - 1]);
	}
	nn_free(h);
	return 0;
}
