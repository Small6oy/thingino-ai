/*
 * ogxdec: see ogxdec.h.
 *
 * Copyright (C) 2026 Thingino Project
 * SPDX-License-Identifier: MIT
 */
#include <math.h>
#include <stdlib.h>
#include "ogxdec.h"

#define REG 16
#define PER_CLASS 100	/* kept per class, as the anchor decoder and the trainer eval */

/* l, t, r, b: sum_b b * softmax over the 16 bins of each side */
static void dfl(const float *logit, float d[4])
{
	for (int k = 0; k < 4; k++) {
		const float *l = logit + k * REG;
		float m = l[0], sum = 0.0f, acc = 0.0f;

		for (int b = 1; b < REG; b++)
			if (l[b] > m)
				m = l[b];
		for (int b = 0; b < REG; b++) {
			float e = expf(l[b] - m);

			sum += e;
			acc += (float)b * e;
		}
		d[k] = acc / sum;
	}
}

static float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }

/* a logit below this cannot reach probability p: the margin (1e-6 in p) is well above the rounding of the float
 * sigmoid, so the exact test on the sigmoid still decides every boundary case. -inf: nothing can be skipped */
static float logit_floor(float p)
{
	float q = p - 1e-6f;

	return q > 0.0f && q < 1.0f ? logf(q / (1.0f - q)) : -INFINITY;
}

/* centre/size in pixels of the anchor at (x, y) */
static void box_of(const float *logit, int x, int y, int stride, float c[4])
{
	float d[4], ax = (float)x + 0.5f, ay = (float)y + 0.5f;
	float x1, y1, x2, y2;

	dfl(logit, d);
	x1 = ax - d[0], y1 = ay - d[1], x2 = ax + d[2], y2 = ay + d[3];
	c[0] = ((x1 + x2) / 2.0f) * (float)stride;
	c[1] = ((y1 + y2) / 2.0f) * (float)stride;
	c[2] = (x2 - x1) * (float)stride;
	c[3] = (y2 - y1) * (float)stride;
}

void ogx_decode_full(const float *const box[], const float *const cls[], const int hw[][2], const int stride[],
		     int nlevels, int nc, float *out)
{
	long n = 0, N = 0;

	for (int l = 0; l < nlevels; l++)
		N += (long)hw[l][0] * hw[l][1];
	for (int l = 0; l < nlevels; l++)
		for (int y = 0; y < hw[l][0]; y++)
			for (int x = 0; x < hw[l][1]; x++, n++) {
				long p = (long)y * hw[l][1] + x;
				float c[4];

				box_of(box[l] + p * 64, x, y, stride[l], c);
				for (int k = 0; k < 4; k++)
					out[k * N + n] = c[k];
				for (int k = 0; k < nc; k++)
					out[(4 + k) * N + n] = sigmoidf(cls[l][p * nc + k]);
			}
}

struct cand {
	struct ogx_det d;
	long idx;
};

static int cmp(const void *a, const void *b)
{
	const struct cand *x = a, *y = b;

	if (x->d.score != y->d.score)
		return x->d.score < y->d.score ? 1 : -1;
	return x->idx < y->idx ? -1 : x->idx > y->idx;
}

static float iou_of(const struct ogx_det *a, const struct ogx_det *b)
{
	float iw = fminf(a->x2, b->x2) - fmaxf(a->x1, b->x1), ih = fminf(a->y2, b->y2) - fmaxf(a->y1, b->y1);
	float inter, u;

	iw = iw > 0 ? iw : 0, ih = ih > 0 ? ih : 0;
	inter = iw * ih;
	u = (a->x2 - a->x1) * (a->y2 - a->y1) + (b->x2 - b->x1) * (b->y2 - b->y1) - inter;
	return inter / (u > 1e-9f ? u : 1e-9f);
}

int ogx_decode_nms(const float *const box[], const float *const cls[], const int hw[][2], const int stride[],
		   int nlevels, int nc, float thr, float iou, struct ogx_det *dets, int max)
{
	long cap = 256, nc_ = 0, n = 0;
	struct cand *cs = malloc(sizeof(*cs) * (size_t)cap);
	int nd = 0;
	float lo = logit_floor(thr);
	/* only candidates at or above thr get the DFL decode (the filter uses the same float sigmoid
	 * compare as the reference, so the boundary cases agree) */

	if (!cs)
		return -1;
	for (int l = 0; l < nlevels; l++)
		for (int y = 0; y < hw[l][0]; y++)
			for (int x = 0; x < hw[l][1]; x++, n++) {
				long p = (long)y * hw[l][1] + x;
				const float *lg = cls[l] + p * nc;
				int best = 0;
				float c[4];

				for (int k = 1; k < nc; k++)
					if (lg[k] > lg[best])
						best = k;
				if (lg[best] < lo || sigmoidf(lg[best]) < thr)
					continue;
				if (nc_ == cap) {
					struct cand *t;

					cap *= 2;
					t = realloc(cs, sizeof(*cs) * (size_t)cap);
					if (!t) {
						free(cs);
						return -1;
					}
					cs = t;
				}
				box_of(box[l] + p * 64, x, y, stride[l], c);
				cs[nc_].d = (struct ogx_det){ c[0] - c[2] / 2.0f, c[1] - c[3] / 2.0f, c[0] + c[2] / 2.0f,
							      c[1] + c[3] / 2.0f, sigmoidf(lg[best]), best };
				cs[nc_++].idx = n;
			}
	qsort(cs, (size_t)nc_, sizeof(*cs), cmp);
	for (long i = 0; i < nc_ && nd < max; i++) {
		int keep = 1, same = 0;

		for (int j = 0; j < nd && keep; j++)
			if (dets[j].cls == cs[i].d.cls) {
				same++;
				keep = iou_of(&cs[i].d, &dets[j]) <= iou;
			}
		if (keep && same < PER_CLASS)
			dets[nd++] = cs[i].d;
	}
	free(cs);
	return nd;
}
