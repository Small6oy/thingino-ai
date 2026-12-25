/*
 * ogxdec5: see ogxdec5.h.
 *
 * Copyright (C) 2026 Thingino Project
 * SPDX-License-Identifier: MIT
 */
#include <math.h>
#include <stdlib.h>
#include "ogxdec5.h"

struct cand {
	struct ogx_det d;
	long idx;
};

static float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }

/* a logit below this cannot reach probability p: the margin (1e-6 in p) is well above the rounding of the float
 * sigmoid, so the exact test on the sigmoid still decides every boundary case. -inf: nothing can be skipped */
static float logit_floor(float p)
{
	float q = p - 1e-6f;

	return q > 0.0f && q < 1.0f ? logf(q / (1.0f - q)) : -INFINITY;
}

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

/* room for one more candidate: grows *cs, 0 when out of memory */
static int room(struct cand **cs, long n, long *cap)
{
	struct cand *t;

	if (n < *cap)
		return 1;
	t = realloc(*cs, sizeof(*t) * (size_t)(*cap * 2));
	if (!t)
		return 0;
	*cs = t, *cap *= 2;
	return 1;
}

/* per class NMS in score order; the kept ones, classes ascending, are then ordered by score. Frees cs. */
static int finish(struct cand *cs, long ncand, int nc, float iou, int per_class, struct ogx_det *dets, int max)
{
	struct cand *out = malloc(sizeof(*out) * (size_t)(ncand ? ncand : 1));
	long nk = 0;
	int nd = 0;

	if (!out) {
		free(cs);
		return -1;
	}
	qsort(cs, (size_t)ncand, sizeof(*cs), cmp);
	for (int c = 0; c < nc; c++) {
		long first = nk;

		for (long i = 0; i < ncand; i++) {
			int keep = 1;

			if (cs[i].d.cls != c)
				continue;
			if (nk - first >= per_class)
				break;
			for (long j = first; j < nk && keep; j++)
				keep = iou_of(&cs[i].d, &out[j].d) <= iou;
			if (keep)
				{ out[nk] = cs[i]; out[nk].idx = nk; nk++; }
		}
	}
	qsort(out, (size_t)nk, sizeof(*out), cmp);
	for (long i = 0; i < nk && nd < max; i++)
		dets[nd++] = out[i].d;
	free(out), free(cs);
	return nd;
}

int ogx_decode5_nms(const float *const h[], const int hw[][2], const float anchors[][6], int nlevels, int nc,
		    int W, int H, float conf, float iou, int per_class, struct ogx_det *dets, int max)
{
	long cap = 256, n = 0, ncand = 0;
	struct cand *cs = malloc(sizeof(*cs) * (size_t)cap);
	int no = 5 + nc;
	float lo = logit_floor(conf);

	if (!cs)
		return -1;
	for (int l = 0; l < nlevels; l++)
		for (int y = 0; y < hw[l][0]; y++)
			for (int x = 0; x < hw[l][1]; x++)
				for (int a = 0; a < 3; a++, n++) {
					const float *p = h[l] + (((long)y * hw[l][1] + x) * 3 + a) * no;
					float obj, best = p[5], score, cx, cy, bw, bh, s0, s1, s2, s3;
					int bc = 0;

					/* score = obj * class <= obj */
					if (p[4] < lo)
						continue;
					obj = sigmoidf(p[4]);
					for (int k = 1; k < nc; k++)
						if (p[5 + k] > best)
							best = p[5 + k], bc = k;
					score = obj * sigmoidf(best);
					if (!(score > conf))
						continue;
					if (!room(&cs, ncand, &cap)) {
						free(cs);
						return -1;
					}
					s0 = sigmoidf(p[0]), s1 = sigmoidf(p[1]), s2 = sigmoidf(p[2]), s3 = sigmoidf(p[3]);
					cx = (s0 * 2 - 0.5f + (float)x) * (float)W / (float)hw[l][1];
					cy = (s1 * 2 - 0.5f + (float)y) * (float)H / (float)hw[l][0];
					bw = (s2 * 2) * (s2 * 2) * anchors[l][2 * a];
					bh = (s3 * 2) * (s3 * 2) * anchors[l][2 * a + 1];
					cs[ncand].d = (struct ogx_det){ cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2, score, bc };
					cs[ncand++].idx = n;
				}
	return finish(cs, ncand, nc, iou, per_class, dets, max);
}

static float softplusf(float x) { return x > 30.0f ? x : log1pf(expf(x)); }

int ogx_decode_ltrb_nms(const float *const h[], const int hw[][2], const int stride[], int nlevels, int nc,
			float conf, float iou, int per_class, struct ogx_det *dets, int max)
{
	long cap = 256, n = 0, ncand = 0;
	struct cand *cs = malloc(sizeof(*cs) * (size_t)cap);
	float lo = logit_floor(conf);

	if (!cs)
		return -1;
	for (int l = 0; l < nlevels; l++)
		for (int y = 0; y < hw[l][0]; y++)
			for (int x = 0; x < hw[l][1]; x++, n++) {
				const float *p = h[l] + ((long)y * hw[l][1] + x) * (5 + nc), s = (float)stride[l];
				float cx = ((float)x + 0.5f) * s, cy = ((float)y + 0.5f) * s, score;
				int bc = 0;

				/* score = obj * class <= obj */
				if (p[0] < lo)
					continue;
				for (int k = 1; k < nc; k++)
					if (p[5 + k] > p[5 + bc])
						bc = k;
				score = sigmoidf(p[0]) * sigmoidf(p[5 + bc]);
				if (!(score > conf))
					continue;
				if (!room(&cs, ncand, &cap)) {
					free(cs);
					return -1;
				}
				cs[ncand].d = (struct ogx_det){ cx - softplusf(p[1]) * s, cy - softplusf(p[2]) * s,
								cx + softplusf(p[3]) * s, cy + softplusf(p[4]) * s, score, bc };
				cs[ncand++].idx = n;
			}
	return finish(cs, ncand, nc, iou, per_class, dets, max);
}
