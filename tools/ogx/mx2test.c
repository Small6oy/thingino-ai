/*
 * mx2test: conv_mxu2 against a naive int32 conv (conv_cpu's arithmetic) on random and extreme data:
 * odd shapes (ic not a multiple of 16, oc not a multiple of 4, strides, pads incl. the asymmetric
 * pad_x, 1x1, 3x3, 5x5), weights +-127, codes 0/255, padval 0..255. Built with -DOGX_MXU2 on the
 * T31 it tests the SIMD kernel; on the host the portable one.
 *
 * Copyright (C) 2026 Thingino Project
 * SPDX-License-Identifier: MIT
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "conv_mxu2.h"
#include "nnacpu.h"

static unsigned rs = 12345;
static unsigned rnd(void) { rs = rs * 1664525u + 1013904223u; return rs >> 8; }


/* The DADDS.h QSUM kernels' block, chunk and tail paths (ojzdl_pw_dadds_qs_mxu2: 4 x 32 output blocks,
 * the 16-output tail group, L1 pixel chunks; ojzdl_dw_row_dadds_qs_mxu2: two pixels per block, a last
 * odd pixel, column chunks of wide rows) against nna_requant_qsum_ref on the naive sums, including
 * lo > 0, hi = 0 (rcp 0) and outputs written into a wider tensor (qps). GUARD bytes after the
 * output must stay untouched. Returns the number of differing cases. */
#define GUARD 64
static int out_check(const char *what, const uint8_t *qb, const uint8_t *qa, int npx, int oc, int qps, int ch_off)
{
	int out_s = qps ? qps : oc;

	for (long i = 0; i < (long)npx * out_s + GUARD; i++) {
		long p = i / out_s;
		int c = (int)(i % out_s);
		uint8_t want = p < npx && (!qps || (c >= ch_off && c < ch_off + oc)) ? qa[p * oc + (qps ? c - ch_off : c)] : 0xa5;

		if (qb[i] != want) {
			printf("DIFF %s byte %ld (px %ld ch %d) got %u want %u\n", what, i, p, c, qb[i], want);
			return 1;
		}
	}
	return 0;
}

/* post table: clamp to [lo, hi] */
static const uint8_t *clamp_post(uint8_t *post, int lo, int hi)
{
	if (lo == 0 && hi == 255)
		return NULL;
	for (int u = 0; u < 256; u++)
		post[u] = (uint8_t)(u < lo ? lo : u > hi ? hi : u);
	return post;
}

static int dadds_pw_case(int ic, int oc, int npx, int x_lo, int x_hi, int lo, int hi, int qps)
{
	int w_budget = 65535 / (x_hi - x_lo), ch_off = qps ? 24 : 0, out_s = qps ? qps : oc, nbad = 0;
	int8_t *w = malloc((size_t)oc * ic);
	uint8_t *x = malloc((size_t)npx * ic), *qa = malloc((size_t)npx * oc), *qb0 = malloc((size_t)npx * out_s + GUARD + 16);
	uint8_t *qb = (uint8_t *)(((uintptr_t)qb0 + 15) & ~(uintptr_t)15), post[256];
	int32_t *S = malloc(sizeof(int32_t) * (size_t)npx * oc), *B = malloc(sizeof(int32_t) * (size_t)oc), *T = malloc(sizeof(int32_t) * (size_t)oc);
	const uint8_t *pt = clamp_post(post, lo, hi);
	struct mx2conv mc;
	struct mx2qs qs;
	char what[96];

	for (int o = 0; o < oc; o++) {
		int rem = w_budget, wsum = 0;

		for (int c = 0; c < ic; c++) {	/* spend the int16 budget: sums span up to 65535 */
			int max_a = rem / (ic - c), mag, neg;
			int8_t v = 0;

			if (max_a > 0) {
				mag = 1 + (int)(rnd() % (unsigned)(max_a > 127 ? 127 : max_a));
				neg = (o & 1) ? (c % 5 != 0) : (c % 7 == 0);
				v = (int8_t)(neg ? -mag : mag);
			}
			w[o * ic + c] = v;
			rem -= v < 0 ? -v : v;
			wsum += v;
		}
		T[o] = 150 + (int32_t)(rnd() % 350);
		B[o] = -wsum * ((x_lo + x_hi) / 2) + ((int32_t)(rnd() % 96) - 16) * T[o];
	}
	for (long i = 0; i < (long)npx * ic; i++)	/* the range ends often: the wrap is at the extremes */
		x[i] = (uint8_t)(rnd() % 4 == 0 ? (rnd() & 1 ? x_lo : x_hi) : x_lo + (int)(rnd() % (unsigned)(x_hi - x_lo + 1)));
	snprintf(what, sizeof(what), "dadds pw ic %d oc %d npx %d x [%d, %d] out [%d, %d] qps %d", ic, oc, npx, x_lo, x_hi, lo, hi, qps);
	if (mx2_prepare(&mc, w, 1, 1, oc, ic) || !mx2_qsum_safe(w, 1, oc, ic, B, T) ||
	    mx2_qsum_prepare(&qs, w, 1, oc, ic, B, T, pt, x_lo, x_hi) || !qs.fit || !qs.dadds_ok) {
		printf("%s: not on the DADDS.h path\n", what);
		exit(1);
	}
	void *sc = malloc(mx2_scratch_bytes(&mc, oc));
	struct mx2rq rq = { B, NULL, NULL, 1, T, pt, 0.0f, 0, NULL, &qs, 0 };

	mx2_conv(&mc, 1, 1, 1, 0, 0, 0, oc, ic, x, 1, npx, ic, S, sc);
	nna_requant_qsum_ref(S, npx, oc, B, T, pt, qa);
	memset(qb, 0xa5, (size_t)npx * out_s + GUARD);
	mx2_conv_lut(&mc, 1, 1, 1, 0, 0, 0, oc, ic, x, 1, npx, ic, &rq, qb + ch_off, qps, sc);
	nbad = out_check(what, qb, qa, npx, oc, qps, ch_off);
	mx2_qsum_free(&qs), mx2_free(&mc);
	free(sc), free(w), free(x), free(qa), free(qb0), free(S), free(B), free(T);
	return nbad;
}

static int dadds_dw_case(int oc, int st, int pad, int padx, int H, int W, int lo, int hi, int qps)
{
	int OH = (H + 2 * pad + padx - 3) / st + 1, OW = (W + 2 * pad + padx - 3) / st + 1, npx = OH * OW;
	int ch_off = qps ? 24 : 0, out_s = qps ? qps : oc, nbad;
	int8_t *w = malloc((size_t)9 * oc);
	uint8_t *x = malloc((size_t)H * W * oc), *qa = malloc((size_t)npx * oc), *qb0 = malloc((size_t)npx * out_s + GUARD + 16);
	uint8_t *qb = (uint8_t *)(((uintptr_t)qb0 + 15) & ~(uintptr_t)15), post[256];
	int32_t *S = malloc(sizeof(int32_t) * (size_t)npx * oc), *B = malloc(sizeof(int32_t) * (size_t)oc), *T = malloc(sizeof(int32_t) * (size_t)oc);
	const uint8_t *pt = clamp_post(post, lo, hi);
	struct mx2dw dq;
	char what[96];

	for (int o = 0; o < oc; o++) {
		int wsum = 0;

		for (int t = 0; t < 9; t++) {	/* 9 * 115 * 63 = 65205: just inside the int16 span */
			int mag = 75 + (int)(rnd() % 41), neg = (o & 1) ? (t < 7) : (t >= 8 - (o % 3));
			int8_t v = (int8_t)(neg ? -mag : mag);

			w[t * oc + o] = v;
			wsum += v;
		}
		T[o] = 160 + (int32_t)(rnd() % 340);
		B[o] = -wsum * 31 + ((int32_t)(rnd() % 96) - 16) * T[o];
	}
	for (long i = 0; i < (long)H * W * oc; i++)
		x[i] = (uint8_t)(rnd() % 4 == 0 ? (rnd() & 1 ? 0 : 63) : rnd() % 64);
	snprintf(what, sizeof(what), "dadds dw oc %d st %d pad %d+%d %dx%d out [%d, %d] qps %d", oc, st, pad, padx, H, W, lo, hi, qps);
	if (!mx2_qsum_safe(w, 9, oc, 1, B, T) || mx2_dw_prepare_qsum(&dq, w, 3, 3, oc, B, T, pt, 0, 63) || !dq.qs_fit || !dq.dadds_ok) {
		printf("%s: not on the DADDS.h path\n", what);
		exit(1);
	}
	for (int oy = 0; oy < OH; oy++)
		for (int ox = 0; ox < OW; ox++)
			for (int c = 0; c < oc; c++) {
				int32_t acc = 0;

				for (int ky = 0; ky < 3; ky++)
					for (int kx = 0; kx < 3; kx++) {
						int iy = oy * st - pad + ky, ix = ox * st - pad + kx;

						acc += (iy >= 0 && iy < H && ix >= 0 && ix < W ? x[(iy * W + ix) * oc + c] : 0) * w[(ky * 3 + kx) * oc + c];
					}
				S[(oy * OW + ox) * oc + c] = acc;
			}
	nna_requant_qsum_ref(S, npx, oc, B, T, pt, qa);
	memset(qb, 0xa5, (size_t)npx * out_s + GUARD);
	mx2_dw_lut(&dq, st, pad, padx, 0, x, H, W, oc, pt, qb + ch_off, qps);
	nbad = out_check(what, qb, qa, npx, oc, qps, ch_off);
	mx2_dw_free(&dq);
	free(w), free(x), free(qa), free(qb0), free(S), free(B), free(T);
	return nbad;
}

/* dense 3x3 through ojzdl_k3_dadds_qs_mxu2: nseg 1 spends the whole int16 span over the 9 ic taps, nseg 3 spends it
 * in every kernel row (so the whole sum does not fit and only the per-row kernel can take it); sums from the int32
 * mx2_conv path, requant by nna_requant_qsum_ref. A third of the pixels follow the signs of one output's weights, 3 x 3
 * pixels in step with its taps, so some windows reach the ends of the span (sums that wrap around int16) */
static int dadds_k3_case(int ic, int oc, int st, int pad, int padx, int padval, int H, int W, int x_lo, int x_hi, int lo, int hi,
			 int qps, int nseg)
{
	int OH = (H + 2 * pad + padx - 3) / st + 1, OW = (W + 2 * pad + padx - 3) / st + 1, npx = OH * OW;
	int ch_off = qps ? 16 : 0, out_s = qps ? qps : oc, nbad, K = 9 * ic, span = x_hi - x_lo;
	int8_t *w = malloc((size_t)K * oc);
	uint8_t *x = malloc((size_t)H * W * ic), *qa = malloc((size_t)npx * oc), *qb0 = malloc((size_t)npx * out_s + GUARD + 16);
	uint8_t *qb = (uint8_t *)(((uintptr_t)qb0 + 15) & ~(uintptr_t)15), post[256];
	int32_t *S = malloc(sizeof(int32_t) * (size_t)npx * oc), *B = malloc(sizeof(int32_t) * (size_t)oc), *T = malloc(sizeof(int32_t) * (size_t)oc);
	const uint8_t *pt = clamp_post(post, lo, hi);
	struct mx2conv mc;
	struct mx2qs qs;
	char what[128];

	for (int o = 0; o < oc; o++) {
		int wsum = 0, L = K / nseg;

		for (int sg = 0; sg < nseg; sg++) {
			int rem = 65535 / span - (int)(rnd() % 8);	/* spend each segment's span (up to 65535) */

			for (int k = 0; k < L; k++) {
				int max_a = rem / (L - k), mag, neg, kk = sg * L + k;
				int8_t v = 0;

				if (max_a > 0) {
					mag = 1 + (int)(rnd() % (unsigned)(max_a > 127 ? 127 : max_a));
					neg = (o & 1) ? (kk % 5 != 0) : (kk % 7 == 0);
					v = (int8_t)(neg ? -mag : mag);
				}
				w[((long)(kk / ic) * oc + o) * ic + kk % ic] = v;
				rem -= v < 0 ? -v : v;
				wsum += v;
			}
		}
		T[o] = (600 + (int32_t)(rnd() % 1200)) * nseg;
		B[o] = -2 * wsum * (x_lo + x_hi) + ((int32_t)(rnd() % 96) - 16) * T[o];	/* codes around -16..79 at mid-span */
	}
	for (long i = 0; i < (long)H * W * ic; i++)
		x[i] = (uint8_t)(rnd() % 4 == 0 ? (rnd() & 1 ? x_lo : x_hi) : x_lo + (int)(rnd() % (unsigned)(span + 1)));
	for (int py = 0; py < H; py++)
		for (int px = 0; px < W; px++) {
			int o = (py / 3 * 7 + px / 3) % oc, tap = py % 3 * 3 + px % 3;

			for (int i = 0; (py / 3 + px / 3) % 3 == 0 && i < ic; i++)
				x[((long)py * W + px) * ic + i] = (uint8_t)((w[((long)tap * oc + o) * ic + i] < 0) != (px / 3 % 2) ? x_lo : x_hi);
		}
	snprintf(what, sizeof(what), "dadds k3 ic %d oc %d st %d pad %d+%d (%d) %dx%d x [%d, %d] out [%d, %d] qps %d nseg %d", ic, oc, st,
		 pad, padx, padval, H, W, x_lo, x_hi, lo, hi, qps, nseg);
	if (mx2_prepare(&mc, w, 3, 3, oc, ic) || !mx2_qsum_safe(w, 9, oc, ic, B, T) ||
	    mx2_qsum_prepare(&qs, w, 9, oc, ic, B, T, pt, x_lo, x_hi) || !qs.fit || !qs.dadds_ok || qs.taps != 9 || qs.nseg != nseg) {
		printf("%s: not on the DADDS.h path (fit %d dadds %d nseg %d)\n", what, qs.fit, qs.dadds_ok, qs.nseg);
		exit(1);
	}
	void *sc = malloc(mx2_scratch_bytes(&mc, oc));
	struct mx2rq rq = { B, NULL, NULL, 1, T, pt, 0.0f, 0, NULL, &qs, 0 };

	mx2_conv(&mc, 3, 3, st, pad, padx, x_lo, oc, ic, x, H, W, ic, S, sc);
	nna_requant_qsum_ref(S, npx, oc, B, T, pt, qa);
	memset(qb, 0xa5, (size_t)npx * out_s + GUARD);
	mx2_conv_lut(&mc, 3, 3, st, pad, padx, x_lo, oc, ic, x, H, W, ic, &rq, qb + ch_off, qps, sc);
	nbad = out_check(what, qb, qa, npx, oc, qps, ch_off);
	mx2_qsum_free(&qs), mx2_free(&mc);
	free(sc), free(w), free(x), free(qa), free(qb0), free(S), free(B), free(T);
	return nbad;
}

/* where the 16-bit fit ends: x in [0, 127], so a channel spans 127 * sum|w|: 516 * 127 = 65532 fits, 517 * 127 does not. The whole
 * sum decides between nseg 1 and 3, the largest kernel row between nseg 3 and not taken */
static int dadds_k3_limit(void)
{
	static const struct { int row[3], ok, nseg; } c[] = {
		{ { 172, 172, 172 }, 1, 1 }, { { 172, 172, 173 }, 1, 3 }, { { 516, 516, 516 }, 1, 3 },
		{ { 517, 0, 0 }, 0, 0 }, { { 0, 517, 0 }, 0, 0 }, { { 0, 0, 517 }, 0, 0 },
	};
	enum { IC = 16, OC = 32 };
	int bad = 0;

	for (size_t k = 0; k < sizeof(c) / sizeof(*c); k++) {
		int8_t w[9 * OC * IC] = { 0 };
		int32_t B[OC] = { 0 }, T[OC];
		struct mx2qs qs;

		for (int o = 0; o < OC; o++)
			T[o] = 1000;
		for (int r = 0; r < 3; r++)		/* only output 17 is near the limit */
			for (int left = c[k].row[r], i = 0; left > 0; i++) {
				int m = left > 100 ? 100 : left, tap = r * 3 + i % 3;

				w[(tap * OC + 17) * IC + i / 3] = (int8_t)(i & 1 ? -m : m), left -= m;
			}
		if (mx2_qsum_prepare(&qs, w, 9, OC, IC, B, T, NULL, 0, 127) || !qs.fit || qs.dadds_ok != c[k].ok || (c[k].ok && qs.nseg != c[k].nseg)) {
			printf("dadds k3 limit, rows %d %d %d: taken %d nseg %d, want %d %d\n", c[k].row[0], c[k].row[1], c[k].row[2], qs.dadds_ok, qs.nseg,
			       c[k].ok, c[k].nseg);
			bad++;
		}
		mx2_qsum_free(&qs);
	}
	return bad;
}

static int dadds_shapes_test(int *ncases)
{
	/* output ranges: full, lo > 0, hi = 0 (rcp 0: every output 0) */
	static const int los[] = { 0, 13, 0 }, his[] = { 255, 211, 0 };
	static const int pw_ics[] = { 16, 32, 64, 96 }, pw_ocs[] = { 16, 32, 48, 64, 96 };
	/* npx: one block, blocks + a 1..3 pixel tail, and enough for L1 chunks (npx * ic > 16384) */
	static const int pw_npx[] = { 4, 37, 302, 1031 };
	/* the 16-output tail after 2, 3 and 4 pairs of 32-output groups (co 80, 112, 144); L1 chunks of 4 and 2 blocks
	 * (ci 256, 512; ci 16..96 above take chunks of 64 down to 10 blocks), 1 block only as a remainder */
	static const int pw_more[][3] = { { 32, 80, 302 }, { 64, 112, 302 }, { 16, 144, 1031 }, { 256, 48, 302 }, { 512, 48, 131 },
	                                  { 256, 80, 70 } };
	static const int dw_ocs[] = { 16, 32, 48, 64 };
	/* W: odd and even output widths; 101 and 260: rows over 16 KB at oc 64, 48 and 32 (column chunks) */
	static const int dw_ws[] = { 13, 14, 101, 260 };
	/* oc, W (pad 1): output rows of 1 pixel (W 1, both strides) and 2 pixels (W 3, 4 at stride 2); oc 704 and 720
	 * at stride 2: column chunks of 2 pixels */
	static const int dw_more[][2] = { { 16, 1 }, { 16, 3 }, { 32, 4 }, { 704, 9 }, { 720, 8 } };
	int nbad = 0, n = 0;

	if (getenv("OGX_NODADDS"))
		printf("mx2test: OGX_NODADDS is set, so the DADDS.h shapes below test the fallback, not the DADDS.h kernels\n");

	for (size_t a = 0; a < sizeof(pw_ics) / sizeof(*pw_ics); a++)
		for (size_t b = 0; b < sizeof(pw_ocs) / sizeof(*pw_ocs); b++)
			for (size_t c = 0; c < sizeof(pw_npx) / sizeof(*pw_npx); c++)
				for (int r = 0; r < 3; r++, n++) {
					int x_lo = r == 1 ? 5 : 0, x_hi = r == 1 ? 70 : 63;

					nbad += dadds_pw_case(pw_ics[a], pw_ocs[b], pw_npx[c], x_lo, x_hi, los[r], his[r], (n % 4 == 3) ? pw_ocs[b] + 40 : 0);
				}
	for (size_t a = 0; a < sizeof(dw_ocs) / sizeof(*dw_ocs); a++)
		for (int st = 1; st <= 2; st++)
			for (size_t b = 0; b < sizeof(dw_ws) / sizeof(*dw_ws); b++)
				for (int r = 0; r < 3; r++, n++) {
					int pad = (n % 3) ? 1 : 0, padx = pad ? 0 : 1, H = dw_ws[b] > 100 ? 5 : 9;

					nbad += dadds_dw_case(dw_ocs[a], st, pad, padx, H, dw_ws[b], los[r], his[r], (n % 4 == 3) ? dw_ocs[a] + 40 : 0);
				}
	for (size_t a = 0; a < sizeof(pw_more) / sizeof(*pw_more); a++)
		for (int r = 0; r < 3; r++, n++)
			nbad += dadds_pw_case(pw_more[a][0], pw_more[a][1], pw_more[a][2], 0, 63, los[r], his[r], r == 1 ? pw_more[a][1] + 40 : 0);
	for (size_t a = 0; a < sizeof(dw_more) / sizeof(*dw_more); a++)
		for (int st = 1; st <= 2; st++)
			for (int r = 0; r < 3; r++, n++)
				nbad += dadds_dw_case(dw_more[a][0], st, 1, 0, 4, dw_more[a][1], los[r], his[r], r == 2 ? dw_more[a][0] + 40 : 0);
	/* dense 3x3: ic, oc (32-output pairs: 1..4), both strides, symmetric and bottom/right padding, pixel tails
	 * (npx % 4 != 0, also blocks that straddle output rows), bands of several rows and of one (rows over 16 KB:
	 * ic 128 x W 140), both segment modes, a padding code inside the range (x_lo 5), aligned channel offsets */
	static const int k3_ics[] = { 16, 32, 64, 128 }, k3_ocs[] = { 32, 64, 96, 128 };
	static const int k3_hw[][2] = { { 5, 7 }, { 9, 13 }, { 14, 24 }, { 3, 140 } };
	for (size_t a = 0; a < sizeof(k3_ics) / sizeof(*k3_ics); a++)
		for (size_t b = 0; b < sizeof(k3_ocs) / sizeof(*k3_ocs); b++)
			for (int st = 1; st <= 2; st++)
				for (size_t c = 0; c < sizeof(k3_hw) / sizeof(*k3_hw); c++)
					for (int sg = 1; sg <= 3; sg += 2, n++) {
						int r = n % 3, pad = (n % 5) ? 1 : 0, padx = pad ? 0 : 1, x_lo = (n % 7 == 3) ? 5 : 0;

						nbad += dadds_k3_case(k3_ics[a], k3_ocs[b], st, pad, padx, x_lo, k3_hw[c][0], k3_hw[c][1], x_lo,
								      x_lo ? 70 : 63, los[r], his[r], (n % 4 == 3) ? k3_ocs[b] + 32 : 0, sg);
					}
	/* fewer than 4 output pixels, one column, padding 2, on both sides and more below / right, none; a padding code inside the
	 * range; an output stride the kernel does not take (the int32 path must do it) */
	static const struct { int st, pad, padx, H, W, qx; } odd[] = {
		{ 1, 0, 0, 3, 3, 0 }, { 1, 0, 0, 5, 3, 0 }, { 1, 0, 0, 3, 5, 32 }, { 1, 1, 0, 1, 1, 0 }, { 1, 1, 0, 7, 1, 0 }, { 2, 1, 1, 6, 6, 0 },
		{ 1, 2, 0, 5, 6, 32 }, { 2, 2, 0, 7, 5, 0 }, { 1, 0, 0, 9, 11, 0 }, { 2, 0, 0, 9, 11, 0 }, { 1, 1, 0, 6, 7, 40 },
	};
	for (size_t k = 0; k < sizeof(odd) / sizeof(*odd); k++)
		for (int sg = 1; sg <= 3; sg += 2, n++)
			nbad += dadds_k3_case(32, 64, odd[k].st, odd[k].pad, odd[k].padx, 9, odd[k].H, odd[k].W, 3, 66, 0, 63, odd[k].qx ? 64 + odd[k].qx : 0, sg);
	nbad += dadds_k3_limit(), n += 6;
	*ncases = n;
	return nbad;
}

/* mx2_requant_lut (float clamp + cvt.w.s, unrolled) against nna_requant_silu on random sums, biases, scales (incl. values
 * far outside the table domain) and random tables */
static int rq_test(int cases)
{
	static uint8_t lut[NNA_SILU_LUT];
	int bad = 0;

	for (int n = 0; n < cases; n++) {
		int16_t raw[64];
		struct nna_silu tb;
		int npx = 1 + rnd() % 40, noc = 1 + rnd() % 70;
		int32_t *S = malloc(sizeof(int32_t) * (size_t)npx * noc), B[70];
		float Fl[70];
		uint8_t *a = malloc((size_t)npx * noc), *b = malloc((size_t)npx * noc);
		int mag = rnd() % 6;

		for (int i = 0; i < 32; i++)
			raw[32 + i] = (int16_t)(rnd() % 30000 - 2000), raw[i] = (int16_t)(rnd() % 8000 - 3000);
		nna_silu_load(&tb, raw);
		nna_silu_lut(&tb, lut);
		for (int c = 0; c < noc; c++) {
			B[c] = (int32_t)(rnd() % 200000) - 100000;
			Fl[c] = (float)(1 + rnd() % 100000) / 100000.0f * (mag == 0 ? 0.001f : mag == 1 ? 0.02f : mag == 2 ? 1.0f : mag == 3 ? 300.0f : mag == 4 ? 1e-12f : 1e9f);
		}
		for (long i = 0; i < (long)npx * noc; i++)
			S[i] = (int32_t)(rnd() % 4 ? (int)(rnd() % 400000) - 200000 : (int)(rnd() << 8) >> (rnd() % 8));
		for (long i = 0; i < (long)npx * noc; i += 5)	/* |S + B| beyond 2^24: int -> float rounds */
			S[i] = (int32_t)(((unsigned)rnd() << 8) ^ rnd());
		if (n & 1)	/* aim sums at x = k + 0.5 (rounding ties), +-2 codes, incl. huge V when Fl is tiny */
			for (long i = 0; i < (long)npx * noc; i++) {
				int c = (int)(i % noc);
				double h = (double)(rnd() % 33000) - 100.5 + (rnd() % 8 == 0 ? 0.0 : (double)(rnd() % 2) * 0.0), V = h / Fl[c] - B[c];

				if (V > -2.0e9 && V < 2.0e9)
					S[i] = (int32_t)V + (int32_t)(rnd() % 5) - 2;
			}
		nna_requant_silu(S, npx, noc, B, Fl, &tb, a);
		mx2_requant_lut(S, npx, noc, B, Fl, lut, b);
		if (memcmp(a, b, (size_t)npx * noc)) {
			printf("DIFF requant case %d (noc %d mag %d)\n", n, noc, mag);
			bad++;
		}
		free(S), free(a), free(b);
	}
	printf("mx2test: requant %d cases, %d differ\n", cases, bad);
	return bad;
}

/* nna_requant_qsum (float reciprocal + exact remainder) against the 64-bit definition: random sums, B and T, sums
 * aimed at the multiples of T (the floor edges) and at the clamp, 32-bit overflow included */
static int qsum_test(int cases)
{
	int bad = 0;

	for (int n = 0; n < cases * 40; n++) {
		enum { NC = 16, NP = 64 };
		int32_t S[NP * NC], B[NC], T[NC];
		uint8_t a[NP * NC], b[NP * NC], post[256];
		int wide = n % 7 == 0;

		for (int c = 0; c < NC; c++) {
			int sh = rnd() % 26;

			T[c] = 1 + (int32_t)(rnd() % (1u << sh));
			B[c] = (int32_t)((((unsigned)rnd() << 8) ^ rnd()) >> (wide ? 0 : 6 + rnd() % 8)) * (rnd() & 1 ? 1 : -1);
		}
		for (int p = 0; p < NP; p++)
			for (int c = 0; c < NC; c++) {
				int64_t k = (int64_t)(rnd() % 700) - 350, r = k * T[c] + (rnd() % 3) - 1;	/* r = 4 S + B near a multiple of T */

				S[p * NC + c] = p % 4 == 0 ? (int32_t)(((unsigned)rnd() << 8) ^ rnd()) >> (rnd() % 28) : (int32_t)((r - B[c]) / 4);
			}
		for (int i = 0; i < 256; i++)
			post[i] = (uint8_t)rnd();
		nna_requant_qsum_ref(S, NP, NC, B, T, n & 1 ? post : NULL, a);
		nna_requant_qsum(S, NP, NC, B, T, n & 1 ? post : NULL, b);
		if (memcmp(a, b, sizeof(a))) {
			printf("DIFF qsum case %d\n", n);
			bad++;
		}
	}
	printf("qsum requant: %d cases, %d differ\n", cases * 40, bad);
	return bad;
}

/* the fused depthwise conv + requant against mx2_dw + mx2_requant_lut: kernels 1..5, strides, pads (asymmetric too), extreme data */
static int dw_test(int cases)
{
	static uint8_t lut[NNA_SILU_LUT];
	int bad = 0, done = 0;

	for (int n = 0; n < cases; n++) {
		static const int ks[] = { 1, 3, 3, 3, 5, 7 }, ocs[] = { 16, 16, 32, 48, 64, 128 };
		int kh = ks[rnd() % 6], kw = rnd() % 4 ? kh : ks[rnd() % 6], oc = ocs[rnd() % 6], stride = 1 + rnd() % 2;
		int pad = kh > 1 ? (int)(rnd() % 3) : 0, px = kh > 1 && rnd() % 3 == 0 ? 1 : 0;
		int H = 1 + rnd() % 14, W = 1 + rnd() % 14, ps = oc + (rnd() % 4 == 0 ? 16 : 0), padval = rnd() % 4 ? (int)(rnd() % 256) : (rnd() & 1 ? 0 : 255);
		int mode = rnd() % 4;

		if (kw != kh && pad >= kw)
			pad = 0;
		if (H + 2 * pad + px < kh || W + 2 * pad + px < kw)
			continue;
		int OH = (H + 2 * pad + px - kh) / stride + 1, OW = (W + 2 * pad + px - kw) / stride + 1;
		int8_t *w = malloc((size_t)kh * kw * oc);
		uint8_t *x = malloc((size_t)H * W * ps), *qa = malloc((size_t)OH * OW * oc), *qb = malloc((size_t)OH * OW * oc);
		int32_t *S = malloc(sizeof(int32_t) * (size_t)OH * OW * oc), *B = malloc(sizeof(int32_t) * (size_t)oc);
		float *Fl = malloc(sizeof(float) * (size_t)oc), mag = rnd() % 3 == 0 ? 0.002f : rnd() % 2 ? 0.02f : 0.3f;

		for (long i = 0; i < (long)kh * kw * oc; i++)
			w[i] = mode == 0 ? (int8_t)((int)(rnd() % 255) - 127) : mode == 1 ? (rnd() & 1 ? 127 : -127) : mode == 2 ? 127 : -127;
		for (long i = 0; i < (long)H * W * ps; i++)
			x[i] = mode == 0 ? (uint8_t)rnd() : mode == 1 ? (rnd() & 1 ? 255 : 0) : mode == 2 ? 0 : 255;
		if (mode == 2)
			padval = 0;
		if (mode == 3)
			padval = 255;
		for (int i = 0; i < NNA_SILU_LUT; i++)
			lut[i] = (uint8_t)rnd();
		for (int o = 0; o < oc; o++)
			B[o] = (int32_t)(rnd() % 20000) - 10000, Fl[o] = (float)(1 + rnd() % 1000) / 1000.0f * mag;
		mx2_dw(w, kh, kw, stride, pad, px, padval, oc, x, H, W, ps, S);
		mx2_requant_lut(S, OH * OW, oc, B, Fl, lut, qa);
		struct mx2dw d;

		if (mx2_dw_prepare(&d, w, kh, kw, oc, B, Fl)) {
			printf("dw prepare failed\n");
			return 1;
		}
		mx2_dw_lut(&d, stride, pad, px, padval, x, H, W, ps, lut, qb, 0);
		if (memcmp(qa, qb, (size_t)OH * OW * oc)) {
			printf("DIFF dw case %d: %dx%d/%d pad %d+%d oc %d on %dx%d ps %d padval %d mode %d\n", n, kh, kw, stride, pad, px, oc, H, W, ps, padval, mode);
			bad++;
		}
		{	/* the fitted stage 2 (vector path, the lane permutation folded into the narrowing): byte-equal to mx2_requant_lut on the same table */
			static uint8_t flut[NNA_SILU_LUT];
			struct nna_silu tb;
			uint8_t *qc0 = malloc((size_t)OH * OW * oc + 32), *qc = (uint8_t *)(((uintptr_t)qc0 + 15) & ~(uintptr_t)15);
			int dy = (n & 1) ? 1020 : 1024;	/* 1020 gives anc=1 (yoloxn), 1024 gives anc=0 */

			for (int i = 0; i < 32; i++)
				tb.dy[i] = (int16_t)dy, tb.y[i] = (int16_t)(dy * i);
			nna_silu_lut(&tb, flut);
			d.amul = mx2_fit_requant(flut, dy, &d.anc);
			mx2_requant_lut(S, OH * OW, oc, B, Fl, flut, qa);
			mx2_dw_lut(&d, stride, pad, px, padval, x, H, W, ps, flut, qc, 0);
			if (d.amul == 0.0f || memcmp(qa, qc, (size_t)OH * OW * oc)) {
				printf("DIFF dw fitted case %d: %dx%d/%d pad %d+%d oc %d on %dx%d ps %d padval %d mode %d (dy %d anc %d amul %g)\n", n, kh, kw, stride, pad, px, oc, H, W, ps, padval, mode, dy, d.anc, d.amul);
				bad++;
			}
			free(qc0);
		}
		{
			int32_t *Tq = malloc(sizeof(int32_t) * (size_t)oc);
			uint8_t post[256];

			for (int i = 0; i < 256; i++)
				post[i] = (uint8_t)rnd();
			for (int o = 0; o < oc; o++)
				Tq[o] = 1 + (int32_t)(rnd() % (1u << (rnd() % 22))), B[o] = (int32_t)(rnd() % 2000000) - 1000000;
			if (mx2_qsum_safe(w, kh * kw, oc, 1, B, Tq)) {
				struct mx2dw dq;
				const uint8_t *pt = (n & 1) ? post : NULL;

				if (mx2_dw_prepare_qsum(&dq, w, kh, kw, oc, B, Tq, pt, 0, 255)) {
					printf("dw qsum prepare failed\n");
					return 1;
				}
				nna_requant_qsum_ref(S, OH * OW, oc, B, Tq, pt, qa);
				mx2_dw_lut(&dq, stride, pad, px, padval, x, H, W, ps, pt, qb, 0);
				if (memcmp(qa, qb, (size_t)OH * OW * oc)) {
					printf("DIFF dw qsum case %d: %dx%d/%d pad %d+%d oc %d on %dx%d\n", n, kh, kw, stride, pad, px, oc, H, W);
					bad++;
				}
				mx2_dw_free(&dq);
			}
			free(Tq);
		}
		done++;
		mx2_dw_free(&d), free(w), free(x), free(qa), free(qb), free(S), free(B), free(Fl);
	}
	printf("mx2test: fused depthwise %d cases, %d differ\n", done, bad);
	return bad;
}

/* the fitted stage 2 of the table requant (vector path on the MXU2): the slopes of yoloxn's tables that fit (1020 is 99 of its 111 convs), every t in
 * -1 .. 32767 through mx2_requant_fit with Fl = 1, B = 0 so that t = S; and a table that cannot fit (y[5] off by one), which must stay on the LUT */
static int fit_test(void)
{
	static const int ds[] = { 1020, 809, 877, 154, 735, 1024, 500 };
	static uint8_t lut[NNA_SILU_LUT];
	int bad = 0, cases = 0;
	enum { NPX = 32769, OC = 32 };
	int32_t *S = malloc(sizeof(int32_t) * NPX * OC), B[OC] = { 0 };
	uint8_t *q0 = malloc(NPX * OC + 32), *q = (uint8_t *)(((uintptr_t)q0 + 15) & ~(uintptr_t)15);
	float Fl[OC];

	for (int c = 0; c < OC; c++)
		Fl[c] = 1.0f;
	for (int c = 0; c < NPX * OC; c++)
		S[c] = c / OC - 1;
	for (size_t k = 0; k < sizeof ds / sizeof *ds; k++)
		for (int pert = 0; pert < 2; pert++) {
			struct nna_silu tb;
			float a;
			int anc;

			for (int i = 0; i < 32; i++)
				tb.dy[i] = (int16_t)ds[k], tb.y[i] = (int16_t)(ds[k] * i);
			if (pert)
				tb.y[5]++;
			nna_silu_lut(&tb, lut);
			a = mx2_fit_requant(lut, ds[k], &anc);
			for (int noc = 16; noc <= OC; noc += 16)
				for (int off = 0; off < 2; off++) {	/* off 1: q unaligned, must fall back to the LUT */
					uint8_t *qq = q + off;
					long nd = 0;

					memset(q, 0xaa, NPX * OC + 16);
					for (int p = 0; p < NPX; p++)	/* rows of noc: S holds t = p - 1 in every channel */
						mx2_requant_fit(S + (long)p * OC, 1, noc, B, Fl, lut, a, anc, qq + (long)p * noc);
					for (int p = 0; p < NPX; p++)
						for (int c = 0; c < noc; c++)
							nd += qq[(long)p * noc + c] != lut[p];
					{	/* sums far outside the table domain, and around the clamp edges (t rounds to 32767 / 32768) */
						static const int32_t ex[] = { -2147483647 - 1, -1073741824, -100000, -1000, -2, -1, 0, 1, 32766, 32767, 32768, 32769, 40000, 100000, 1073741823, 2147483647 };

						for (size_t e = 0; e < sizeof ex / sizeof *ex; e++) {
							int32_t Sx[32];
							uint8_t qx[32 + 16] __attribute__((aligned(16)));
							int tt = (int)(ex[e] < -1 ? -1 : ex[e] > 32767 ? 32767 : ex[e]);

							for (int c = 0; c < 32; c++)
								Sx[c] = ex[e];
							memset(qx, 0xaa, sizeof qx);
							mx2_requant_fit(Sx, 1, noc, B, Fl, lut, a, anc, qx + off);
							for (int c = 0; c < noc; c++)
								if (qx[off + c] != lut[tt + 1]) {
									nd++;
									if (nd < 4)
										printf("  extra S %d: got %u want %u\n", (int)ex[e], qx[off + c], lut[tt + 1]);
									break;
								}
						}
					}
					if (nd) {
						printf("DIFF fit d %d pert %d noc %d off %d (amul %.9g): %ld bytes\n", ds[k], pert, noc, off, a, nd);
						bad++;
					}
					cases++;
				}
			if (pert && a != 0.0f) {
				printf("fit accepted a table it does not match (d %d)\n", ds[k]);
				bad++;
			}
			if (!pert && a == 0.0f && ds[k] != 735 && ds[k] != 500 && ds[k] != 1024)
				printf("note: d %d did not fit\n", ds[k]);
		}
	free(S), free(q0);
	printf("mx2test: fitted stage 2 %d cases, %d differ\n", cases, bad);
	return bad;
}

/* the average pool against the scalar definition (ogx.c): q = (sum + n / 2) / n */
static int ap_test(int cases)
{
	int bad = 0, done = 0;

	for (int n = 0; n < cases; n++) {
		static const int ks[] = { 1, 2, 2, 2, 4 }, cs[] = { 16, 32, 48, 64, 128 };
		int k = ks[rnd() % 5], kw = rnd() % 3 ? k : ks[rnd() % 5], C = cs[rnd() % 5], s = 1 + rnd() % 2, H = k + rnd() % 12, W = kw + rnd() % 12;
		int OH = (H - k) / s + 1, OW = (W - kw) / s + 1, nn = k * kw;
		uint8_t *x0 = malloc((size_t)H * W * C + 32), *y0 = malloc((size_t)OH * OW * C + 32), *r = malloc((size_t)OH * OW * C);
		uint8_t *x = (uint8_t *)(((uintptr_t)x0 + 15) & ~(uintptr_t)15), *y = (uint8_t *)(((uintptr_t)y0 + 15) & ~(uintptr_t)15);
		int mode = rnd() % 3;

		if (nn > 16 || (nn & (nn - 1)))
			goto next;
		for (long i = 0; i < (long)H * W * C; i++)
			x[i] = mode == 0 ? (uint8_t)rnd() : mode == 1 ? 255 : (rnd() & 1 ? 255 : 0);
		for (int oy = 0; oy < OH; oy++)
			for (int ox = 0; ox < OW; ox++)
				for (int c = 0; c < C; c++) {
					int a = nn / 2;

					for (int ky = 0; ky < k; ky++)
						for (int kx = 0; kx < kw; kx++)
							a += x[(((long)oy * s + ky) * W + ox * s + kx) * C + c];
					r[((long)oy * OW + ox) * C + c] = (uint8_t)(a / nn);
				}
		memset(y, 0x55, (size_t)OH * OW * C);
		if (mx2_avgpool(x, H, W, C, k, kw, s, y) == 0) {
			done++;
			if (memcmp(y, r, (size_t)OH * OW * C)) {
				printf("DIFF avgpool %dx%d/%d C %d on %dx%d mode %d\n", k, kw, s, C, H, W, mode);
				bad++;
			}
		}
next:
		free(x0), free(y0), free(r);
	}
	printf("mx2test: avgpool %d cases (%d on the vector path), %d differ\n", cases, done, bad);
	return bad;
}

/* the 5x5/1 pad 2 max pool against nna_maxpool5, unsigned extremes included (the vector path biases bytes by 0x80) */
static int mp_test(int cases)
{
	int bad = 0, done = 0;

	for (int n = 0; n < cases; n++) {
		static const int cs[] = { 16, 32, 48, 64, 128 };
		int C = cs[rnd() % 5], H = 1 + rnd() % 14, W = 1 + rnd() % 14, mode = rnd() % 4;
		size_t sz = (size_t)H * W * C;
		uint8_t *x0 = malloc(sz + 32), *y0 = malloc(sz + 32), *r = malloc(sz), *tmp = malloc(sz);
		uint8_t *x = (uint8_t *)(((uintptr_t)x0 + 15) & ~(uintptr_t)15), *y = (uint8_t *)(((uintptr_t)y0 + 15) & ~(uintptr_t)15);

		for (size_t i = 0; i < sz; i++)
			x[i] = mode == 0 ? (uint8_t)rnd() : mode == 1 ? (rnd() & 1 ? 255 : 0) : mode == 2 ? (uint8_t)(127 + rnd() % 3) : (uint8_t)(rnd() % 2 ? 128 : 127);
		nna_maxpool5(x, H, W, C, r);
		memset(y, 0x55, sz);
		if (mx2_maxpool5(x, H, W, C, tmp, y) == 0) {
			done++;
			if (memcmp(y, r, sz)) {
				printf("DIFF maxpool5 C %d on %dx%d mode %d\n", C, H, W, mode);
				bad++;
			}
		}
		free(x0), free(y0), free(r), free(tmp);
	}
	printf("mx2test: maxpool5 %d cases (%d on the vector path), %d differ\n", cases, done, bad);
	return bad;
}

/* elementwise add (AVERU / AVEU / DOTPS.w + V_TRUNC) against nna_add_ref over all 65,536 byte pairs + odd lengths */
static int add_test(void)
{
	static const int32_t specs[][4] = {
		/* yoloxn 7 ADDs */
		{ 255, 255, -4161600, 32640 },
		{ 255, 255, -4094663, 32115 },
		{ 255, 246, -3103223, 24339 },
		{ 255, 255, -4157520, 32608 },
		{ 255, 255, -3680798, 28869 },
		/* yolov9-t representative ADDs */
		{ 255, 137, -2724042, 21241 },
		{ 253, 255, -2912417, 22826 },
		{ 255, 205, -2717202, 21233 },
		{ 221, 255, -2834512, 22165 },
		{ 255, 198, -2542747, 19927 },
		/* AVEU case: floor((a + b) / 2) */
		{ 255, 255, -4177920, 32640 },
	};
	uint8_t *a = malloc(65536 + 32), *b = malloc(65536 + 32), *ref = malloc(65536 + 32), *out = malloc(65536 + 32);
	int bad = 0, fitted = 0;

	for (int i = 0; i < 65536; i++)
		a[i] = (uint8_t)(i >> 8), b[i] = (uint8_t)i;
	for (size_t k = 0; k < sizeof(specs) / sizeof(*specs); k++) {
		struct mx2add ad;
		int wa = specs[k][0], wb = specs[k][1];
		int32_t B = specs[k][2], T = specs[k][3];

		if (!mx2_add_fit(&ad, wa, wb, B, T)) {
			printf("DIFF add_test spec %zu did not fit\n", k);
			bad++;
			continue;
		}
		fitted++;
		nna_add_ref(a, b, 65536, wa, wb, B, T, ref);
		mx2_add_apply(&ad, a, b, 65536, out);
		if (memcmp(ref, out, 65536)) {
			printf("DIFF add_test spec %zu mode %d (65536 pairs)\n", k, ad.mode);
			bad++;
		}
		for (int len = 1; len <= 193; len += 16) {	/* odd lengths + unaligned offsets */
			int off = len & 7;

			memset(out, 0xaa, (size_t)len + 16);
			mx2_add_apply(&ad, a + off, b + off, len, out + off);
			if (memcmp(ref + off, out + off, (size_t)len)) {
				printf("DIFF add_test spec %zu len %d off %d\n", k, len, off);
				bad++;
				break;
			}
		}
	}
	printf("mx2test: add %zu cases (%d fitted), %d differ\n", sizeof(specs) / sizeof(*specs), fitted, bad);
	free(a), free(b), free(ref), free(out);
	return bad;
}

/* exact vector 32-segment nna_silu (rq_silu16 / rq_silu8) over all 32,769 t values + random sums against nna_requant_silu */
static int silu_vec_test(void)
{
	static const int ocs[] = { 16, 24, 32, 48 };
	int bad = 0, cases = 0;

	for (int kind = 0; kind < 4; kind++) {
		int16_t raw[64];
		struct nna_silu tb;
		struct mx2silu sv;

		for (int i = 0; i < 32; i++) {
			if (kind == 0) {	/* curved SiLU-like (negative y near 0, non-uniform positive slopes) */
				raw[32 + i] = (int16_t)(i < 4 ? -350 + i * 80 : (i - 3) * 850);
				raw[i] = (int16_t)(i < 4 ? 80 + i * 120 : 600 + (i & 3) * 110);
			} else if (kind == 1) {	/* yoloxn non-fitting constant-dy table (dy=735, jittered y) */
				raw[32 + i] = (int16_t)(i * 735 + (i % 3 ? 6 : 0));
				raw[i] = 735;
			} else if (kind == 2) {	/* large negative & positive slopes */
				raw[32 + i] = (int16_t)(i * 900 - 4000);
				raw[i] = (int16_t)(900 + ((i * 37) & 255) - 128);
			} else {		/* random table */
				raw[32 + i] = (int16_t)(rnd() % 30000 - 2000);
				raw[i] = (int16_t)(rnd() % 8000 - 3000);
			}
		}
		nna_silu_load(&tb, raw);
		mx2_silu_prepare(&sv, tb.y, tb.dy);
		static uint8_t sv_lut[NNA_SILU_LUT];

		nna_silu_lut(&tb, sv_lut);
		for (size_t oi = 0; oi < sizeof(ocs) / sizeof(*ocs); oi++) {
			int oc = ocs[oi];
			int H = 17, W = 19, npx = H * W;	/* 323 pixels -> tests multiple strips + odd n */
			int8_t *w = calloc((size_t)oc * oc, 1);
			uint8_t *x = calloc((size_t)npx * oc, 1);
			int32_t *B = malloc(sizeof(int32_t) * (size_t)oc);
			float *Fl = malloc(sizeof(float) * (size_t)oc);
			int32_t *S = malloc(sizeof(int32_t) * (size_t)npx * oc);
			uint8_t *qa = malloc((size_t)npx * oc), *qb = malloc((size_t)npx * oc);

			/* identity-ish weights so we sweep t across all -1 .. 32767 via B/Fl */
			for (int o = 0; o < oc; o++) {
				w[(size_t)o * oc + o] = 1;
				B[o] = (kind == 0 && oi == 0) ? -100 : (int32_t)(rnd() % 20000) - 10000;
				Fl[o] = (kind == 0 && oi == 0) ? 1.0f : (float)(1 + rnd() % 500) / 10.0f;
			}
			for (long i = 0; i < (long)npx * oc; i++)
				x[i] = (uint8_t)rnd();
			/* sweep all t in -1 .. 32767 across pixels in the first case */
			if (kind == 0 && oi == 0) {
				int32_t *B1 = calloc((size_t)oc, sizeof(int32_t));
				float *F1 = malloc(sizeof(float) * (size_t)oc);
				int npx2 = 32769 / oc + 1;
				uint8_t *x2 = malloc((size_t)npx2 * oc);
				int32_t *S2 = malloc(sizeof(int32_t) * (size_t)npx2 * oc);
				uint8_t *qa2 = malloc((size_t)npx2 * oc), *qb2 = malloc((size_t)npx2 * oc);

				for (int o = 0; o < oc; o++)
					F1[o] = 1.0f;
				/* test x=0..255 with B offsets covering -1 .. 32767 */
				for (int blk = 0; blk < 129; blk++) {
					for (int o = 0; o < oc; o++)
						B1[o] = blk * 256 - 1;
					for (int p = 0; p < 256; p++)
						for (int o = 0; o < oc; o++)
							x2[p * oc + o] = (uint8_t)p;
					struct mx2conv c2;
					struct mx2rq rq2 = { B1, F1, sv_lut, 0, NULL, NULL, 0.0f, 0, &sv, NULL, 0 };

					if (mx2_prepare(&c2, w, 1, 1, oc, oc))
						return 1;
					void *sc2 = malloc(mx2_scratch_bytes(&c2, oc));

					mx2_conv(&c2, 1, 1, 1, 0, 0, 0, oc, oc, x2, 16, 16, oc, S2, sc2);
					nna_requant_silu(S2, 256, oc, B1, F1, &tb, qa2);
					mx2_conv_lut(&c2, 1, 1, 1, 0, 0, 0, oc, oc, x2, 16, 16, oc, &rq2, qb2, 0, sc2);
					if (memcmp(qa2, qb2, (size_t)256 * oc)) {
						printf("DIFF silu_vec sweep blk %d oc %d\n", blk, oc);
						bad++;
						break;
					}
					mx2_free(&c2), free(sc2);
				}
				free(B1), free(F1), free(x2), free(S2), free(qa2), free(qb2);
			}
			struct mx2conv c;
			struct mx2rq rq = { B, Fl, sv_lut, 0, NULL, NULL, 0.0f, 0, &sv, NULL, 0 };

			if (mx2_prepare(&c, w, 1, 1, oc, oc))
				return 1;
			void *sc = malloc(mx2_scratch_bytes(&c, oc));

			mx2_conv(&c, 1, 1, 1, 0, 0, 0, oc, oc, x, H, W, oc, S, sc);
			nna_requant_silu(S, npx, oc, B, Fl, &tb, qa);
			mx2_conv_lut(&c, 1, 1, 1, 0, 0, 0, oc, oc, x, H, W, oc, &rq, qb, 0, sc);
			if (memcmp(qa, qb, (size_t)npx * oc)) {
				printf("DIFF silu_vec kind %d oc %d\n", kind, oc);
				bad++;
			}
			cases++;
			mx2_free(&c), free(sc), free(w), free(x), free(B), free(Fl), free(S), free(qa), free(qb);
		}
	}
	printf("mx2test: silu_vec %d cases, %d differ\n", cases, bad);
	return bad;
}

int main(int argc, char **argv)
{
	int cases = argc > 1 ? atoi(argv[1]) : 300, bad = 0, done = 0;

	for (int n = 0; n < cases; n++) {
		static const int ks[] = { 1, 1, 3, 3, 3, 5 }, ics[] = { 1, 3, 8, 16, 17, 32, 48, 64, 130 }, ocs[] = { 1, 2, 4, 5, 16, 18, 24, 32, 33 };
		int kh = ks[rnd() % 6], kw = rnd() % 4 ? kh : ks[rnd() % 6], ic = ics[rnd() % 9], oc = ocs[rnd() % 9];
		int stride = 1 + rnd() % 2, pad = kh > 1 ? (int)(rnd() % 3) : 0, px = kh > 1 && rnd() % 3 == 0 ? 1 : 0;
		int H = 1 + rnd() % 20, W = 1 + rnd() % 20, ps = ic + (rnd() % 4 == 0 ? 3 : 0), padval = rnd() % 4 ? (int)(rnd() % 256) : (rnd() & 1 ? 0 : 255);
		int mode = rnd() % 4;	/* 0 random, 1 extreme +-127 with x 0/255, 2 all +127 x 0, 3 all -127 x 0 */
		int OH, OW;

		if (kw != kh && pad >= kw)
			pad = 0;
		if (H + 2 * pad + px < kh || W + 2 * pad + px < kw)
			continue;
		OH = (H + 2 * pad + px - kh) / stride + 1, OW = (W + 2 * pad + px - kw) / stride + 1;
		int8_t *w = malloc((size_t)kh * kw * oc * ic);
		uint8_t *x = malloc((size_t)H * W * ps);
		int32_t *S = malloc(sizeof(int32_t) * (size_t)OH * OW * oc), *R = malloc(sizeof(int32_t) * (size_t)OH * OW * oc);

		for (long i = 0; i < (long)kh * kw * oc * ic; i++)
			w[i] = mode == 0 ? (int8_t)((int)(rnd() % 255) - 127) : mode == 1 ? (rnd() & 1 ? 127 : -127) : mode == 2 ? 127 : -127;
		for (long i = 0; i < (long)H * W * ps; i++)
			x[i] = mode == 0 ? (uint8_t)rnd() : mode == 1 ? (rnd() & 1 ? 255 : 0) : mode == 2 ? 0 : 255;
		if (mode == 2)		/* worst case of the pair sum: w 127, x code 0 (xs -128) */
			padval = 0;
		if (mode == 3)
			padval = 255;
		for (int oy = 0; oy < OH; oy++)
			for (int ox = 0; ox < OW; ox++)
				for (int o = 0; o < oc; o++) {
					int32_t s = 0;

					for (int ky = 0; ky < kh; ky++)
						for (int kx = 0; kx < kw; kx++)
							for (int i = 0; i < ic; i++) {
								int iy = oy * stride + ky - pad, ix = ox * stride + kx - pad;
								int v = iy < 0 || iy >= H || ix < 0 || ix >= W ? padval : x[((long)iy * W + ix) * ps + i];

								s += w[(((long)ky * kw + kx) * oc + o) * ic + i] * v;
							}
					R[((long)oy * OW + ox) * oc + o] = s;
				}
		struct mx2conv c;

		if (mx2_prepare(&c, w, kh, kw, oc, ic)) {
			printf("prepare failed\n");
			return 1;
		}
		void *sc = malloc(mx2_scratch_bytes(&c, oc));

		mx2_conv(&c, kh, kw, stride, pad, px, padval, oc, ic, x, H, W, ps, S, sc);
		long nd = 0;

		for (long i = 0; i < (long)OH * OW * oc; i++)
			nd += S[i] != R[i];
		if (nd) {
			printf("DIFF case %d: %dx%d/%d pad %d+%d %d->%d on %dx%d ps %d padval %d mode %d: %ld of %ld\n", n, kh, kw, stride, pad, px, ic, oc, H, W, ps, padval, mode, nd, (long)OH * OW * oc);
			bad++;
		}
		{	/* the fused conv + table requant must equal mx2_conv followed by mx2_requant_lut, byte for byte */
			static uint8_t lut[NNA_SILU_LUT];
			int32_t *Bq = malloc(sizeof(int32_t) * (size_t)oc);
			float *Fq = malloc(sizeof(float) * (size_t)oc);
			uint8_t *qa = malloc((size_t)OH * OW * oc), *qb = malloc((size_t)OH * OW * oc);
			float mag = rnd() % 3 == 0 ? 0.0005f : rnd() % 2 ? 0.01f : 0.2f;

			for (int i = 0; i < NNA_SILU_LUT; i++)
				lut[i] = (uint8_t)rnd();
			for (int o = 0; o < oc; o++)
				Bq[o] = (int32_t)(rnd() % 20000) - 10000, Fq[o] = (float)(1 + rnd() % 1000) / 1000.0f * mag;
			struct mx2rq rq = { Bq, Fq, lut, 0, NULL, NULL, 0.0f, 0, NULL, NULL, 0 };

			mx2_requant_lut(S, OH * OW, oc, Bq, Fq, lut, qa);
			mx2_conv_lut(&c, kh, kw, stride, pad, px, padval, oc, ic, x, H, W, ps, &rq, qb, 0, sc);
			if (memcmp(qa, qb, (size_t)OH * OW * oc)) {
				printf("DIFF fused case %d: %dx%d/%d pad %d+%d %d->%d on %dx%d\n", n, kh, kw, stride, pad, px, ic, oc, H, W);
				bad++;
			}
			if (oc % 16 == 0) {	/* test 16-ch L1-tiled fitted path (anc=1 and anc=0) */
				static uint8_t flut[NNA_SILU_LUT];
				struct nna_silu tb;
				uint8_t *qf0 = malloc((size_t)OH * OW * oc + 32), *qf = (uint8_t *)(((uintptr_t)qf0 + 15) & ~(uintptr_t)15);
				int dy = (n & 1) ? 1020 : 809, anc = 0;

				for (int i = 0; i < 32; i++)
					tb.dy[i] = (int16_t)dy, tb.y[i] = (int16_t)(dy * i);
				nna_silu_lut(&tb, flut);
				float amul = mx2_fit_requant(flut, dy, &anc);
				struct mx2rq rqf = { Bq, Fq, flut, 0, NULL, NULL, amul, anc, NULL, NULL, 0 };

				mx2_requant_lut(S, OH * OW, oc, Bq, Fq, flut, qa);
				mx2_conv_lut(&c, kh, kw, stride, pad, px, padval, oc, ic, x, H, W, ps, &rqf, qf, 0, sc);
				if (amul == 0.0f || memcmp(qa, qf, (size_t)OH * OW * oc)) {
					printf("DIFF fused fit case %d: %dx%d/%d pad %d+%d %d->%d on %dx%d (dy %d anc %d)\n", n, kh, kw, stride, pad, px, ic, oc, H, W, dy, anc);
					bad++;
				}
				free(qf0);
			}
			free(Bq), free(Fq), free(qa), free(qb);
		}
		{	/* act 6: the fused vector requant against the 64-bit definition */
			int32_t *Bq = malloc(sizeof(int32_t) * (size_t)oc), *Tq = malloc(sizeof(int32_t) * (size_t)oc);
			uint8_t post[256], *qa = malloc((size_t)OH * OW * oc), *qb = malloc((size_t)OH * OW * oc);

			for (int i = 0; i < 256; i++)
				post[i] = (uint8_t)rnd();
			for (int o = 0; o < oc; o++) {
				int sh = rnd() % 22;

				Tq[o] = 1 + (int32_t)(rnd() % (1u << sh)), Bq[o] = (int32_t)(rnd() % 2000000) - 1000000;
			}
			if (mx2_qsum_safe(w, kh * kw, oc, ic, Bq, Tq)) {
				struct mx2rq rq = { Bq, NULL, NULL, 1, Tq, n & 1 ? post : NULL, 0.0f, 0, NULL, NULL, 0 };

				nna_requant_qsum_ref(S, OH * OW, oc, Bq, Tq, rq.post, qa);
				mx2_conv_lut(&c, kh, kw, stride, pad, px, padval, oc, ic, x, H, W, ps, &rq, qb, 0, sc);
				if (memcmp(qa, qb, (size_t)OH * OW * oc)) {
					printf("DIFF fused qsum case %d: %dx%d/%d pad %d+%d %d->%d on %dx%d\n", n, kh, kw, stride, pad, px, ic, oc, H, W);
					bad++;
				}
			}
			free(Bq), free(Tq), free(qa), free(qb);
		}
		done++;
		mx2_free(&c), free(sc), free(w), free(x), free(S), free(R);
	}
	bad += dw_test(cases);
	bad += rq_test(cases);
	bad += qsum_test(cases);
	bad += fit_test();
	bad += ap_test(cases);
	bad += mp_test(cases);
	bad += add_test();
	bad += silu_vec_test();
	{	/* explicit 3x3 ring-buffer & zero-copy dot checks (stem ic=3, ic=16, ic=24, ic=32, ic=64, odd widths including OW > 32) */
		static const int c3_ics[] = { 3, 16, 24, 32, 64 };
		static const int c3_ws[] = { 1, 3, 10, 13, 20, 33, 40 };
		int c3_done = 0;

		for (size_t ii = 0; ii < sizeof(c3_ics) / sizeof(*c3_ics); ii++)
			for (size_t wi = 0; wi < sizeof(c3_ws) / sizeof(*c3_ws); wi++)
				for (int stride = 1; stride <= 2; stride++)
					for (int px = 0; px <= 1; px++) {
						int ic = c3_ics[ii], oc = (ic == 3 ? 16 : ic), pad = px ? 0 : 1;
						int W = c3_ws[wi], H = 5 + (int)(wi & 3);
						int padval = (int)((ii * 37 + wi * 13) & 255);

						if (H + 2 * pad + px < 3 || W + 2 * pad + px < 3)
							continue;
						int OH = (H + 2 * pad + px - 3) / stride + 1;
						int OW = (W + 2 * pad + px - 3) / stride + 1;
						int8_t *w = malloc((size_t)9 * oc * ic);
						uint8_t *x = malloc((size_t)H * W * ic);
						int32_t *S = malloc(sizeof(int32_t) * (size_t)OH * OW * oc);
						int32_t *R = malloc(sizeof(int32_t) * (size_t)OH * OW * oc);

						for (long i = 0; i < (long)9 * oc * ic; i++)
							w[i] = (int8_t)((int)(rnd() % 255) - 127);
						for (long i = 0; i < (long)H * W * ic; i++)
							x[i] = (uint8_t)rnd();
						for (int oy = 0; oy < OH; oy++)
							for (int ox = 0; ox < OW; ox++)
								for (int o = 0; o < oc; o++) {
									int32_t s = 0;

									for (int ky = 0; ky < 3; ky++)
										for (int kx = 0; kx < 3; kx++)
											for (int c = 0; c < ic; c++) {
												int iy = oy * stride + ky - pad, ix = ox * stride + kx - pad;
												int v = iy < 0 || iy >= H || ix < 0 || ix >= W ? padval : x[((long)iy * W + ix) * ic + c];

												s += w[(((long)ky * 3 + kx) * oc + o) * ic + c] * v;
											}
									R[((long)oy * OW + ox) * oc + o] = s;
								}
						struct mx2conv mc;

						if (mx2_prepare(&mc, w, 3, 3, oc, ic)) {
							printf("c3 prepare failed\n");
							return 1;
						}
						void *sc = malloc(mx2_scratch_bytes(&mc, oc));

						mx2_conv(&mc, 3, 3, stride, pad, px, padval, oc, ic, x, H, W, ic, S, sc);
						if (memcmp(S, R, sizeof(int32_t) * (size_t)OH * OW * oc)) {
							printf("DIFF 3x3 ring ic %d oc %d H%dxW%d s%d p%d+%d\n", ic, oc, H, W, stride, pad, px);
							bad++;
						}
						c3_done++;
						mx2_free(&mc), free(sc), free(w), free(x), free(S), free(R);
					}
		printf("mx2test: 3x3 ring %d cases, %d differ\n", c3_done, bad);
	}
	{	/* explicit 1x1 small-ic fitted (anc=1) checks covering mx2_pw_i16_fit and npx % 4 != 0 tail */
		static const int pw_ics[] = { 16, 32, 64 };
		static const int pw_ocs[] = { 16, 32, 64 };
		static const int pw_npx[] = { 1, 3, 4, 7, 13, 32, 66 };
		static uint8_t flut[NNA_SILU_LUT];
		struct nna_silu tb;
		int anc = 0, pw_done = 0;

		for (int i = 0; i < 32; i++)
			tb.dy[i] = 1020, tb.y[i] = (int16_t)(1020 * i);
		nna_silu_lut(&tb, flut);
		float amul = mx2_fit_requant(flut, 1020, &anc);

		for (size_t ii = 0; ii < sizeof(pw_ics) / sizeof(*pw_ics); ii++)
			for (size_t oi = 0; oi < sizeof(pw_ocs) / sizeof(*pw_ocs); oi++)
				for (size_t ni = 0; ni < sizeof(pw_npx) / sizeof(*pw_npx); ni++) {
					int ic = pw_ics[ii], oc = pw_ocs[oi], npx = pw_npx[ni];
					int8_t *w = malloc((size_t)oc * ic);
					uint8_t *x = malloc((size_t)npx * ic);
					int32_t *S = malloc(sizeof(int32_t) * (size_t)npx * oc);
					int32_t *B = malloc(sizeof(int32_t) * (size_t)oc);
					float *Fl = malloc(sizeof(float) * (size_t)oc);
					uint8_t *qa = malloc((size_t)npx * oc), *qb0 = malloc((size_t)npx * oc + 32);
					uint8_t *qb = (uint8_t *)(((uintptr_t)qb0 + 15) & ~(uintptr_t)15);

					for (long i = 0; i < (long)oc * ic; i++)
						w[i] = (int8_t)((int)(rnd() % 255) - 127);
					for (long i = 0; i < (long)npx * ic; i++)
						x[i] = (ni & 1) ? (uint8_t)((rnd() & 1) ? 255 : 0) : (uint8_t)rnd();
					for (int o = 0; o < oc; o++)
						B[o] = (int32_t)(rnd() % 20000) - 10000, Fl[o] = (float)(1 + rnd() % 1000) / 50000.0f;
					struct mx2conv mc;

					if (mx2_prepare(&mc, w, 1, 1, oc, ic))
						return 1;
					void *sc = malloc(mx2_scratch_bytes(&mc, oc));
					struct mx2rq rq = { B, Fl, flut, 0, NULL, NULL, amul, anc, NULL, NULL, 0 };

					mx2_conv(&mc, 1, 1, 1, 0, 0, 0, oc, ic, x, 1, npx, ic, S, sc);
					mx2_requant_lut(S, npx, oc, B, Fl, flut, qa);
					mx2_conv_lut(&mc, 1, 1, 1, 0, 0, 0, oc, ic, x, 1, npx, ic, &rq, qb, 0, sc);
					if (memcmp(qa, qb, (size_t)npx * oc)) {
						printf("DIFF pw_i16 ic %d oc %d npx %d\n", ic, oc, npx);
						bad++;
					}
					pw_done++;
					mx2_free(&mc), free(sc), free(w), free(x), free(S), free(B), free(Fl), free(qa), free(qb0);
				}
		printf("mx2test: pw_i16 %d cases, %d differ\n", pw_done, bad);
	}
	{	/* fitted vector QSUM checks (dense 1x1 / pw_i16 / 3x3 ring / dw3x3 / dw1x1 across NULL, clamp(0,hi), clamp(lo,hi), general post, and T~100k exact fallback) */
		static const int qs_cfgs[][4] = {
			{ 1, 16, 16, 21 },
			{ 1, 32, 32, 17 },
			{ 1, 64, 48, 19 },
			{ 3, 16, 16, 13 },
			{ 3, 24, 32, 11 },
			{ 3,  3, 16, 15 },
		};
		static const int qs_dw_shapes[][3] = {
			{ 3, 1, 16 },
			{ 3, 2, 32 },
			{ 1, 1, 32 },
		};
		int qs_done = 0;

		for (size_t ci = 0; ci < sizeof(qs_cfgs) / sizeof(*qs_cfgs); ci++) {
			int k = qs_cfgs[ci][0], ic = qs_cfgs[ci][1], oc = qs_cfgs[ci][2], npx_w = qs_cfgs[ci][3];
			int pad = k == 3 ? 1 : 0, H = k == 3 ? 7 : 1, W = npx_w;
			int OH = k == 3 ? H : 1, OW = W, npx = OH * OW;
			int8_t *w = malloc((size_t)k * k * oc * ic);
			uint8_t *x = malloc((size_t)H * W * ic);
			int32_t *S = malloc(sizeof(int32_t) * (size_t)npx * oc);
			int32_t *B = malloc(sizeof(int32_t) * (size_t)oc);
			int32_t *T = malloc(sizeof(int32_t) * (size_t)oc);
			uint8_t *qa = malloc((size_t)npx * oc), *qb0 = malloc((size_t)npx * oc + 32);
			uint8_t *qb = (uint8_t *)(((uintptr_t)qb0 + 15) & ~(uintptr_t)15);
			uint8_t post[256];
			struct mx2conv mc;

			for (long i = 0; i < (long)k * k * oc * ic; i++)
				w[i] = (int8_t)((int)(rnd() % 255) - 127);
			for (long i = 0; i < (long)H * W * ic; i++)
				x[i] = (uint8_t)rnd();
			if (mx2_prepare(&mc, w, k, k, oc, ic))
				return 1;
			void *sc = malloc(mx2_scratch_bytes(&mc, oc));

			mx2_conv(&mc, k, k, 1, pad, 0, 128, oc, ic, x, H, W, ic, S, sc);
			for (int mode = 0; mode < 5; mode++) {
				const uint8_t *pt = NULL;

				for (int o = 0; o < oc; o++) {
					T[o] = (mode == 4 && o == oc - 1) ? 99428 : (30 + (int32_t)(rnd() % 8000));
					B[o] = ((int32_t)(rnd() % 4000) - 2000) * (T[o] / 16);
				}
				if (mode == 1 || mode == 2 || mode == 4) {
					int lo = mode == 2 ? 12 : 0, hi = 202;

					for (int u = 0; u < 256; u++)
						post[u] = (uint8_t)(u < lo ? lo : u > hi ? hi : u);
					pt = post;
				} else if (mode == 3) {
					for (int u = 0; u < 256; u++)
						post[u] = (uint8_t)(u ^ 0x55);
					pt = post;
				}
				if (mx2_qsum_safe(w, k * k, oc, ic, B, T)) {
					struct mx2qs qs;

					if (mx2_qsum_prepare(&qs, w, k * k, oc, ic, B, T, pt, 0, 255))
						return 1;
					if (mode <= 2 && !qs.fit) {
						printf("qsum fit expected 1 for mode %d\n", mode);
						bad++;
					}
					if (mode == 3 && (qs.fit || qs.clamp_only)) {
						printf("qsum general post should not claim clamp_only\n");
						bad++;
					}
					struct mx2rq rq = { B, NULL, NULL, 1, T, pt, 0.0f, 0, NULL, &qs, 0 };

					nna_requant_qsum_ref(S, npx, oc, B, T, pt, qa);
					mx2_conv_lut(&mc, k, k, 1, pad, 0, 128, oc, ic, x, H, W, ic, &rq, qb, 0, sc);
					if (memcmp(qa, qb, (size_t)npx * oc)) {
						printf("DIFF dense qs mode %d: %dx%d %d->%d\n", mode, k, k, ic, oc);
						bad++;
					}
					qs_done++;
					mx2_qsum_free(&qs);
				}
			}
			mx2_free(&mc), free(sc), free(w), free(x), free(S), free(B), free(T), free(qa), free(qb0);
		}
		for (size_t di = 0; di < sizeof(qs_dw_shapes) / sizeof(*qs_dw_shapes); di++) {
			int k = qs_dw_shapes[di][0], st = qs_dw_shapes[di][1], oc = qs_dw_shapes[di][2];
			int pad = k == 3 ? 1 : 0, H = 9, W = 13;
			int OH = (H + 2 * pad - k) / st + 1, OW = (W + 2 * pad - k) / st + 1;
			int8_t *w = malloc((size_t)k * k * oc);
			uint8_t *x = malloc((size_t)H * W * oc);
			int32_t *S = malloc(sizeof(int32_t) * (size_t)OH * OW * oc);
			int32_t *B = malloc(sizeof(int32_t) * (size_t)oc);
			int32_t *T = malloc(sizeof(int32_t) * (size_t)oc);
			uint8_t *qa = malloc((size_t)OH * OW * oc), *qb0 = malloc((size_t)OH * OW * oc + 32);
			uint8_t *qb = (uint8_t *)(((uintptr_t)qb0 + 15) & ~(uintptr_t)15);
			uint8_t post[256];

			for (long i = 0; i < (long)k * k * oc; i++)
				w[i] = (int8_t)((int)(rnd() % 255) - 127);
			for (long i = 0; i < (long)H * W * oc; i++)
				x[i] = (uint8_t)rnd();
			mx2_dw(w, k, k, st, pad, 0, 128, oc, x, H, W, oc, S);
			for (int mode = 0; mode < 5; mode++) {
				const uint8_t *pt = NULL;
				struct mx2dw dq;

				for (int o = 0; o < oc; o++) {
					T[o] = (mode == 4 && o == oc - 1) ? 99428 : (30 + (int32_t)(rnd() % 8000));
					B[o] = ((int32_t)(rnd() % 4000) - 2000) * (T[o] / 16);
				}
				if (mode == 1 || mode == 2 || mode == 4) {
					int lo = mode == 2 ? 9 : 0, hi = 210;

					for (int u = 0; u < 256; u++)
						post[u] = (uint8_t)(u < lo ? lo : u > hi ? hi : u);
					pt = post;
				} else if (mode == 3) {
					for (int u = 0; u < 256; u++)
						post[u] = (uint8_t)(255 - u);
					pt = post;
				}
				if (mx2_dw_prepare_qsum(&dq, w, k, k, oc, B, T, pt, 0, 255))
					return 1;
				nna_requant_qsum_ref(S, OH * OW, oc, B, T, pt, qa);
				mx2_dw_lut(&dq, st, pad, 0, 128, x, H, W, oc, pt, qb, 0);
				if (memcmp(qa, qb, (size_t)OH * OW * oc)) {
					printf("DIFF dw qs mode %d: %dx%d s%d oc%d\n", mode, k, k, st, oc);
					bad++;
				}
				qs_done++;
				mx2_dw_free(&dq);
			}
			free(w), free(x), free(S), free(B), free(T), free(qa), free(qb0);
		}
		printf("mx2test: qs_fit %d cases, %d differ\n", qs_done, bad);
	}
	{	/* mx2_copy_rows, mx2_head, mx2_pw_i16_silu, and 3x3 s=1 t3mode (0..3) boundary checks */
		static const int cp_ws[] = { 7, 16, 24, 32, 48, 64, 96, 128 };
		int ex_done = 0;

		for (size_t wi = 0; wi < sizeof(cp_ws) / sizeof(*cp_ws); wi++) {
			int rb = cp_ws[wi], ss = rb + 16, ds = rb + 24;
			long nr = 17;
			uint8_t *src = malloc((size_t)nr * ss), *d0 = malloc((size_t)nr * ds), *d1 = malloc((size_t)nr * ds);

			for (long i = 0; i < nr * ss; i++)
				src[i] = (uint8_t)rnd();
			memset(d0, 0xA5, (size_t)nr * ds);
			memset(d1, 0xA5, (size_t)nr * ds);
			for (long r = 0; r < nr; r++)
				memcpy(d0 + r * ds, src + r * ss, (size_t)rb);
			mx2_copy_rows(d1, ds, src, ss, rb, nr);
			if (memcmp(d0, d1, (size_t)nr * ds)) {
				printf("DIFF copy_rows rb %d\n", rb);
				bad++;
			}
			ex_done++;
			free(src), free(d0), free(d1);
		}
		{
			static const int hd_cs[] = { 16, 18, 27, 32, 64 };

			for (size_t ci = 0; ci < sizeof(hd_cs) / sizeof(*hd_cs); ci++) {
				int noc = hd_cs[ci], npx = 23;
				int32_t *S = malloc(sizeof(int32_t) * (size_t)npx * noc), *B = malloc(sizeof(int32_t) * (size_t)noc);
				float *Fl = malloc(sizeof(float) * (size_t)noc);
				float *r0 = malloc(sizeof(float) * (size_t)npx * noc), *r1 = malloc(sizeof(float) * (size_t)npx * noc);

				for (long i = 0; i < (long)npx * noc; i++)
					S[i] = (int32_t)(rnd() % 2000000) - 1000000;
				for (int c = 0; c < noc; c++)
					B[c] = (int32_t)(rnd() % 200000) - 100000, Fl[c] = (float)(1 + rnd() % 1000) / 10000.0f;
				nna_head(S, npx, noc, B, Fl, r0);
				mx2_head(S, npx, noc, B, Fl, r1);
				if (memcmp(r0, r1, sizeof(float) * (size_t)npx * noc)) {
					printf("DIFF mx2_head noc %d\n", noc);
					bad++;
				}
				ex_done++;
				free(S), free(B), free(Fl), free(r0), free(r1);
			}
		}
		{
			static const int ps_ics[] = { 16, 32 }, ps_ocs[] = { 16, 32 }, ps_npx[] = { 1, 3, 4, 17, 35 };
			struct nna_silu tb;
			struct mx2silu sv;
			static uint8_t sv_lut[NNA_SILU_LUT];

			for (int i = 0; i < 32; i++)
				tb.dy[i] = (int16_t)(500 + 20 * i), tb.y[i] = (int16_t)(-100 + 400 * i);
			nna_silu_lut(&tb, sv_lut);
			mx2_silu_prepare(&sv, tb.y, tb.dy);
			for (size_t ii = 0; ii < 2; ii++)
				for (size_t oi = 0; oi < 2; oi++)
					for (size_t ni = 0; ni < 5; ni++) {
						int ic = ps_ics[ii], oc = ps_ocs[oi], npx = ps_npx[ni];
						int8_t *w = malloc((size_t)oc * ic);
						uint8_t *x = malloc((size_t)npx * ic);
						int32_t *S = malloc(sizeof(int32_t) * (size_t)npx * oc), *B = malloc(sizeof(int32_t) * (size_t)oc);
						float *Fl = malloc(sizeof(float) * (size_t)oc);
						uint8_t *qa = malloc((size_t)npx * oc), *qb0 = malloc((size_t)npx * oc + 32);
						uint8_t *qb = (uint8_t *)(((uintptr_t)qb0 + 15) & ~(uintptr_t)15);
						struct mx2conv mc;

						for (long i = 0; i < (long)oc * ic; i++)
							w[i] = (int8_t)((int)(rnd() % 255) - 127);
						for (long i = 0; i < (long)npx * ic; i++)
							x[i] = (uint8_t)rnd();
						for (int o = 0; o < oc; o++)
							B[o] = (int32_t)(rnd() % 20000) - 10000, Fl[o] = (float)(1 + rnd() % 1000) / 50000.0f;
						if (mx2_prepare(&mc, w, 1, 1, oc, ic))
							return 1;
						void *sc = malloc(mx2_scratch_bytes(&mc, oc));
						struct mx2rq rq = { B, Fl, sv_lut, 0, NULL, NULL, 0.0f, 0, &sv, NULL, 0 };

						mx2_conv(&mc, 1, 1, 1, 0, 0, 0, oc, ic, x, 1, npx, ic, S, sc);
						nna_requant_silu(S, npx, oc, B, Fl, &tb, qa);
						mx2_conv_lut(&mc, 1, 1, 1, 0, 0, 0, oc, ic, x, 1, npx, ic, &rq, qb, 0, sc);
						if (memcmp(qa, qb, (size_t)npx * oc)) {
							printf("DIFF pw_i16_silu ic %d oc %d npx %d\n", ic, oc, npx);
							bad++;
						}
						ex_done++;
						mx2_free(&mc), free(sc), free(w), free(x), free(S), free(B), free(Fl), free(qa), free(qb0);
					}
		}
		{	/* constructed 3x3 s=1 boundary checks for t3mode 0..3 (sum = 255 vs 256) */
			static const int m_ics[] = { 16, 24, 32, 64 };
			static const int m_ocs[] = { 8, 16, 32 };
			static const int triples[4][3] = { { 127, 127, 127 }, { 127, 100, 28 }, { 28, 100, 127 }, { 42, 42, 43 } };

			for (size_t ii = 0; ii < 4; ii++)
				for (size_t oi = 0; oi < 3; oi++)
					for (int md = 0; md < 4; md++) {
						int ic = m_ics[ii], oc = m_ocs[oi], H = 6, W = 13;
						int8_t *w = malloc((size_t)9 * oc * ic);
						uint8_t *x = malloc((size_t)H * W * ic);
						int32_t *S = malloc(sizeof(int32_t) * (size_t)H * W * oc);
						int32_t *R = malloc(sizeof(int32_t) * (size_t)H * W * oc);

						for (int ky = 0; ky < 3; ky++)
							for (int kx = 0; kx < 3; kx++)
								for (int o = 0; o < oc; o++)
									for (int c = 0; c < ic; c++) {
										int v = (c & 1) ? triples[md][kx] : ((o & 1) ? -triples[md][kx] : triples[md][kx]);

										if (md == 3 && ((o + ky + c) & 1))
											v = -v;
										w[(((long)ky * 3 + kx) * oc + o) * ic + c] = (int8_t)v;
									}
						for (long i = 0; i < (long)H * W * ic; i++)
							x[i] = (uint8_t)((md == 0 && (i & 1)) ? 255 : (i & 3) ? 255 : 0);
						for (int oy = 0; oy < H; oy++)
							for (int ox = 0; ox < W; ox++)
								for (int o = 0; o < oc; o++) {
									int32_t s = 0;

									for (int ky = 0; ky < 3; ky++)
										for (int kx = 0; kx < 3; kx++)
											for (int c = 0; c < ic; c++) {
												int iy = oy + ky - 1, ix = ox + kx - 1;
												int xv = iy < 0 || iy >= H || ix < 0 || ix >= W ? 128 : x[((long)iy * W + ix) * ic + c];

												s += w[(((long)ky * 3 + kx) * oc + o) * ic + c] * xv;
											}
									R[((long)oy * W + ox) * oc + o] = s;
								}
						struct mx2conv mc;

						if (mx2_prepare(&mc, w, 3, 3, oc, ic))
							return 1;
						void *sc = malloc(mx2_scratch_bytes(&mc, oc));

						mx2_conv(&mc, 3, 3, 1, 1, 0, 128, oc, ic, x, H, W, ic, S, sc);
						if (memcmp(S, R, sizeof(int32_t) * (size_t)H * W * oc)) {
							printf("DIFF 3x3 t3mode %d ic %d oc %d\n", md, ic, oc);
							bad++;
						}
						ex_done++;
						mx2_free(&mc), free(sc), free(w), free(x), free(S), free(R);
					}
		}
		{	/* strided qps > oc checks (concat aliasing): unaligned ch_off = 24, qps = oc + 40, sentinel bytes preserved */
			static const int q_cfgs[][4] = {
				{ 1, 16, 16, 1 },	/* 1x1 wi16 */
				{ 1, 48, 32, 1 },	/* 1x1 non-wi16 */
				{ 3, 16, 16, 1 },	/* 3x3 ring ic%16==0 */
				{ 3, 24, 32, 2 },	/* 3x3 ring ic=24 stride 2 */
			};
			static uint8_t flut[NNA_SILU_LUT];
			struct nna_silu tb;

			for (int i = 0; i < 32; i++)
				tb.dy[i] = 1020, tb.y[i] = (int16_t)(1020 * i);
			nna_silu_lut(&tb, flut);
			int anc = 0;
			float amul = mx2_fit_requant(flut, 1020, &anc);
			struct mx2silu sv;

			mx2_silu_prepare(&sv, tb.y, tb.dy);
			for (size_t ci = 0; ci < sizeof(q_cfgs) / sizeof(*q_cfgs); ci++) {
				int k = q_cfgs[ci][0], ic = q_cfgs[ci][1], oc = q_cfgs[ci][2], st = q_cfgs[ci][3];
				int pad = k == 3 ? 1 : 0, H = 9, W = 13;
				int OH = (H + 2 * pad - k) / st + 1, OW = (W + 2 * pad - k) / st + 1;
				long npx = (long)OH * OW;
				int ch_off = 24, qps = oc + 40;
				int8_t *w = malloc((size_t)k * k * oc * ic);
				uint8_t *x = malloc((size_t)H * W * ic);
				int32_t *S = malloc(sizeof(int32_t) * (size_t)npx * oc);
				int32_t *B = malloc(sizeof(int32_t) * (size_t)oc);
				int32_t *T = malloc(sizeof(int32_t) * (size_t)oc);
				float *Fl = malloc(sizeof(float) * (size_t)oc);
				uint8_t *qa = malloc((size_t)npx * oc), *qb0 = malloc((size_t)npx * qps + 32);
				uint8_t *qb = (uint8_t *)(((uintptr_t)qb0 + 15) & ~(uintptr_t)15);
				uint8_t post[256];

				for (long i = 0; i < (long)k * k * oc * ic; i++)
					w[i] = (int8_t)((int)(rnd() % 255) - 127);
				for (long i = 0; i < (long)H * W * ic; i++)
					x[i] = (uint8_t)rnd();
				for (int o = 0; o < oc; o++) {
					B[o] = (int32_t)(rnd() % 20000) - 10000;
					Fl[o] = (float)(1 + rnd() % 1000) / 50000.0f;
					T[o] = 30 + (int32_t)(rnd() % 4000);
				}
				for (int u = 0; u < 256; u++)
					post[u] = (uint8_t)(u > 210 ? 210 : u);
				struct mx2conv mc;

				if (mx2_prepare(&mc, w, k, k, oc, ic))
					return 1;
				void *sc = malloc(mx2_scratch_bytes(&mc, oc));

				mx2_conv(&mc, k, k, st, pad, 0, 128, oc, ic, x, H, W, ic, S, sc);
				for (int mode = 0; mode < 3; mode++) {
					struct mx2qs qs;
					struct mx2rq rq = { B, Fl, flut, 0, NULL, NULL, amul, anc, NULL, NULL, 0 };

					if (mode == 1) {
						rq.silu = &sv, rq.amul = 0.0f, rq.anc = 0;
						nna_requant_silu(S, (int)npx, oc, B, Fl, &tb, qa);
					} else if (mode == 2) {
						if (mx2_qsum_prepare(&qs, w, k * k, oc, ic, B, T, post, 0, 255))
							return 1;
						rq = (struct mx2rq){ B, NULL, NULL, 1, T, post, 0.0f, 0, NULL, &qs, 0 };
						nna_requant_qsum_ref(S, (int)npx, oc, B, T, post, qa);
					} else {
						mx2_requant_lut(S, (int)npx, oc, B, Fl, flut, qa);
					}
					memset(qb, 0xa5, (size_t)npx * qps);
					mx2_conv_lut(&mc, k, k, st, pad, 0, 128, oc, ic, x, H, W, ic, &rq, qb + ch_off, qps, sc);
					for (long p = 0; p < npx; p++)
						for (int c = 0; c < qps; c++) {
							uint8_t want = (c >= ch_off && c < ch_off + oc) ? qa[p * oc + (c - ch_off)] : 0xa5;

							if (qb[p * qps + c] != want) {
								printf("DIFF qps conv cfg %zu mode %d p %ld c %d\n", ci, mode, p, c);
								bad++;
								goto next_qps_conv;
							}
						}
next_qps_conv:
					if (mode == 2)
						mx2_qsum_free(&qs);
					ex_done++;
				}
				mx2_free(&mc), free(sc), free(w), free(x), free(S), free(B), free(T), free(Fl), free(qa), free(qb0);
			}
			for (int dk = 1; dk <= 3; dk += 2) {	/* dw1x1 and dw3x3 strided qps */
				int oc = 32, st = dk == 3 ? 2 : 1, pad = dk == 3 ? 1 : 0, H = 9, W = 13;
				int OH = (H + 2 * pad - dk) / st + 1, OW = (W + 2 * pad - dk) / st + 1;
				long npx = (long)OH * OW;
				int ch_off = 24, qps = oc + 40;
				int8_t *w = malloc((size_t)dk * dk * oc);
				uint8_t *x = malloc((size_t)H * W * oc);
				int32_t *S = malloc(sizeof(int32_t) * (size_t)npx * oc);
				int32_t *B = malloc(sizeof(int32_t) * (size_t)oc);
				int32_t *T = malloc(sizeof(int32_t) * (size_t)oc);
				float *Fl = malloc(sizeof(float) * (size_t)oc);
				uint8_t *qa = malloc((size_t)npx * oc), *qb0 = malloc((size_t)npx * qps + 32);
				uint8_t *qb = (uint8_t *)(((uintptr_t)qb0 + 15) & ~(uintptr_t)15);
				uint8_t post[256];

				for (long i = 0; i < (long)dk * dk * oc; i++)
					w[i] = (int8_t)((int)(rnd() % 255) - 127);
				for (long i = 0; i < (long)H * W * oc; i++)
					x[i] = (uint8_t)rnd();
				for (int o = 0; o < oc; o++) {
					B[o] = (int32_t)(rnd() % 20000) - 10000;
					Fl[o] = (float)(1 + rnd() % 1000) / 50000.0f;
					T[o] = 30 + (int32_t)(rnd() % 4000);
				}
				for (int u = 0; u < 256; u++)
					post[u] = (uint8_t)(u > 210 ? 210 : u);
				mx2_dw(w, dk, dk, st, pad, 0, 128, oc, x, H, W, oc, S);
				for (int mode = 0; mode < 2; mode++) {
					struct mx2dw dq;

					if (mode == 0) {
						if (mx2_dw_prepare(&dq, w, dk, dk, oc, B, Fl))
							return 1;
						dq.amul = amul, dq.anc = anc;
						mx2_requant_lut(S, (int)npx, oc, B, Fl, flut, qa);
					} else {
						if (mx2_dw_prepare_qsum(&dq, w, dk, dk, oc, B, T, post, 0, 255))
							return 1;
						nna_requant_qsum_ref(S, (int)npx, oc, B, T, post, qa);
					}
					memset(qb, 0xa5, (size_t)npx * qps);
					mx2_dw_lut(&dq, st, pad, 0, 128, x, H, W, oc, mode == 0 ? flut : post, qb + ch_off, qps);
					for (long p = 0; p < npx; p++)
						for (int c = 0; c < qps; c++) {
							uint8_t want = (c >= ch_off && c < ch_off + oc) ? qa[p * oc + (c - ch_off)] : 0xa5;

							if (qb[p * qps + c] != want) {
								printf("DIFF qps dw dk %d mode %d p %ld c %d\n", dk, mode, p, c);
								bad++;
								goto next_qps_dw;
							}
						}
next_qps_dw:
					mx2_dw_free(&dq);
					ex_done++;
				}
				free(w), free(x), free(S), free(B), free(T), free(Fl), free(qa), free(qb0);
			}
		}
		/* dadds_qs unit tests: 1x1 PW and 3x3 DW with wrapping int16 accumulators,
		 * both x_lo == 0 and x_lo > 0, dense and unaligned strided qps outputs. */
		{
			static const int pw_ics[] = { 16, 32, 64, 128 };
			static const int pw_ocs[] = { 16, 32 };
			static const int pw_npx[] = { 4, 13, 35 };
			static const int xr_lo[] = { 0, 5 };
			static const int xr_hi[] = { 63, 70 };

			for (size_t ii = 0; ii < sizeof(pw_ics) / sizeof(*pw_ics); ii++) {
				for (size_t oi = 0; oi < sizeof(pw_ocs) / sizeof(*pw_ocs); oi++) {
					for (size_t ni = 0; ni < sizeof(pw_npx) / sizeof(*pw_npx); ni++) {
						for (int xi = 0; xi < 2; xi++) {
							int ic = pw_ics[ii], oc = pw_ocs[oi], npx = pw_npx[ni];
							int x_lo = xr_lo[xi], x_hi = xr_hi[xi];
							int w_budget = 65535 / (x_hi - x_lo);
							int ch_off = 24, qps = xi ? (oc + 40) : 0;
							int out_s = qps ? qps : oc;
							int8_t *w = malloc((size_t)oc * ic);
							uint8_t *x = malloc((size_t)npx * ic);
							int32_t *S = malloc(sizeof(int32_t) * (size_t)npx * oc);
							int32_t *B = malloc(sizeof(int32_t) * (size_t)oc);
							int32_t *T = malloc(sizeof(int32_t) * (size_t)oc);
							uint8_t *qa = malloc((size_t)npx * oc);
							uint8_t *qb0 = malloc((size_t)npx * out_s + 32);
							uint8_t *qb = (uint8_t *)(((uintptr_t)qb0 + 15) & ~(uintptr_t)15);
							uint8_t post[256];
							struct mx2conv mc;
							struct mx2qs qs;
							int lo = xi ? 13 : 0, hi = 211;
							const uint8_t *pt = xi ? post : NULL;

							if (xi)
								for (int u = 0; u < 256; u++)
									post[u] = (uint8_t)(u < lo ? lo : u > hi ? hi : u);
							for (int o = 0; o < oc; o++) {
								int rem = w_budget;
								int wsum = 0;
								for (int c = 0; c < ic; c++) {
									int max_a = rem / (ic - c);
									int8_t v = 0;
									if (max_a > 0) {
										int mag = 1 + (int)(rnd() % (unsigned)(max_a > 120 ? 120 : max_a));
										int neg = (o & 1) ? (c % 5 != 0) : (c % 7 == 0);
										v = (int8_t)(neg ? -mag : mag);
									}
									w[o * ic + c] = v;
									rem -= v < 0 ? -v : v;
									wsum += v;
								}
								T[o] = 150 + (int32_t)(rnd() % 350);
								B[o] = -wsum * ((x_lo + x_hi) / 2) + (int32_t)(rnd() % 64) * T[o];
							}
							for (long i = 0; i < (long)npx * ic; i++)
								x[i] = (uint8_t)(x_lo + (int)(rnd() % (unsigned)(x_hi - x_lo + 1)));
							if (mx2_prepare(&mc, w, 1, 1, oc, ic))
								return 1;
							if (!mx2_qsum_safe(w, 1, oc, ic, B, T)) {
								printf("dadds pw unsafe: ic %d oc %d\n", ic, oc);
								return 1;
							}
							if (mx2_qsum_prepare(&qs, w, 1, oc, ic, B, T, pt, x_lo, x_hi))
								return 1;
							if (!qs.fit || !qs.dadds_ok) {
								printf("dadds pw expected fit & dadds_ok: ic %d oc %d fit=%d dadds=%d\n",
								       ic, oc, qs.fit, qs.dadds_ok);
								bad++;
							}
							void *sc = malloc(mx2_scratch_bytes(&mc, oc));
							mx2_conv(&mc, 1, 1, 1, 0, 0, 0, oc, ic, x, 1, npx, ic, S, sc);
							nna_requant_qsum_ref(S, npx, oc, B, T, pt, qa);
							memset(qb, 0xa5, (size_t)npx * out_s);
							struct mx2rq rq = { B, NULL, NULL, 1, T, pt, 0.0f, 0, NULL, &qs, 0 };
							mx2_conv_lut(&mc, 1, 1, 1, 0, 0, 0, oc, ic, x, 1, npx, ic, &rq,
							             qb + (qps ? ch_off : 0), qps, sc);
							for (int p = 0; p < npx; p++) {
								for (int c = 0; c < out_s; c++) {
									uint8_t want = (!qps || (c >= ch_off && c < ch_off + oc))
										? qa[p * oc + (qps ? c - ch_off : c)] : 0xa5;
									if (qb[p * out_s + c] != want) {
										printf("DIFF dadds pw ic %d oc %d npx %d xi %d p %d c %d got %u want %u\n",
										       ic, oc, npx, xi, p, c, qb[p * out_s + c], want);
										bad++;
										goto next_dadds_pw;
									}
								}
							}
next_dadds_pw:
							mx2_qsum_free(&qs);
							mx2_free(&mc), free(sc), free(w), free(x), free(S), free(B), free(T), free(qa), free(qb0);
							ex_done++;
						}
					}
				}
			}

			static const int dw_ocs[] = { 16, 32 };
			static const int dw_sts[] = { 1, 2 };
			static const int dw_pads[] = { 1, 0 };
			static const int dw_padxs[] = { 0, 1 };

			for (size_t oi = 0; oi < sizeof(dw_ocs) / sizeof(*dw_ocs); oi++) {
				for (size_t si = 0; si < sizeof(dw_sts) / sizeof(*dw_sts); si++) {
					for (int pi = 0; pi < 2; pi++) {
						for (int mode = 0; mode < 2; mode++) {
							int oc = dw_ocs[oi], st = dw_sts[si];
							int pad = dw_pads[pi], padx = dw_padxs[pi];
							int H = 9, W = 13;
							int OH = (H + 2 * pad + padx - 3) / st + 1;
							int OW = (W + 2 * pad + padx - 3) / st + 1;
							int npx = OH * OW;
							int ch_off = 24, qps = mode ? (oc + 40) : 0;
							int out_s = qps ? qps : oc;
							int8_t *w = malloc((size_t)9 * oc);
							uint8_t *x = malloc((size_t)H * W * oc);
							int32_t *S = malloc(sizeof(int32_t) * (size_t)npx * oc);
							int32_t *B = malloc(sizeof(int32_t) * (size_t)oc);
							int32_t *T = malloc(sizeof(int32_t) * (size_t)oc);
							uint8_t *qa = malloc((size_t)npx * oc);
							uint8_t *qb0 = malloc((size_t)npx * out_s + 32);
							uint8_t *qb = (uint8_t *)(((uintptr_t)qb0 + 15) & ~(uintptr_t)15);
							uint8_t post[256];
							struct mx2dw dq;
							const uint8_t *pt = mode ? post : NULL;

							if (mode)
								for (int u = 0; u < 256; u++)
									post[u] = (uint8_t)(u < 11 ? 11 : u > 205 ? 205 : u);
							for (int o = 0; o < oc; o++) {
								int wsum = 0;
								for (int t = 0; t < 9; t++) {
									int mag = 75 + (int)(rnd() % 35);
									int neg = (o & 1) ? (t < 7) : (t >= 8);
									int8_t v = (int8_t)(neg ? -mag : mag);
									w[t * oc + o] = v;
									wsum += v;
								}
								T[o] = 160 + (int32_t)(rnd() % 340);
								B[o] = -wsum * 31 + (int32_t)(rnd() % 64) * T[o];
							}
							for (long i = 0; i < (long)H * W * oc; i++)
								x[i] = (uint8_t)(rnd() % 64);
							if (!mx2_qsum_safe(w, 9, oc, 1, B, T)) {
								printf("dadds dw unsafe: oc %d\n", oc);
								return 1;
							}
							if (mx2_dw_prepare_qsum(&dq, w, 3, 3, oc, B, T, pt, 0, 63))
								return 1;
							if (!dq.qs_fit || !dq.dadds_ok) {
								printf("dadds dw expected fit & dadds_ok: oc %d fit=%d dadds=%d\n",
								       oc, dq.qs_fit, dq.dadds_ok);
								bad++;
							}
							for (int oy = 0; oy < OH; oy++) {
								for (int ox = 0; ox < OW; ox++) {
									for (int c = 0; c < oc; c++) {
										int32_t acc = 0;
										for (int ky = 0; ky < 3; ky++) {
											int iy = oy * st - pad + ky;
											for (int kx = 0; kx < 3; kx++) {
												int ix = ox * st - pad + kx;
												int xv = (iy >= 0 && iy < H && ix >= 0 && ix < W)
													? x[(iy * W + ix) * oc + c] : 0;
												acc += xv * w[(ky * 3 + kx) * oc + c];
											}
										}
										S[(oy * OW + ox) * oc + c] = acc;
									}
								}
							}
							nna_requant_qsum_ref(S, npx, oc, B, T, pt, qa);
							memset(qb, 0xa5, (size_t)npx * out_s);
							mx2_dw_lut(&dq, st, pad, padx, 0, x, H, W, oc, pt,
							           qb + (qps ? ch_off : 0), qps);
							for (int p = 0; p < npx; p++) {
								for (int c = 0; c < out_s; c++) {
									uint8_t want = (!qps || (c >= ch_off && c < ch_off + oc))
										? qa[p * oc + (qps ? c - ch_off : c)] : 0xa5;
									if (qb[p * out_s + c] != want) {
										printf("DIFF dadds dw oc %d st %d pi %d mode %d p %d c %d got %u want %u\n",
										       oc, st, pi, mode, p, c, qb[p * out_s + c], want);
										bad++;
										goto next_dadds_dw;
									}
								}
							}
next_dadds_dw:
							mx2_dw_free(&dq);
							free(w), free(x), free(S), free(B), free(T), free(qa), free(qb0);
							ex_done++;
						}
					}
				}
			}
		}
		printf("mx2test: extra %d cases, %d differ\n", ex_done, bad);
		{
			int nd = 0, nb = dadds_shapes_test(&nd);

			printf("mx2test: DADDS.h block / chunk / tail shapes %d cases, %d differ\n", nd, nb);
			bad += nb;
		}
	}
	printf("mx2test: %d cases, %d differ%s\n", done, bad, CONV_HAVE_MXU2 ? " (MXU2 kernel)" : " (portable)");
	return bad != 0;
}
