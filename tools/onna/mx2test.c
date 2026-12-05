/*
 * mx2test: conv_mxu2 against a naive int32 conv (conv_cpu's arithmetic) on random and extreme data:
 * odd shapes (ic not a multiple of 16, oc not a multiple of 4, strides, pads incl. the asymmetric
 * pad_x, 1x1, 3x3, 5x5), weights +-127, codes 0/255, padval 0..255. Built with -DOGX_MXU2 on the
 * T31 it tests the SIMD kernel; on the host the portable one.
 *
 * Copyright (C) 2026 Thingino Project
 * SPDX-License-Identifier: MIT
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "conv_mxu2.h"
#include "nnacpu.h"

static unsigned rs = 12345;
static unsigned rnd(void) { rs = rs * 1664525u + 1013904223u; return rs >> 8; }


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
		int mag = rnd() % 4;

		for (int i = 0; i < 32; i++)
			raw[32 + i] = (int16_t)(rnd() % 30000 - 2000), raw[i] = (int16_t)(rnd() % 8000 - 3000);
		nna_silu_load(&tb, raw);
		nna_silu_lut(&tb, lut);
		for (int c = 0; c < noc; c++) {
			B[c] = (int32_t)(rnd() % 200000) - 100000;
			Fl[c] = (float)(1 + rnd() % 100000) / 100000.0f * (mag == 0 ? 0.001f : mag == 1 ? 0.02f : mag == 2 ? 1.0f : 300.0f);
		}
		for (long i = 0; i < (long)npx * noc; i++)
			S[i] = (int32_t)(rnd() % 4 ? (int)(rnd() % 400000) - 200000 : (int)(rnd() << 8) >> (rnd() % 8));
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
		done++;
		mx2_free(&c), free(sc), free(w), free(x), free(S), free(R);
	}
	bad += rq_test(cases);
	bad += qsum_test(cases);
	printf("mx2test: %d cases, %d differ%s\n", done, bad, CONV_HAVE_MXU2 ? " (MXU2 kernel)" : " (portable)");
	return bad != 0;
}
