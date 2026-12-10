/* dwtest: ojzdl_dw_row_mxu2 (3x3 depthwise, two pixels per block + a one-pixel tail) against the
 * C path's arithmetic (ojzdl.c conv_dw_c + requant16), bit for bit, over rows that take every
 * path: stride 1 and 2, even and odd wo (wo = 1: the tail alone), rows over the 16 KB L1 budget
 * (column chunks, a partial last chunk), c from 16 to 512, bits 2..8,
 * every shift 0..15, random int16 mult with forced (acc + bias) = mult = -32768 corners on the
 * first and the last pixel (pixel B or the tail), and a guard byte after the row; then timings at
 * yoloxn3's depthwise shapes.
 * Must print PASS under QEMU and on the camera. usage: dwtest.mips [quick]
 *
 * Copyright (C) 2026 Thingino Project
 * SPDX-License-Identifier: MIT
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include "ojzdl_mxu2.h"

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }

/* as ojzdl.c: wrap16(acc + bias), * mult >> 15 (floor), rounding shift, clamp to [0, 2^bits - 1], - 2^(bits-1) */
static int8_t requant16(int32_t acc, int16_t bias, int16_t mult, int16_t sh, int bits)
{
	int16_t a = (int16_t)(uint16_t)(uint32_t)(acc + bias);
	int32_t v = ((int32_t)a * mult) >> 15, hi = (1 << bits) - 1;
	if (sh > 0)
		v = (v + (1 << (sh - 1))) >> sh;
	v = v < 0 ? 0 : v > hi ? hi : v;
	return (int8_t)(v - (1 << (bits - 1)));
}

/* block layout as ojzdl.c w_dw: tap k of channel o at (o / 16) * 160 + (slot / 2) * 32 + (o % 16) * 2 + slot % 2,
 * slot = k for taps 0..7 and 9 for tap 8; slot 8 is the pad slot (weight 0) */
static const int dw_slot[9] = { 0, 1, 2, 3, 4, 5, 6, 7, 9 };

static int32_t dot9(const int8_t *const r[3], int ox, int stride, int c, const int8_t *wt, int o)
{
	int32_t s = 0;
	for (int k = 0; k < 9; k++) {
		int ky = k / 3, kx = k % 3;
		int8_t w = wt[(size_t)(o / 16) * 160 + (size_t)(dw_slot[k] / 2) * 32 + (o % 16) * 2 + dw_slot[k] % 2];
		s += (int32_t)w * r[ky][(size_t)(ox * stride + kx) * c + o];
	}
	return s;
}

static void ref(const int8_t *const r[3], int wo, int c, int stride, const int8_t *wt, const int16_t *q, int bits, int8_t *dst)
{
	for (int ox = 0; ox < wo; ox++)
		for (int o = 0; o < c; o++)
			dst[(size_t)ox * c + o] = requant16(dot9(r, ox, stride, c, wt, o), q[o], q[c + o], q[2 * c + o], bits);
}

int main(int argc, char **argv)
{
	(void)argv;
	enum { MAXC = 512, MAXW = 208, MAXROW = (2 * MAXW + 1) * MAXC };
	static int8_t rows[3][MAXROW + 64] __attribute__((aligned(16))), wt[MAXC * 10] __attribute__((aligned(16)));
	static int8_t a[MAXW * MAXC + 64] __attribute__((aligned(16))), r[MAXW * MAXC];
	static int16_t q[3 * MAXC] __attribute__((aligned(16)));
	static const int cs[] = { 16, 32, 48, 64, 96, 128, 192, 256, 384, 512 }, wos[] = { 1, 2, 3, 4, 7, 13, 26, 52 };
	const int8_t *rp[3] = { rows[0], rows[1], rows[2] };
	int bad = 0, cases = 0;
	srand(7);
	for (int k = 0; k < 3; k++)
		for (size_t i = 0; i < sizeof(rows[k]); i++) rows[k][i] = (int8_t)rand();
	for (unsigned ic = 0; ic < sizeof(cs) / sizeof(*cs); ic++)
		for (unsigned iw = 0; iw < sizeof(wos) / sizeof(*wos); iw++)
			for (int stride = 1; stride <= 2; stride++)
				for (int bits = 2; bits <= 8; bits++) {
					int c = cs[ic], wo = wos[iw];
					if (argc > 1 && (wo > 13 || (bits != 2 && bits != 8)))
						continue;
					for (size_t i = 0; i < sizeof(wt); i++) wt[i] = (int8_t)rand();
					for (int o = 0; o < c; o++) {
						wt[(size_t)(o / 16) * 160 + 4 * 32 + (o % 16) * 2] = 0; /* pad slot */
						q[o] = (int16_t)rand();
						q[c + o] = (int16_t)rand();
						q[2 * c + o] = (int16_t)((o + iw) % 16);
					}
					/* MULQ.h gives 32767 for (-32768)^2 where the C path has 32768; after the
					 * rounding shift and the clamp both agree. Force that corner with shift 0
					 * and 15: on pixel 0 (A) in channels 0 and c-1, and on pixel wo-1 (B, or
					 * the tail for odd wo) in channels 1 and c-2 (bias is per channel). */
					for (int k = 0; k < 4; k++) {
						int o = (k & 1) ? c - 1 - k / 2 : k / 2, px = k < 2 ? 0 : wo - 1;
						if (k >= 2 && wo == 1)
							break;
						q[o] = (int16_t)(uint16_t)(uint32_t)(-32768 - dot9(rp, px, stride, c, wt, o));
						q[c + o] = -32768;
						q[2 * c + o] = (int16_t)((k & 1) ? 15 : 0);
					}
					memset(a, 0x55, sizeof(a));
					ref(rp, wo, c, stride, wt, q, bits, r);
					ojzdl_dw_row_mxu2(rows[0], rows[1], rows[2], wo, c, stride, wt, (const uint8_t *)q,
					                  (const uint8_t *)(q + c), (const uint8_t *)(q + 2 * c), bits, a);
					cases++;
					if (memcmp(a, r, (size_t)wo * c) || a[(size_t)wo * c] != 0x55) {
						bad++;
						printf("MISMATCH c %d wo %d stride %d bits %d\n", c, wo, stride, bits);
					}
				}
	printf("%s: %d cases, %d mismatches\n", bad ? "FAIL" : "PASS", cases, bad);
	if (argc > 1 || bad)
		return bad != 0;
	{
		/* yoloxn3 at 416x320: every depthwise shape (wo, ho, c, stride), with its count in the net */
		static const int shp[][5] = {
			{ 104, 80, 16, 1, 1 }, { 52, 40, 32, 2, 1 }, { 13, 10, 128, 1, 2 }, { 13, 10, 64, 1, 4 },
			{ 104, 80, 16, 2, 1 }, { 13, 10, 128, 2, 2 }, { 26, 20, 64, 1, 9 }, { 52, 40, 32, 1, 4 },
			{ 26, 20, 64, 2, 2 }, { 52, 40, 64, 1, 4 },
		};
		enum { R = 9 };
		double total = 0;
		for (unsigned s = 0; s < sizeof(shp) / sizeof(*shp); s++) {
			int wo = shp[s][0], ho = shp[s][1], c = shp[s][2], stride = shp[s][3];
			double best = 1e9, t;
			for (int o = 0; o < c; o++)
				q[o] = (int16_t)rand(), q[c + o] = 12345, q[2 * c + o] = 9;
			for (int k = 0; k < R; k++) {
				t = now();
				for (int y = 0; y < ho; y++)
					ojzdl_dw_row_mxu2(rows[0], rows[1], rows[2], wo, c, stride, wt, (const uint8_t *)q,
					                  (const uint8_t *)(q + c), (const uint8_t *)(q + 2 * c), 5, a);
				t = now() - t;
				if (t < best)
					best = t;
			}
			printf("dw %3dx%-3d c %3d stride %d  x%d %.3f ms  %.1f cycles per 16 channels at 1008 MHz\n", wo, ho, c,
			       stride, shp[s][4], best, best * 1008e3 / ((double)wo * ho * c / 16));
			total += best * shp[s][4];
		}
		printf("yoloxn3 depthwise total %.2f ms (best of %d per shape, x count; rows hot in L1)\n", total, R);
	}
	return 0;
}
