/* pwtest: ojzdl_pw_mxu2 (1x1 conv, 4 px x 32 outputs + a 16-output tail, L1 pixel chunks) against
 * the C path's arithmetic (ojzdl.c dot_pw + requant16), bit for bit, over shapes that take every
 * path: co % 32 == 0 and == 16, chunked (input > 16 KB, weights < 32 KB) and group-outer, partial
 * last chunks, npx % 4 != 0, bits 2..8, every shift 0..15, the full int16 mult range with forced
 * (acc + bias) = mult = -32768 corners, output pixel stride co and co + 48 (the bytes between
 * pixels untouched), then timings at yoloxn3's 1x1 shapes.
 * Must print PASS under QEMU and on the camera. usage: pwtest.mips [quick]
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

/* block layout: input pair cp of output o at ((o / 16) * (ci / 2) + cp) * 32 + (o % 16) * 2 */
static int32_t dot(const int8_t *xp, int ci, const int8_t *wp, int o)
{
	const int8_t *b = wp + (size_t)(o / 16) * ci * 16 + (o % 16) * 2;
	int32_t s = 0;
	for (int cp = 0; cp < ci / 2; cp++, b += 32)
		s += (int32_t)xp[2 * cp] * b[0] + (int32_t)xp[2 * cp + 1] * b[1];
	return s;
}

static void ref(const int8_t *x, size_t npx, int ci, const int8_t *wp, int co, const int16_t *q, int bits, int8_t *dst)
{
	for (size_t p = 0; p < npx; p++)
		for (int o = 0; o < co; o++)
			dst[p * co + o] = requant16(dot(x + p * ci, ci, wp, o), q[o], q[co + o], q[2 * co + o], bits);
}

int main(int argc, char **argv)
{
	(void)argv;
	enum { MAXX = 8320 * 32, MAXW = 256 * 272, MAXO = 8320 * 32, MAXS = 520 * (256 + 48) };
	static int8_t x[MAXX + 64] __attribute__((aligned(16))), w[MAXW + 64] __attribute__((aligned(16)));
	static int8_t a[MAXO + 64] __attribute__((aligned(16))), r[MAXO + 64], e[MAXS + 64];
	static int16_t q[3 * 256] __attribute__((aligned(16)));
	static const int cis[] = { 16, 32, 48, 64, 128, 144, 256, 272 }, cos_[] = { 16, 32, 48, 64, 80, 128, 256 };
	static const size_t npxs[] = { 3, 4, 7, 32, 130, 133, 520 }; /* MAXS covers 520 px at co 256 + 48 */
	int bad = 0, cases = 0;
	srand(7);
	for (size_t i = 0; i < sizeof(x); i++) x[i] = (int8_t)rand();
	for (size_t i = 0; i < sizeof(w); i++) w[i] = (int8_t)rand();
	for (unsigned ic = 0; ic < sizeof(cis) / sizeof(*cis); ic++)
		for (unsigned oc = 0; oc < sizeof(cos_) / sizeof(*cos_); oc++)
			for (unsigned pc = 0; pc < sizeof(npxs) / sizeof(*npxs); pc++)
				for (int bits = 2; bits <= 8; bits++) {
					int ci = cis[ic], co = cos_[oc];
					size_t npx = npxs[pc], done;
					if (argc > 1 && (npx > 133 || (bits != 2 && bits != 8)))
						continue;
					for (int o = 0; o < co; o++) {
						q[o] = (int16_t)rand();
						q[co + o] = (int16_t)rand();
						q[2 * co + o] = (int16_t)((o + pc) % 16);
					}
					/* MULQ.h gives 32767 for (-32768)^2 where the C path has 32768; after the
					 * rounding shift and the clamp both agree. Force that corner on pixel 0 of
					 * the first and last output, with shift 0 and 15. */
					for (int k = 0; k < 2; k++) {
						int o = k ? co - 1 : 0;
						q[o] = (int16_t)(uint16_t)(uint32_t)(-32768 - dot(x, ci, w, o));
						q[co + o] = -32768;
						q[2 * co + o] = (int16_t)(k ? 15 : 0);
					}
					ref(x, npx & ~(size_t)3, ci, w, co, q, bits, r);
					for (int sk = 0; sk < 2; sk++) { /* output pixel stride co, then co + 48 */
						size_t ds = (size_t)co + (sk ? 48 : 0), nbytes = (npx & ~(size_t)3) * ds + 16;
						memset(a, 0x55, nbytes);
						memset(e, 0x55, nbytes);
						for (size_t p = 0; p < (npx & ~(size_t)3); p++)
							memcpy(e + p * ds, r + p * co, (size_t)co);
						done = ojzdl_pw_mxu2(x, npx, ci, w, co, (const uint8_t *)q, (const uint8_t *)(q + co),
						                     (const uint8_t *)(q + 2 * co), bits, a, ds);
						cases++;
						if (done != (npx & ~(size_t)3) || memcmp(a, e, nbytes)) {
							bad++;
							printf("MISMATCH ci %d co %d npx %zu bits %d stride %zu\n", ci, co, npx, bits, ds);
						}
					}
				}
	printf("%s: %d cases, %d mismatches\n", bad ? "FAIL" : "PASS", cases, bad);
	if (argc > 1 || bad)
		return bad != 0;
	{
		/* yoloxn3 at 416x320: every 1x1 shape, with its count in the net */
		static const int shp[][4] = {
			{ 130, 256, 64, 1 }, { 130, 128, 256, 2 }, { 130, 256, 256, 2 }, { 130, 64, 64, 4 },
			{ 130, 128, 128, 5 }, { 130, 256, 128, 6 }, { 520, 64, 128, 1 }, { 520, 64, 64, 15 },
			{ 520, 256, 64, 2 }, { 520, 128, 128, 3 }, { 520, 128, 64, 6 }, { 2080, 32, 64, 1 },
			{ 2080, 128, 32, 2 }, { 2080, 64, 32, 2 }, { 2080, 64, 64, 7 }, { 2080, 32, 32, 8 },
			{ 8320, 16, 32, 1 }, { 8320, 32, 32, 1 }, { 8320, 16, 16, 2 }, { 8320, 32, 16, 2 },
		};
		enum { R = 9 };
		double total = 0;
		for (unsigned s = 0; s < sizeof(shp) / sizeof(*shp); s++) {
			int npx = shp[s][0], ci = shp[s][1], co = shp[s][2];
			double best = 1e9, t;
			for (int o = 0; o < co; o++)
				q[o] = (int16_t)rand(), q[co + o] = 12345, q[2 * co + o] = 9;
			for (int k = 0; k < R; k++) {
				t = now();
				ojzdl_pw_mxu2(x, npx, ci, w, co, (const uint8_t *)q, (const uint8_t *)(q + co),
				              (const uint8_t *)(q + 2 * co), 4, a, (size_t)co);
				t = now() - t;
				if (t < best)
					best = t;
			}
			printf("pw %4d px %3d -> %3d  x%-2d %.3f ms  %.2f GMAC/s\n", npx, ci, co, shp[s][3], best,
			       (double)npx * ci * co / best / 1e6);
			total += best * shp[s][3];
		}
		printf("yoloxn3 1x1 total %.2f ms (best of %d per shape, x count)\n", total, R);
	}
	return 0;
}
