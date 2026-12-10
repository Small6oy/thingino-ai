/* eltest: the type 78 eltwise kernels, ojzdl_add_mxu2 (contiguous) and ojzdl_add_rows_mxu2 (output
 * pixels dst_stride apart, as when the add writes into a concat in place), against the C path's
 * arithmetic (ojzdl.c eltwise_c), bit for bit: every input pair for bits_in 2..6 and bits_out 2..8,
 * then strided rows with c 16..80 (and a c % 16 tail left to the caller) checking that the bytes
 * between pixels stay untouched; then a timing of both at yoloxn3's 104x80x16 add.
 * Must print PASS under QEMU and on the camera. usage: eltest.mips [quick]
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

/* as ojzdl.c: u = round_half_even((ua + ub) / 2), clamp to 2^bits_out - 1, minus 2^(bits_out-1) */
static int8_t mean(int8_t a, int8_t b, int bits_in, int bits_out)
{
	int off = 1 << (bits_in - 1), hi = (1 << bits_out) - 1, yo = 1 << (bits_out - 1);
	int s2 = a + b + 2 * off, k = s2 >> 1, u = k + ((s2 & 1) & (k & 1));
	if (u > hi)
		u = hi;
	return (int8_t)(u - yo);
}

int main(int argc, char **argv)
{
	enum { NPAIR = 64 * 64, MAXPX = 8320, MAXC = 80, PAD = 48 };
	static int8_t a[MAXPX * MAXC] __attribute__((aligned(16))), b[MAXPX * MAXC] __attribute__((aligned(16)));
	static int8_t d[MAXPX * (MAXC + PAD) + 64] __attribute__((aligned(16))), e[MAXPX * (MAXC + PAD) + 64];
	static const int cs[] = { 16, 24, 32, 48, 64, 80 };
	static const size_t npxs[] = { 1, 7, 130 };
	int bad = 0, cases = 0;
	(void)argv;
	srand(5);
	/* contiguous: every pair of inputs in [-2^(bits_in-1), 2^(bits_in-1) - 1] */
	for (int bi = 2; bi <= 6; bi++)
		for (int bo = 2; bo <= 8; bo++) {
			int off = 1 << (bi - 1), n = 0;
			for (int x = -off; x < off; x++)
				for (int y = -off; y < off; y++)
					a[n] = (int8_t)x, b[n] = (int8_t)y, n++;
			while (n % 16) /* pad to whole vectors with valid values */
				a[n] = b[n] = 0, n++;
			memset(d, 0x55, (size_t)n + 16);
			size_t done = ojzdl_add_mxu2(a, b, (size_t)n, bi, bo, d);
			cases++;
			for (int i = 0; i < n; i++)
				if (d[i] != mean(a[i], b[i], bi, bo)) {
					bad++;
					printf("MISMATCH add bits %d->%d at %d\n", bi, bo, i);
					break;
				}
			if (done != (size_t)n || d[n] != 0x55) {
				bad++;
				printf("MISMATCH add bits %d->%d: done %zu of %d or wrote past\n", bi, bo, done, n);
			}
		}
	/* strided: output pixels c + 48 apart, the gaps untouched; c % 16 is left to the caller */
	for (unsigned ic = 0; ic < sizeof(cs) / sizeof(*cs); ic++)
		for (unsigned ip = 0; ip < sizeof(npxs) / sizeof(*npxs); ip++)
			for (int bi = 2; bi <= 6; bi += 2)
				for (int bo = 2; bo <= 8; bo += 3) {
					size_t c = (size_t)cs[ic], npx = npxs[ip], ds = c + PAD, c16 = c & ~(size_t)15;
					int off = 1 << (bi - 1);
					if (argc > 1 && npx > 7)
						continue;
					for (size_t i = 0; i < npx * c; i++)
						a[i] = (int8_t)(rand() % (2 * off) - off), b[i] = (int8_t)(rand() % (2 * off) - off);
					memset(d, 0x55, npx * ds + 16);
					memset(e, 0x55, npx * ds + 16);
					for (size_t p = 0; p < npx; p++)
						for (size_t i = 0; i < c16; i++)
							e[p * ds + i] = mean(a[p * c + i], b[p * c + i], bi, bo);
					size_t done = ojzdl_add_rows_mxu2(a, b, npx, c, bi, bo, d, ds);
					cases++;
					if (done != c16 || memcmp(d, e, npx * ds + 16)) {
						bad++;
						printf("MISMATCH add_rows c %zu npx %zu bits %d->%d\n", c, npx, bi, bo);
					}
				}
	printf("%s: %d cases, %d mismatches\n", bad ? "FAIL" : "PASS", cases, bad);
	if (argc > 1 || bad)
		return bad != 0;
	{
		enum { R = 9, NPX = 8320, C = 16 };
		double t0 = 1e9, t1 = 1e9, t;
		for (int k = 0; k < R; k++) {
			t = now(); ojzdl_add_mxu2(a, b, (size_t)NPX * C, 5, 5, d); t = now() - t; if (t < t0) t0 = t;
			t = now(); ojzdl_add_rows_mxu2(a, b, NPX, C, 5, 5, d, 2 * C); t = now() - t; if (t < t1) t1 = t;
		}
		printf("add 104x80x16: contiguous %.3f ms, into a 32-channel concat %.3f ms (best of %d)\n", t0, t1, R);
	}
	return 0;
}
