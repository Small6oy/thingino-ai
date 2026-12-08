/* headtest: the MXU2 head kernels (ojzdl_head4x4_mxu2, ojzdl_head4_mxu2 / ojzdl_head_mxu2) against
 * C, bit for bit, over shapes that take every remainder path; then timings at the yoloxn3 stride-8
 * head shape (2080 px, 128 -> 24) and of the float epilogue as ojzdl.c writes it vs unrolled.
 * Must print PASS under QEMU (-cpu XBurstR2) and on the camera. usage: headtest.mips [quick]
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
static void ref(const int8_t *x, size_t npx, int ci, const int8_t *w, int co, int32_t *acc)
{
	for (size_t p = 0; p < npx; p++)
		for (int o = 0; o < co; o++) {
			int32_t s = 0;
			for (int c = 0; c < ci; c++) s += (int32_t)x[p * ci + c] * w[o * ci + c];
			acc[p * co + o] = s;
		}
}
int main(int argc, char **argv)
{
	(void)argv;
	static int8_t x[2083 * 272] __attribute__((aligned(16))), w[33 * 272] __attribute__((aligned(16)));
	static int32_t a[2083 * 33 + 1], b[2083 * 33 + 1], r[2083 * 33 + 1];
	static const int cis[] = { 16, 32, 48, 64, 128, 144, 256, 272 }, cos_[] = { 1, 3, 4, 8, 24, 25, 33 };
	static const size_t npxs[] = { 1, 3, 4, 5, 7, 32, 130, 2080, 2083 };
	int bad = 0, cases = 0;
	srand(7);
	/* pair sums within int16: |x| <= 64, |w| <= 127 -> 2 * 64 * 127 = 16256 */
	for (size_t i = 0; i < sizeof(x); i++) x[i] = (int8_t)(rand() % 129 - 64);
	for (size_t i = 0; i < sizeof(w); i++) w[i] = (int8_t)(rand() % 255 - 127);
	for (unsigned ic = 0; ic < sizeof(cis) / sizeof(*cis); ic++)
		for (unsigned oc = 0; oc < sizeof(cos_) / sizeof(*cos_); oc++)
			for (unsigned pc = 0; pc < sizeof(npxs) / sizeof(*npxs); pc++) {
				int ci = cis[ic], co = cos_[oc]; size_t npx = npxs[pc];
				if (argc > 1 && npx > 130) continue;
				memset(a, 0x55, sizeof(a)); memset(b, 0x55, sizeof(b));
				ref(x, npx, ci, w, co, r);
				ojzdl_head4x4_mxu2(x, npx, ci, w, co, a);
				if (ci <= 256) ojzdl_head4_mxu2(x, npx, ci, w, co, b); else ojzdl_head_mxu2(x, npx, ci, w, co, b);
				cases++;
				if (memcmp(a, r, npx * co * 4) || memcmp(b, r, npx * co * 4) || a[npx * co] != 0x55555555) {
					bad++; printf("MISMATCH ci %d co %d npx %zu\n", ci, co, npx);
				}
			}
	/* check ojzdl_head_scale_mxu2 bitwise over co in cos_ and npx in {1, 3, 4, 32} */
	{
		static int32_t hb[33];
		static float hsc[33], yv[32 * 33], yr[32 * 33];
		static const size_t hnpxs[] = { 1, 3, 4, 32 };
		for (int o = 0; o < 33; o++)
			hb[o] = rand() % 100000 - 50000, hsc[o] = 0.001f * (o + 1);
		for (unsigned oc = 0; oc < sizeof(cos_) / sizeof(*cos_); oc++)
			for (unsigned pc = 0; pc < sizeof(hnpxs) / sizeof(*hnpxs); pc++) {
				int co = cos_[oc]; size_t npx = hnpxs[pc];
				ref(x, npx, 16, w, co, r);
				for (size_t p = 0; p < npx; p++)
					for (int o = 0; o < co; o++)
						yr[p * co + o] = (float)(r[p * co + o] + hb[o]) * hsc[o];
				ojzdl_head_scale_mxu2(r, npx, co, hb, hsc, yv);
				cases++;
				if (memcmp(yv, yr, npx * co * sizeof(float))) {
					bad++; printf("SCALE MISMATCH co %d npx %zu\n", co, npx);
				}
			}
	}
	/* check ojzdl_copy_rows_mxu2 over row_bytes and non-contiguous strides */
	{
		static uint8_t csrc[32 * 200], cdst[32 * 200], cref[32 * 200];
		static const size_t rbs[] = { 3, 15, 16, 24, 32, 48, 64, 80, 128 };
		for (size_t i = 0; i < sizeof(csrc); i++) csrc[i] = (uint8_t)rand();
		for (unsigned ri = 0; ri < sizeof(rbs) / sizeof(*rbs); ri++) {
			size_t rb = rbs[ri], ss = rb + 17, ds = rb + 31, nr = 17;
			memset(cdst, 0xa5, sizeof(cdst));
			memset(cref, 0xa5, sizeof(cref));
			ojzdl_copy_rows_mxu2(cdst + 3, ds, csrc + 5, ss, rb, nr);
			for (size_t p = 0; p < nr; p++)
				memcpy(cref + 3 + p * ds, csrc + 5 + p * ss, rb);
			cases++;
			if (memcmp(cdst, cref, sizeof(cdst))) {
				bad++; printf("COPY_ROWS MISMATCH row_bytes %zu\n", rb);
			}
		}
	}
	printf("%s: %d cases, %d mismatches\n", bad ? "FAIL" : "PASS", cases, bad);
	if (argc > 1) return bad != 0;
	{
		enum { NPX = 2080, CI = 128, CO = 24, R = 50 };
		static int32_t q[CO]; static float y[NPX * CO], y2[NPX * CO], y3[NPX * CO], sc[CO];
		for (int o = 0; o < CO; o++) q[o] = rand() % 100000 - 50000, sc[o] = 0.001f * (o + 1);
		double t4 = 1e9, t44 = 1e9, e0 = 1e9, e1 = 1e9, e2 = 1e9, t;
		for (int k = 0; k < R; k++) {
			t = now(); ojzdl_head4_mxu2(x, NPX, CI, w, CO, b); t = now() - t; if (t < t4) t4 = t;
			t = now(); ojzdl_head4x4_mxu2(x, NPX, CI, w, CO, a); t = now() - t; if (t < t44) t44 = t;
			t = now();
			for (int p = 0; p < NPX; p++) for (int o = 0; o < CO; o++) y[p * CO + o] = (float)(a[p * CO + o] + q[o]) * sc[o];
			t = now() - t; if (t < e0) e0 = t;
			t = now();
			for (int p = 0; p < NPX; p++) {
				const int32_t *ap = a + p * CO; float *d = y2 + p * CO;
				for (int o = 0; o < CO; o += 4) {
					float f0 = (float)(ap[o] + q[o]), f1 = (float)(ap[o + 1] + q[o + 1]);
					float f2 = (float)(ap[o + 2] + q[o + 2]), f3 = (float)(ap[o + 3] + q[o + 3]);
					d[o] = f0 * sc[o]; d[o + 1] = f1 * sc[o + 1]; d[o + 2] = f2 * sc[o + 2]; d[o + 3] = f3 * sc[o + 3];
				}
			}
			t = now() - t; if (t < e1) e1 = t;
			t = now(); ojzdl_head_scale_mxu2(a, NPX, CO, q, sc, y3); t = now() - t; if (t < e2) e2 = t;
		}
		printf("head4 %.3f ms  head4x4 %.3f ms  epilogue %.3f ms  epilogue-unrolled %.3f ms  head_scale %.3f ms (same: %s)  best of %d\n",
		       t4, t44, e0, e1, e2, (memcmp(y, y2, sizeof(y)) || memcmp(y, y3, sizeof(y))) ? "NO" : "yes", R);
	}
	return bad != 0;
}
