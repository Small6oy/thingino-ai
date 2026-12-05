/*
 * conv_mxu2: see conv_mxu2.h.
 *
 * Copyright (C) 2026 Thingino Project
 * SPDX-License-Identifier: MIT
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "conv_mxu2.h"
#if CONV_HAVE_MXU2
#include "../ojzdl/ojzdl_mxu2.h"
#endif

#define STRIP 32	/* output pixels per im2col strip (a multiple of 4) */

/* d = s ^ 0x80 per byte (x - 128 as int8), 4 bytes at a time */
static inline void xor80(uint8_t *d, const uint8_t *s, int n)
{
	int q = 0;

	for (; q + 4 <= n; q += 4) {
		uint32_t v;

		memcpy(&v, s + q, 4);
		v ^= 0x80808080u;
		memcpy(d + q, &v, 4);
	}
	for (; q < n; q++)
		d[q] = s[q] ^ 0x80;
}

static int rup(int v, int n) { return (v + n - 1) / n * n; }

int mx2_prepare(struct mx2conv *c, const int8_t *w, int kh, int kw, int oc, int ic)
{
	int taps = kh * kw, k = taps * ic;

	c->kp = rup(k, 16), c->ocp = rup(oc, 4);
	c->w = calloc((size_t)c->ocp * (size_t)c->kp, 1);
	c->fold = calloc((size_t)oc, sizeof(int32_t));
	if (!c->w || !c->fold)
		return mx2_free(c), -1;
	for (int t = 0; t < taps; t++)
		for (int o = 0; o < oc; o++)
			for (int i = 0; i < ic; i++) {
				int8_t v = w[((long)t * oc + o) * ic + i];

				if (v == -128)
					return mx2_free(c), -1;
				c->w[(long)o * c->kp + t * ic + i] = v;
				c->fold[o] += 128 * v;
			}
	return 0;
}

void mx2_free(struct mx2conv *c)
{
	free(c->w), free(c->fold);
	c->w = NULL, c->fold = NULL;
}

size_t mx2_scratch_bytes(const struct mx2conv *c, int oc)
{
	(void)oc;
	return (size_t)STRIP * (size_t)c->kp + (size_t)STRIP * (size_t)c->ocp * 4 + 16;
}

/* acc[p][o] = sum_k x[p][k] * w[o][k], npx % 4 == 0, kp % 16 == 0, co % 4 == 0 */
static void dot(const int8_t *x, int npx, int kp, const int8_t *w, int co, int32_t *acc)
{
#if CONV_HAVE_MXU2
	ojzdl_head4x4_mxu2(x, (size_t)npx, kp, w, co, acc);
#else
	for (int p = 0; p < npx; p++)
		for (int o = 0; o < co; o++) {
			int32_t s = 0;

			for (int k = 0; k < kp; k++)
				s += (int32_t)x[(long)p * kp + k] * w[(long)o * kp + k];
			acc[(long)p * co + o] = s;
		}
#endif
}

void mx2_conv(const struct mx2conv *c, int kh, int kw, int stride, int pad, int pad_x, int padval, int oc, int ic,
	      const uint8_t *x, int H, int W, int ps, int32_t *S, void *scratch)
{
	int OH = (H + 2 * pad + pad_x - kh) / stride + 1;
	int OW = (W + 2 * pad + pad_x - kw) / stride + 1;
	long npx = (long)OH * OW;
	int kp = c->kp, co = c->ocp, k = kh * kw * ic;
	int8_t *xs = (int8_t *)(((uintptr_t)scratch + 15) & ~(uintptr_t)15);
	int32_t *acc = (int32_t *)(void *)(xs + (size_t)STRIP * (size_t)kp);
	uint8_t padb = (uint8_t)((uint8_t)padval ^ 0x80);

	for (long p0 = 0; p0 < npx; p0 += STRIP) {
		int n = npx - p0 < STRIP ? (int)(npx - p0) : STRIP;
		int n4 = rup(n, 4);

		for (int j = 0; j < n4; j++) {
			uint8_t *d = (uint8_t *)xs + (size_t)j * kp;

			if (j >= n) {		/* strip padding: any data, the outputs are dropped */
				memset(d, 0, (size_t)kp);
				continue;
			}
			long p = p0 + j;
			int oy = (int)(p / OW), ox = (int)(p % OW);
			int y0 = oy * stride - pad, x0 = ox * stride - pad;

			for (int ky = 0; ky < kh; ky++, d += (size_t)kw * ic) {
				int iy = y0 + ky;

				if (iy < 0 || iy >= H) {
					memset(d, padb, (size_t)kw * ic);
				} else if (x0 >= 0 && x0 + kw <= W) {
					const uint8_t *sp = x + ((long)iy * W + x0) * ps;

					if (ps == ic) {
						xor80(d, sp, kw * ic);
					} else {
						for (int kx = 0; kx < kw; kx++)
							for (int i = 0; i < ic; i++)
								d[kx * ic + i] = sp[(long)kx * ps + i] ^ 0x80;
					}
				} else {
					for (int kx = 0; kx < kw; kx++) {
						int ix = x0 + kx;

						if (ix < 0 || ix >= W)
							memset(d + kx * ic, padb, (size_t)ic);
						else
							for (int i = 0; i < ic; i++)
								d[kx * ic + i] = x[((long)iy * W + ix) * ps + i] ^ 0x80;
					}
				}
			}
			memset(d, 0, (size_t)(kp - k));
		}
		dot(xs, n4, kp, c->w, co, acc);
		for (int j = 0; j < n; j++)
			for (int o = 0; o < oc; o++)
				S[(p0 + j) * oc + o] = acc[(long)j * co + o] + c->fold[o];
	}
}

void mx2_dw(const int8_t *w, int kh, int kw, int stride, int pad, int pad_x, int padval, int oc, const uint8_t *x, int H, int W, int ps,
	    int32_t *S)
{
	int OH = (H + 2 * pad + pad_x - kh) / stride + 1;
	int OW = (W + 2 * pad + pad_x - kw) / stride + 1;

	for (int oy = 0; oy < OH; oy++)
		for (int ox = 0; ox < OW; ox++) {
			int32_t *acc = S + ((long)oy * OW + ox) * oc;

			memset(acc, 0, sizeof(int32_t) * (size_t)oc);
			for (int ky = 0; ky < kh; ky++)
				for (int kx = 0; kx < kw; kx++) {
					int iy = oy * stride + ky - pad, ix = ox * stride + kx - pad;
					const int8_t *wr = w + ((long)ky * kw + kx) * oc;

					if (iy < 0 || iy >= H || ix < 0 || ix >= W) {
						for (int c = 0; c < oc; c++)
							acc[c] += wr[c] * padval;
					} else {
						const uint8_t *xp = x + ((long)iy * W + ix) * ps;

						for (int c = 0; c < oc; c++)
							acc[c] += wr[c] * (int)xp[c];
					}
				}
		}
}

static inline int rint_nearest(float f)
{
#if defined(__mips__)
	int r;

	__asm__("cvt.w.s %0, %1" : "=f"(r) : "f"(f));	/* FCSR rounding mode: nearest even (never changed) */
	return r;
#else
	return (int)lrintf(f);
#endif
}

static inline float clampf(float v)
{
	return v < -1.0f ? -1.0f : v > 32768.0f ? 32768.0f : v;
}

static inline int clampt(int t)
{
	return t < 0 ? -1 : t > 32767 ? 32767 : t;
}

void mx2_requant_lut(const int32_t *S, int npx, int noc, const int32_t *B, const float *Fl, const uint8_t *lut, uint8_t *q)
{
	for (int p = 0; p < npx; p++) {
		const int32_t *s = S + (long)p * noc;
		uint8_t *o = q + (long)p * noc;
		int c = 0;

		for (; c + 4 <= noc; c += 4) {
			float f0 = clampf((float)(s[c] + B[c]) * Fl[c]), f1 = clampf((float)(s[c + 1] + B[c + 1]) * Fl[c + 1]);
			float f2 = clampf((float)(s[c + 2] + B[c + 2]) * Fl[c + 2]), f3 = clampf((float)(s[c + 3] + B[c + 3]) * Fl[c + 3]);
			int t0 = rint_nearest(f0), t1 = rint_nearest(f1), t2 = rint_nearest(f2), t3 = rint_nearest(f3);

			o[c] = lut[clampt(t0) + 1], o[c + 1] = lut[clampt(t1) + 1];
			o[c + 2] = lut[clampt(t2) + 1], o[c + 3] = lut[clampt(t3) + 1];
		}
		for (; c < noc; c++)
			o[c] = lut[clampt(rint_nearest(clampf((float)(s[c] + B[c]) * Fl[c]))) + 1];
	}
}
