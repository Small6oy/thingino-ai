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
#include "mxu2.h"
#include "ojzdl_mxu2.h"
#if !OJZDL_HAVE_MXU2
#error "OGX_MXU2 requires OJZDL_MXU2 and linking ../ojzdl/ojzdl_mxu2.c"
#endif
#endif

#define STRIP 32	/* output pixels per im2col strip (a multiple of 4) */
#define PW_I16_MAX_IC 32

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

#if CONV_HAVE_MXU2
/* the same on 16 bytes per step (LU1Q, XORIB, SU1Q: any alignment); n % 16 == 0 */
static inline void xor80_v(uint8_t *d, const uint8_t *s, int n)
{
	ojzdl_input_mxu2(s, (size_t)n, (int8_t *)d);
}
#endif

static int rup(int v, int n) { return (v + n - 1) / n * n; }

int mx2_prepare(struct mx2conv *c, const int8_t *w, int kh, int kw, int oc, int ic)
{
	int taps = kh * kw, k = taps * ic;
	size_t wbytes;
	void *wp = NULL;

	c->kp = rup(k, 16), c->ocp = rup(oc, 4);
	c->wi16 = NULL;
	wbytes = (size_t)c->ocp * (size_t)c->kp;
	if (posix_memalign(&wp, 16, wbytes ? wbytes : 16))
		wp = NULL;
	c->w = wp;
	c->fold = calloc((size_t)oc, sizeof(int32_t));
	if (!c->w || !c->fold)
		return mx2_free(c), -1;
	memset(c->w, 0, wbytes);
	for (int t = 0; t < taps; t++)
		for (int o = 0; o < oc; o++)
			for (int i = 0; i < ic; i++) {
				int8_t v = w[((long)t * oc + o) * ic + i];

				if (v == -128)
					return mx2_free(c), -1;
				c->w[(long)o * c->kp + t * ic + i] = v;
				c->fold[o] += 128 * v;
			}
	if (kh == 1 && kw == 1 && (ic & 15) == 0 && (oc & 15) == 0 && ic <= PW_I16_MAX_IC) {
		void *wp16 = NULL;

		if (posix_memalign(&wp16, 16, (size_t)oc * (size_t)ic * sizeof(int16_t)))
			return mx2_free(c), -1;
		c->wi16 = wp16;
		for (int og = 0; og < oc / 16; og++)
			for (int p = 0; p < ic / 2; p++)
				for (int v = 0; v < 4; v++)
					for (int o = 0; o < 4; o++) {
						int oci = 16 * og + 4 * v + o;
						size_t dst = ((((size_t)og * (size_t)(ic / 2) + (size_t)p) * 4 + (size_t)v) * 4 + (size_t)o) * 2;

						c->wi16[dst + 0] = (int16_t)w[(long)oci * ic + 2 * p];
						c->wi16[dst + 1] = (int16_t)w[(long)oci * ic + 2 * p + 1];
					}
	}
	return 0;
}

void mx2_free(struct mx2conv *c)
{
	free(c->w), free(c->wi16), free(c->fold);
	c->w = NULL, c->wi16 = NULL, c->fold = NULL;
}

size_t mx2_scratch_bytes(const struct mx2conv *c, int oc)
{
	(void)oc;
	return (size_t)STRIP * (size_t)c->kp + (size_t)STRIP * (size_t)c->ocp * 4 + (size_t)c->ocp * 8 + 16;
}

#if CONV_HAVE_MXU2
#define C3_DOT(p)                                                                       \
	DOTPS(8, p, 4, DF_H) DOTPS(9, p, 5, DF_H) DOTPS(10, p, 6, DF_H) DOTPS(11, p, 7, DF_H) \
	DADDS(12 + 4 * (p), 8, 31, DF_W) DADDS(13 + 4 * (p), 9, 31, DF_W)                 \
	DADDS(14 + 4 * (p), 10, 31, DF_W) DADDS(15 + 4 * (p), 11, 31, DF_W)
#define C3_DOT0(p)                                                                      \
	DOTPS(8, p, 4, DF_H) DOTPS(9, p, 5, DF_H) DOTPS(10, p, 6, DF_H) DOTPS(11, p, 7, DF_H) \
	DOTPS(12 + 4 * (p), 8, 31, DF_W) DOTPS(13 + 4 * (p), 9, 31, DF_W)                 \
	DOTPS(14 + 4 * (p), 10, 31, DF_W) DOTPS(15 + 4 * (p), 11, 31, DF_W)
#define C3_CHUNK0(k)                                                                    \
	LU1Q(0, (k) * 16, GP0) LU1Q(1, (k) * 16, GP1) LU1Q(2, (k) * 16, GP2) LU1Q(3, (k) * 16, GP3) \
	LU1Q(4, (k) * 16, GP4) LU1Q(5, (k) * 16, GP5) LU1Q(6, (k) * 16, GP6) LU1Q(7, (k) * 16, GP7) \
	C3_DOT0(0) C3_DOT0(1) C3_DOT0(2) C3_DOT0(3)
#define C3_CHUNK(k)                                                                     \
	LU1Q(0, (k) * 16, GP0) LU1Q(1, (k) * 16, GP1) LU1Q(2, (k) * 16, GP2) LU1Q(3, (k) * 16, GP3) \
	LU1Q(4, (k) * 16, GP4) LU1Q(5, (k) * 16, GP5) LU1Q(6, (k) * 16, GP6) LU1Q(7, (k) * 16, GP7) \
	C3_DOT(0) C3_DOT(1) C3_DOT(2) C3_DOT(3)
#define C3_IN "r"(x0), "r"(x1), "r"(x2), "r"(x3), "r"(w0), "r"(w1), "r"(w2), "r"(w3)

static const uint8_t c3_hsum_ctl[4][16] __attribute__((aligned(16))) = {
	{ 0, 2, 4, 6, 1, 3, 5, 7, 16, 18, 20, 22, 17, 19, 21, 23 },
	{ 8, 10, 12, 14, 9, 11, 13, 15, 24, 26, 28, 30, 25, 27, 29, 31 },
	{ 0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15 },
	{ 16, 18, 20, 22, 24, 26, 28, 30, 17, 19, 21, 23, 25, 27, 29, 31 },
};

/* Interleaved 2-pixel horizontal sum: v28..v30 = c3_hsum_ctl[0..2], v7 = c3_hsum_ctl[3],
 * p0 uses v8..v11 (result in v10), p1 uses v0..v3 (result in v2). */
#define C3_SUM2(p0, p1) \
	SHUFV(8,  13 + 4 * (p0), 12 + 4 * (p0), 28) SHUFV(0,  13 + 4 * (p1), 12 + 4 * (p1), 28) \
	SHUFV(9,  13 + 4 * (p0), 12 + 4 * (p0), 29) SHUFV(1,  13 + 4 * (p1), 12 + 4 * (p1), 29) \
	ADD(8, 8, 9, DF_W)                          ADD(0, 0, 1, DF_W) \
	SHUFV(9,  15 + 4 * (p0), 14 + 4 * (p0), 28) SHUFV(1,  15 + 4 * (p1), 14 + 4 * (p1), 28) \
	SHUFV(10, 15 + 4 * (p0), 14 + 4 * (p0), 29) SHUFV(2,  15 + 4 * (p1), 14 + 4 * (p1), 29) \
	ADD(9, 9, 10, DF_W)                         ADD(1, 1, 2, DF_W) \
	SHUFV(10, 9, 8, 30)                         SHUFV(2, 1, 0, 30) \
	SHUFV(11, 9, 8, 7)                          SHUFV(3, 1, 0, 7) \
	ADD(10, 10, 11, DF_W)                       ADD(2, 2, 3, DF_W)
#endif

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

#if CONV_HAVE_MXU2

/* Zero-copy 3x3 dot kernel reading directly from the 3 pre-XORed ring rows r0..r2 (rowbytes = 3 * ic, rowbytes % 16 == 0,
 * kp = 3 * rowbytes, npx % 4 == 0, co % 4 == 0). */
static void mx2_dot4x4_3x3(const int8_t *r0, const int8_t *r1, const int8_t *r2, int npx, int xstep, int rowbytes,
			   const int8_t *w, int co, int32_t *acc)
{
	int nc_row = rowbytes / 16, kp = 3 * rowbytes, o4 = co & ~3;
	const int8_t *rows[3] = { r0, r1, r2 };

	{
		register const void *ctl __asm__("$8") = c3_hsum_ctl;

		__asm__ volatile(LI(31, 1, DF_H) LU1Q(28, 0, GP0) LU1Q(29, 16, GP0) LU1Q(30, 32, GP0)
				 : : "r"(ctl), "m"(c3_hsum_ctl) : "memory");
	}
	for (int px = 0; px < npx; px += 4)
		for (int o = 0; o < o4; o += 4) {
			for (int ky = 0; ky < 3; ky++) {
				const int8_t *xb = rows[ky] + (size_t)px * (size_t)xstep;
				register const int8_t *x0 __asm__("$8") = xb;
				register const int8_t *x1 __asm__("$9") = xb + xstep;
				register const int8_t *x2 __asm__("$10") = xb + 2 * xstep;
				register const int8_t *x3 __asm__("$11") = xb + 3 * xstep;
				register const int8_t *w0 __asm__("$12") = w + (size_t)o * (size_t)kp + (size_t)ky * (size_t)rowbytes;
				register const int8_t *w1 __asm__("$13") = w0 + kp;
				register const int8_t *w2 __asm__("$14") = w1 + kp;
				register const int8_t *w3 __asm__("$15") = w2 + kp;
				int k = 0;

				if (ky == 0) {
					if (nc_row == 3) {
						__asm__ volatile(C3_CHUNK0(0) C3_CHUNK(1) C3_CHUNK(2) : : C3_IN : "memory");
						continue;
					}
					if (nc_row >= 4) {
						__asm__ volatile(C3_CHUNK0(0) C3_CHUNK(1) C3_CHUNK(2) C3_CHUNK(3) : : C3_IN : "memory");
						x0 += 64, x1 += 64, x2 += 64, x3 += 64;
						w0 += 64, w1 += 64, w2 += 64, w3 += 64;
						k = 4;
					} else {
						__asm__ volatile(C3_CHUNK0(0) : : C3_IN : "memory");
						x0 += 16, x1 += 16, x2 += 16, x3 += 16;
						w0 += 16, w1 += 16, w2 += 16, w3 += 16;
						k = 1;
					}
				} else if (nc_row == 3) {
					__asm__ volatile(C3_CHUNK(0) C3_CHUNK(1) C3_CHUNK(2) : : C3_IN : "memory");
					continue;
				}
				for (; k + 4 <= nc_row; k += 4) {
					__asm__ volatile(C3_CHUNK(0) C3_CHUNK(1) C3_CHUNK(2) C3_CHUNK(3) : : C3_IN : "memory");
					x0 += 64, x1 += 64, x2 += 64, x3 += 64;
					w0 += 64, w1 += 64, w2 += 64, w3 += 64;
				}
				for (; k < nc_row; k++) {
					__asm__ volatile(C3_CHUNK(0) : : C3_IN : "memory");
					x0 += 16, x1 += 16, x2 += 16, x3 += 16;
					w0 += 16, w1 += 16, w2 += 16, w3 += 16;
				}
			}
			{
				register const void *ctl __asm__("$8") = c3_hsum_ctl[3];
				register int32_t *a0 __asm__("$9") = acc + (size_t)px * (size_t)co + o;
				register int32_t *a1 __asm__("$10") = a0 + co;
				register int32_t *a2 __asm__("$11") = a1 + co;
				register int32_t *a3 __asm__("$12") = a2 + co;

				__asm__ volatile(
					LU1Q(7, 0, GP0)
					C3_SUM2(0, 1) SU1Q(10, 0, GP1) SU1Q(2, 0, GP2)
					C3_SUM2(2, 3) SU1Q(10, 0, GP3) SU1Q(2, 0, GP4)
					: : "r"(ctl), "r"(a0), "r"(a1), "r"(a2), "r"(a3), "m"(c3_hsum_ctl) : "memory");
			}
		}
	for (int px = 0; px < npx; px++)
		for (int o = o4; o < co; o++) {
			int32_t s = 0;

			for (int ky = 0; ky < 3; ky++) {
				const int8_t *xp = rows[ky] + (size_t)px * (size_t)xstep;
				const int8_t *wp = w + (size_t)o * (size_t)kp + (size_t)ky * (size_t)rowbytes;

				for (int c = 0; c < rowbytes; c++)
					s += (int32_t)xp[c] * wp[c];
			}
			acc[(size_t)px * (size_t)co + o] = s;
		}
}

/* Pack one 3x3 ic=3 pixel (27 bytes across r0..r2 + 5 zero bytes = 32 bytes) into xs using SHUFV; v28/v29 hold stem_sel[0/1]. */
static const uint8_t stem_sel[2][16] __attribute__((aligned(16))) = {
	{ 0, 2, 4, 6, 8, 10, 12, 14, 16, 1, 3, 5, 7, 9, 11, 13 },
	{ 14, 16, 1, 3, 5, 7, 9, 11, 13, 15, 17, 0x80, 0x80, 0x80, 0x80, 0x80 },
};

static inline void stem_begin(void)
{
	register const void *ps __asm__("$8") = stem_sel;

	__asm__ volatile(LU1Q(28, 0, GP0) LU1Q(29, 16, GP0) : : "r"(ps), "m"(stem_sel) : "memory");
}

static inline void stem_pack_px(const int8_t *r0, const int8_t *r1, const int8_t *r2, int8_t *dst)
{
	register const int8_t *p0 __asm__("$8") = r0;
	register const int8_t *p1 __asm__("$9") = r1;
	register const int8_t *p2 __asm__("$10") = r2;
	register int8_t *pd __asm__("$11") = dst;

	__asm__ volatile(
		LU1Q(0, 0, GP0) LU1Q(1, 0, GP1) LU1Q(2, 0, GP2)
		SHUFV(3, 1, 0, 28) SHUFV(4, 2, 1, 29)
		SU1Q(3, 0, GP3) SU1Q(4, 16, GP3)
		: : "r"(p0), "r"(p1), "r"(p2), "r"(pd) : "memory");
}
#endif

/* one pixel's requant through the LUT: q[c] = lut[clamp(rint(f32(s[c] + B[c]) * Fl[c])) + 1]; s may carry the conv fold */
static inline void rq_begin(void);
static inline void rq_begin_fit(float amul);
static inline int rq_fit_ok(const struct mx2rq *rq, const uint8_t *q, int qps, int noc);
static inline int qs_fit_ok(const struct mx2rq *rq, const uint8_t *q, int qps, int oc)
{
	return rq && rq->qsum && rq->qs && rq->qs->fit && (oc & 15) == 0 && (qps > 0 || ((uintptr_t)q & 15) == 0);
}
static inline int qs_exact_ok(const struct mx2rq *rq, const uint8_t *q, int qps, int oc)
{
	return rq && rq->qsum && rq->qs && !rq->qs->fit && rq->qs->clamp_only && (oc & 15) == 0 && (qps > 0 || ((uintptr_t)q & 15) == 0);
}
#if CONV_HAVE_MXU2
static int use_dadds(void)
{
	static int cached;

	if (!cached)
		cached = getenv("OGX_NODADDS") ? -1 : 1;
	return cached > 0;
}
static inline void rq_strip16(const int32_t *acc16, int n, const int32_t *bf, const float *Fl, uint8_t *q, int qstride, int anc);
static inline void rq_silu_begin(void);
static inline void rq_silu16_strip(const int32_t *acc16, int n, const int32_t *bf, const float *Fl, const struct mx2silu *silu, uint8_t *q, int qstride);
static inline void rq_silu8_strip(const int32_t *acc8, int n, const int32_t *bf, const float *Fl, const struct mx2silu *silu, uint8_t *q, int qstride);
static inline void qs_fit_begin(int lo, int hi);
static inline void qs_fit_strip16(const int32_t *acc16, int n, const int32_t *bf, const float *rcp, uint8_t *q, int qstride, int lo);
static inline void qs_exact_begin(int lo, int hi);
static inline void qs_exact_strip16(const int32_t *acc16, int n, const int32_t *bf4, const float *rcp, const int32_t *T, uint8_t *q, int qstride, int lo, int hi);
static void mx2_pw_i16_fit(const struct mx2conv *c, int oc, int ic, const uint8_t *x, long npx, const struct mx2rq *rq, uint8_t *q, int qps);
static void mx2_pw_i16_silu(const struct mx2conv *c, int oc, int ic, const uint8_t *x, long npx, const struct mx2rq *rq, uint8_t *q, int qps);
static void mx2_pw_i16_qs(const struct mx2conv *c, int oc, int ic, const uint8_t *x, long npx, const struct mx2qs *qs, uint8_t *q, int qps);
static void mx2_pw_head(const struct mx2conv *c, int oc, int ic, const uint8_t *x, long npx, const int32_t *B, const float *Fl, float *out);
#else
static inline int qs_fit_one(int32_t acc, int32_t bf4_128, float rcp, int lo, int hi);
#endif
static inline void rq_rowv(const int32_t *s, const int32_t *bf, const float *Fl, uint8_t *o, int noc, int anc);
static inline void rq_row(const int32_t *s, const int32_t *bf, const float *Fl, const uint8_t *lut, uint8_t *o, int noc);
static inline void qs_begin(void);
static inline void qs_row(const int32_t *s, const int32_t *bf4, const float *rcp, const int32_t *T, const uint8_t *post, uint8_t *o, int noc);

static inline void conv_epilogue(const struct mx2conv *c, int oc, const int32_t *bf, const float *rcp,
				 const struct mx2rq *rq, const int32_t *acc, int32_t *S, uint8_t *q, int qps, long p0, int n, int co)
{
	int qstride = qps ? qps : oc;

	(void)qstride;

	if (rq) {		/* fused: the strip's sums are still in cache, S never goes through memory */
		if (rq->qsum) {
#if !CONV_HAVE_MXU2
			if (qs_fit_ok(rq, q, qps, oc)) {
				for (int j = 0; j < n; j++) {
					uint8_t *qo = q + (p0 + j) * qstride;
					const int32_t *sj = acc + (long)j * co;

					for (int o = 0; o < oc; o++)
						qo[o] = (uint8_t)qs_fit_one(sj[o], bf[o], rcp[o], rq->qs->lo, rq->qs->hi);
				}
				return;
			}
#endif
			qs_begin();
			for (int j = 0; j < n; j++)
				qs_row(acc + (long)j * co, bf, rcp, rq->T, rq->post, q + (p0 + j) * qstride, oc);
			return;
		}
		rq_begin();
		if (rq_fit_ok(rq, q, qps, oc)) {		/* the fitted stage 2: no t through the stack, no gather, one 16-byte store */
			rq_begin_fit(rq->amul);
			for (int j = 0; j < n; j++)
				rq_rowv(acc + (long)j * co, bf, rq->Fl, q + (p0 + j) * qstride, oc, rq->anc);
			return;
		}
		for (int j = 0; j < n; j++)
			rq_row(acc + (long)j * co, bf, rq->Fl, rq->lut, q + (p0 + j) * qstride, oc);
		return;
	}
	for (int j = 0; j < n; j++)
		for (int o = 0; o < oc; o++)
			S[(p0 + j) * oc + o] = acc[(long)j * co + o] + c->fold[o];
}

static void fill_3x3_row(int8_t *dst, const uint8_t *x, int H, int W, int ic, int iy, int pad_l, int pad_r, uint8_t padb, size_t rs)
{
	size_t min_valid = (size_t)(W + pad_l + pad_r) * (size_t)ic;

	if (iy < 0 || iy >= H) {
		memset(dst, padb, min_valid);
	} else {
		if (pad_l > 0)
			memset(dst, padb, (size_t)pad_l * (size_t)ic);
		if (pad_r > 0)
			memset(dst + (size_t)(pad_l + W) * (size_t)ic, padb, (size_t)pad_r * (size_t)ic);
		uint8_t *mid = (uint8_t *)dst + (size_t)pad_l * (size_t)ic;
		const uint8_t *src = x + (size_t)iy * (size_t)W * (size_t)ic;
		int nb = W * ic;

#if CONV_HAVE_MXU2
		int vnb = nb & ~15;

		if (vnb)
			xor80_v(mid, src, vnb);
		if (nb > vnb)
			xor80(mid + vnb, src + vnb, nb - vnb);
#else
		xor80(mid, src, nb);
#endif
	}
	if (rs > min_valid)
		memset(dst + min_valid, 0, rs - min_valid);
}

#if CONV_HAVE_MXU2
/* Dense 3x3 through ojzdl_k3_dadds_qs_mxu2 (modular int16 DADDS.h, 4 px x 32 outputs): bands of
 * output rows whose raw input rows (padding included) fit K3_BAND bytes, so every output group
 * sweeps a band from L1. Rows too long for three in a band take one output row at a time from the
 * heap. Not inlined: its band and conv_3x3_ring's need not be on the stack together. 0 done,
 * -1 not taken (no memory). */
#define K3_BAND 16384
static __attribute__((noinline)) int conv_3x3_dadds(const struct mx2qs *qs, int stride, int pad, int pad_x, int padval, int oc, int ic,
						    const uint8_t *x, int H, int W, uint8_t *q, int qstride)
{
	int OH = (H + 2 * pad + pad_x - 3) / stride + 1, OW = (W + 2 * pad + pad_x - 3) / stride + 1;
	int max_ix = (OW - 1) * stride + 2 - pad, pad_l = pad, pad_r = max_ix >= W ? max_ix - (W - 1) : 0;
	size_t rs = (size_t)(W + pad_l + pad_r) * (size_t)ic;
	int rows = (int)(K3_BAND / rs), R = rows >= 3 ? (rows - 3) / stride + 1 : 1;
	uint8_t sbuf[K3_BAND], *heap = rows >= 3 ? NULL : malloc(3 * rs), *band = heap ? heap : sbuf;

	if (rows < 3 && !heap)
		return -1;
	for (int oy0 = 0; oy0 < OH; oy0 += R) {
		int r = OH - oy0 < R ? OH - oy0 : R, nin = (r - 1) * stride + 3, iy0 = oy0 * stride - pad;

		for (int k = 0; k < nin; k++) {
			uint8_t *d = band + (size_t)k * rs;
			int iy = iy0 + k;

			if (iy < 0 || iy >= H) {
				memset(d, padval, rs);
				continue;
			}
			memset(d, padval, (size_t)pad_l * (size_t)ic);
			memcpy(d + (size_t)pad_l * (size_t)ic, x + (size_t)iy * (size_t)W * (size_t)ic, (size_t)W * (size_t)ic);
			memset(d + (size_t)(pad_l + W) * (size_t)ic, padval, (size_t)pad_r * (size_t)ic);
		}
		ojzdl_k3_dadds_qs_mxu2(band, rs, r, OW, stride, ic, qs->wp16, oc, qs->nseg, qs->mid16, qs->bfp_mid, qs->rcpp, qs->lo, qs->hi,
				       q + (size_t)oy0 * (size_t)OW * (size_t)qstride, (size_t)qstride);
	}
	free(heap);
	return 0;
}
#endif

static void conv_3x3_ring(const struct mx2conv *c, int stride, int pad, int pad_x, int padval, int oc, int ic,
			  const uint8_t *x, int H, int W, int32_t *S, int8_t *xs, int32_t *acc,
			  const int32_t *bf, const float *rcp, const struct mx2rq *rq, uint8_t *q, int qps)
{
	int qstride = qps ? qps : oc;

	(void)qstride;
	int OH = (H + 2 * pad + pad_x - 3) / stride + 1;
	int OW = (W + 2 * pad + pad_x - 3) / stride + 1;
	int kp = c->kp, co = c->ocp, k = 9 * ic, rowbytes = 3 * ic, xstep = stride * ic;
	int pad_l = pad;
	int max_ix = (OW - 1) * stride + 2 - pad;
	int pad_r = max_ix >= W ? max_ix - (W - 1) : 0;
	size_t min_valid = (size_t)(W + pad_l + pad_r) * (size_t)ic;
	size_t min_read = ((size_t)(rup(OW, 4) - 1) * (size_t)xstep + (size_t)rowbytes) + 16;
	size_t rs = ((min_valid > min_read ? min_valid : min_read) + 15) & ~(size_t)15;
	uint8_t padb = (uint8_t)((uint8_t)padval ^ 0x80);
	int8_t sbuf[16384] __attribute__((aligned(16)));
	int8_t *heap = 3 * rs <= sizeof(sbuf) ? NULL : malloc(3 * rs + 16);
	int8_t *ring = heap ? (int8_t *)(((uintptr_t)heap + 15) & ~(uintptr_t)15) : sbuf;
	int slot_iy[3] = { -0x40000000, -0x40000000, -0x40000000 };

	for (int oy = 0; oy < OH; oy++) {
		int y0 = oy * stride - pad;
		const int8_t *rp[3];

		for (int ky = 0; ky < 3; ky++) {
			int iy = y0 + ky;
			int s = (iy + pad) % 3;

			if (slot_iy[s] != iy) {
				fill_3x3_row(ring + (size_t)s * rs, x, H, W, ic, iy, pad_l, pad_r, padb, rs);
				slot_iy[s] = iy;
			}
			rp[ky] = ring + (size_t)s * rs;
		}
		for (int ox0 = 0; ox0 < OW; ox0 += STRIP) {
			int n = OW - ox0 < STRIP ? OW - ox0 : STRIP;
			int n4 = rup(n, 4);
			long p0 = (long)oy * OW + ox0;

#if CONV_HAVE_MXU2
			if ((ic & 15) == 0) {
				size_t off = (size_t)ox0 * (size_t)xstep;

				if (rq && !rq->qsum && rq_fit_ok(rq, q, qps, oc)) {
					int32_t acc16[STRIP * 16] __attribute__((aligned(16)));

					for (int og = 0; og < oc; og += 16) {
						mx2_dot4x4_3x3(rp[0] + off, rp[1] + off, rp[2] + off, n4, xstep, rowbytes,
							       c->w + (size_t)og * (size_t)kp, 16, acc16);
						rq_begin();
						rq_begin_fit(rq->amul);
						rq_strip16(acc16, n, bf + og, rq->Fl + og, q + p0 * qstride + og, qstride, rq->anc);
					}
					continue;
				}
				if (rq && !rq->qsum && rq->silu && (oc & 7) == 0) {
					int32_t acc16[STRIP * 16] __attribute__((aligned(16)));

					for (int og = 0; og < oc; og += 16) {
						int noc = oc - og >= 16 ? 16 : 8;

						mx2_dot4x4_3x3(rp[0] + off, rp[1] + off, rp[2] + off, n4, xstep, rowbytes,
							       c->w + (size_t)og * (size_t)kp, noc, acc16);
						rq_silu_begin();
						if (noc == 16)
							rq_silu16_strip(acc16, n, bf + og, rq->Fl + og, rq->silu, q + p0 * qstride + og, qstride);
						else
							rq_silu8_strip(acc16, n, bf + og, rq->Fl + og, rq->silu, q + p0 * qstride + og, qstride);
					}
					continue;
				}
				if (qs_fit_ok(rq, q, qps, oc)) {
					int32_t acc16[STRIP * 16] __attribute__((aligned(16)));

					for (int og = 0; og < oc; og += 16) {
						mx2_dot4x4_3x3(rp[0] + off, rp[1] + off, rp[2] + off, n4, xstep, rowbytes,
							       c->w + (size_t)og * (size_t)kp, 16, acc16);
						qs_fit_begin(rq->qs->lo, rq->qs->hi);
						qs_fit_strip16(acc16, n, bf + og, rcp + og, q + p0 * qstride + og, qstride, rq->qs->lo);
					}
					continue;
				}
				if (qs_exact_ok(rq, q, qps, oc)) {
					int32_t acc16[STRIP * 16] __attribute__((aligned(16)));

					for (int og = 0; og < oc; og += 16) {
						mx2_dot4x4_3x3(rp[0] + off, rp[1] + off, rp[2] + off, n4, xstep, rowbytes,
							       c->w + (size_t)og * (size_t)kp, 16, acc16);
						qs_exact_begin(rq->qs->lo, rq->qs->hi);
						qs_exact_strip16(acc16, n, bf + og, rcp + og, rq->T + og, q + p0 * qstride + og, qstride, rq->qs->lo, rq->qs->hi);
					}
					continue;
				}
				mx2_dot4x4_3x3(rp[0] + off, rp[1] + off, rp[2] + off, n4, xstep, rowbytes, c->w, co, acc);
				conv_epilogue(c, oc, bf, rcp, rq, acc, S, q, qps, p0, n, co);
				continue;
			}
			if (ic == 3) {
				stem_begin();
				for (int j = 0; j < n; j++) {
					size_t off = (size_t)(ox0 + j) * (size_t)xstep;

					stem_pack_px(rp[0] + off, rp[1] + off, rp[2] + off, xs + (size_t)j * kp);
				}
				if (n4 > n)
					memset(xs + (size_t)n * kp, 0, (size_t)(n4 - n) * kp);
			} else if (ic == 24) {
				for (int j = 0; j < n; j++) {
					size_t off = (size_t)(ox0 + j) * (size_t)xstep;
					register const int8_t *p0_r __asm__("$8") = rp[0] + off;
					register const int8_t *p1_r __asm__("$9") = rp[1] + off;
					register const int8_t *p2_r __asm__("$10") = rp[2] + off;
					register int8_t *pd0 __asm__("$11") = xs + (size_t)j * (size_t)kp;
					register int8_t *pd1 __asm__("$12") = pd0 + 72;
					register int8_t *pd2 __asm__("$13") = pd1 + 72;

					__asm__ volatile(
						LU1Q(0, 0, GP0) LU1Q(1, 16, GP0) LU1Q(2, 32, GP0) LU1Q(3, 48, GP0) LU1Q(4, 56, GP0)
						SU1Q(0, 0, GP3) SU1Q(1, 16, GP3) SU1Q(2, 32, GP3) SU1Q(3, 48, GP3) SU1Q(4, 56, GP3)
						LU1Q(0, 0, GP1) LU1Q(1, 16, GP1) LU1Q(2, 32, GP1) LU1Q(3, 48, GP1) LU1Q(4, 56, GP1)
						SU1Q(0, 0, GP4) SU1Q(1, 16, GP4) SU1Q(2, 32, GP4) SU1Q(3, 48, GP4) SU1Q(4, 56, GP4)
						LU1Q(0, 0, GP2) LU1Q(1, 16, GP2) LU1Q(2, 32, GP2) LU1Q(3, 48, GP2) LU1Q(4, 56, GP2)
						SU1Q(0, 0, GP5) SU1Q(1, 16, GP5) SU1Q(2, 32, GP5) SU1Q(3, 48, GP5) SU1Q(4, 56, GP5)
						: : "r"(p0_r), "r"(p1_r), "r"(p2_r), "r"(pd0), "r"(pd1), "r"(pd2) : "memory");
					memset(pd2 + 72, 0, 8);
				}
				if (n4 > n)
					memset(xs + (size_t)n * kp, 0, (size_t)(n4 - n) * kp);
			} else
#endif
			{
				for (int j = 0; j < n4; j++) {
					int8_t *d = xs + (size_t)j * kp;

					if (j >= n) {
						memset(d, 0, (size_t)kp);
						continue;
					}
					size_t off = (size_t)(ox0 + j) * (size_t)xstep;

					memcpy(d, rp[0] + off, (size_t)rowbytes);
					memcpy(d + rowbytes, rp[1] + off, (size_t)rowbytes);
					memcpy(d + 2 * rowbytes, rp[2] + off, (size_t)rowbytes);
					if (kp > k)
						memset(d + k, 0, (size_t)(kp - k));
				}
			}
#if CONV_HAVE_MXU2
			if (rq && !rq->qsum && rq_fit_ok(rq, q, qps, oc)) {
				int32_t acc16[STRIP * 16] __attribute__((aligned(16)));

				for (int og = 0; og < oc; og += 16) {
					ojzdl_head4x4_mxu2(xs, (size_t)n4, kp, c->w + (size_t)og * (size_t)kp, 16, acc16);
					rq_begin();
					rq_begin_fit(rq->amul);
					rq_strip16(acc16, n, bf + og, rq->Fl + og, q + p0 * qstride + og, qstride, rq->anc);
				}
				continue;
			}
			if (rq && !rq->qsum && rq->silu && (oc & 7) == 0) {
				int32_t acc16[STRIP * 16] __attribute__((aligned(16)));

				for (int og = 0; og < oc; og += 16) {
					int noc = oc - og >= 16 ? 16 : 8;

					ojzdl_head4x4_mxu2(xs, (size_t)n4, kp, c->w + (size_t)og * (size_t)kp, noc, acc16);
					rq_silu_begin();
					if (noc == 16)
						rq_silu16_strip(acc16, n, bf + og, rq->Fl + og, rq->silu, q + p0 * qstride + og, qstride);
					else
						rq_silu8_strip(acc16, n, bf + og, rq->Fl + og, rq->silu, q + p0 * qstride + og, qstride);
				}
				continue;
			}
			if (qs_fit_ok(rq, q, qps, oc)) {
				int32_t acc16[STRIP * 16] __attribute__((aligned(16)));

				for (int og = 0; og < oc; og += 16) {
					ojzdl_head4x4_mxu2(xs, (size_t)n4, kp, c->w + (size_t)og * (size_t)kp, 16, acc16);
					qs_fit_begin(rq->qs->lo, rq->qs->hi);
					qs_fit_strip16(acc16, n, bf + og, rcp + og, q + p0 * qstride + og, qstride, rq->qs->lo);
				}
				continue;
			}
			if (qs_exact_ok(rq, q, qps, oc)) {
				int32_t acc16[STRIP * 16] __attribute__((aligned(16)));

				for (int og = 0; og < oc; og += 16) {
					ojzdl_head4x4_mxu2(xs, (size_t)n4, kp, c->w + (size_t)og * (size_t)kp, 16, acc16);
					qs_exact_begin(rq->qs->lo, rq->qs->hi);
					qs_exact_strip16(acc16, n, bf + og, rcp + og, rq->T + og, q + p0 * qstride + og, qstride, rq->qs->lo, rq->qs->hi);
				}
				continue;
			}
#endif
			dot(xs, n4, kp, c->w, co, acc);
			conv_epilogue(c, oc, bf, rcp, rq, acc, S, q, qps, p0, n, co);
		}
	}
	free(heap);
}

static void conv_impl(const struct mx2conv *c, int kh, int kw, int stride, int pad, int pad_x, int padval, int oc, int ic,
		      const uint8_t *x, int H, int W, int ps, int32_t *S, void *scratch, const struct mx2rq *rq, uint8_t *q, int qps)
{
	int OH = (H + 2 * pad + pad_x - kh) / stride + 1;
	int OW = (W + 2 * pad + pad_x - kw) / stride + 1;
	long npx = (long)OH * OW;
	int kp = c->kp, co = c->ocp, k = kh * kw * ic, qstride = qps ? qps : oc;

	(void)qstride;
	int8_t *xs = (int8_t *)(((uintptr_t)scratch + 15) & ~(uintptr_t)15);
	int32_t *acc = (int32_t *)(void *)(xs + (size_t)STRIP * (size_t)kp);
	uint8_t padb = (uint8_t)((uint8_t)padval ^ 0x80);
	int direct = kh == 1 && kw == 1 && stride == 1 && pad == 0 && pad_x == 0 && ps == ic && ic == kp;
	int32_t *bf = acc + (size_t)STRIP * (size_t)co;		/* B + fold per channel (the fused requant adds them in one go) */
	float *rcp = (float *)(void *)(bf + co);		/* act 6: 1 / T per channel */
	const float *rcp_use = rcp;

	if (qs_fit_ok(rq, q, qps, oc)) {	/* r2 = 4 acc + (B + 128 * T + 4 fold), exact float rcp */
		for (int o = 0; o < oc; o++)
			bf[o] = (int32_t)((uint32_t)rq->qs->b128[o] + 4u * (uint32_t)c->fold[o]);
		rcp_use = rq->qs->rcp;
	} else if (rq && rq->qsum) {	/* r = 4 (acc + fold) + B = 4 acc + (B + 4 fold) */
		for (int o = 0; o < oc; o++)
			bf[o] = (int32_t)((uint32_t)rq->B[o] + 4u * (uint32_t)c->fold[o]), rcp[o] = 1.0f / (float)rq->T[o];
	} else if (rq) {
		for (int o = 0; o < oc; o++)
			bf[o] = (int32_t)((uint32_t)rq->B[o] + (uint32_t)c->fold[o]);
	}
#if CONV_HAVE_MXU2
	if (kh == 3 && kw == 3 && ps == ic && rq && rq->qsum && rq->qs && rq->qs->dadds_ok && rq->qs->taps == 9 && (qstride & 15) == 0 &&
	    ((uintptr_t)q & 15) == 0 && use_dadds() && conv_3x3_dadds(rq->qs, stride, pad, pad_x, padval, oc, ic, x, H, W, q, qstride) == 0)
		return;
#endif
	if (kh == 3 && kw == 3 && ps == ic) {
		conv_3x3_ring(c, stride, pad, pad_x, padval, oc, ic, x, H, W, S, xs, acc, bf, rcp_use, rq, q, qps);
		return;
	}
	long p0_start = 0;

#if CONV_HAVE_MXU2
	if (direct && rq && rq->qsum && rq->qs && rq->qs->dadds_ok && rq->qs->taps == 1 && npx >= 4 && use_dadds()) {
		long n4 = (long)ojzdl_pw_dadds_qs_mxu2(x, (size_t)npx, ic, rq->qs->wp16, oc,
						       rq->qs->mid16, rq->qs->bfp_mid, rq->qs->rcpp,
						       rq->qs->lo, rq->qs->hi, q, (size_t)qstride);

		if (n4 == npx)
			return;
		p0_start = n4;
	} else if (direct && rq && rq->head && c->wi16 && (oc & 15) == 0) {
		mx2_pw_head(c, oc, ic, x, npx, rq->B, rq->Fl, (float *)(void *)q);
		return;
	} else if (direct && c->wi16 && rq && !rq->qsum && rq_fit_ok(rq, q, qps, oc) && rq->anc && npx >= 4) {
		long n4 = npx & ~3L;

		mx2_pw_i16_fit(c, oc, ic, x, n4, rq, q, qps);
		if (n4 == npx)
			return;
		p0_start = n4;
	} else if (direct && c->wi16 && rq && !rq->qsum && rq->silu && (oc & 15) == 0 && (qps > 0 || ((uintptr_t)q & 15) == 0) && npx >= 4) {
		long n4 = npx & ~3L;

		mx2_pw_i16_silu(c, oc, ic, x, n4, rq, q, qps);
		if (n4 == npx)
			return;
		p0_start = n4;
	} else if (direct && c->wi16 && qs_fit_ok(rq, q, qps, oc) && npx >= 4) {
		long n4 = npx & ~3L;

		mx2_pw_i16_qs(c, oc, ic, x, n4, rq->qs, q, qps);
		if (n4 == npx)
			return;
		p0_start = n4;
	}
#endif

	for (long p0 = p0_start; p0 < npx; p0 += STRIP) {
		int n = npx - p0 < STRIP ? (int)(npx - p0) : STRIP;
		int n4 = rup(n, 4);

#if CONV_HAVE_MXU2
		if (direct && n == n4)		/* contiguous pixels of a 1x1 / stride 1 conv: one vector xor for the whole strip */
			xor80_v((uint8_t *)xs, x + (size_t)p0 * (size_t)ic, n4 * kp);
#endif
		for (int j = 0; j < ((direct && n == n4 && CONV_HAVE_MXU2) ? 0 : n4); j++) {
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
#if CONV_HAVE_MXU2
						if (!((kw * ic) & 15))
							xor80_v(d, sp, kw * ic);
						else
#endif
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
#if CONV_HAVE_MXU2
		if (rq && !rq->qsum && rq_fit_ok(rq, q, qps, oc)) {
			int32_t acc16[STRIP * 16] __attribute__((aligned(16)));

			for (int og = 0; og < oc; og += 16) {
				ojzdl_head4x4_mxu2(xs, (size_t)n4, kp, c->w + (size_t)og * (size_t)kp, 16, acc16);
				rq_begin();
				rq_begin_fit(rq->amul);
				rq_strip16(acc16, n, bf + og, rq->Fl + og, q + p0 * qstride + og, qstride, rq->anc);
			}
			continue;
		}
		if (rq && !rq->qsum && rq->silu && (oc & 7) == 0) {
			int32_t acc16[STRIP * 16] __attribute__((aligned(16)));

			for (int og = 0; og < oc; og += 16) {
				int noc = oc - og >= 16 ? 16 : 8;

				ojzdl_head4x4_mxu2(xs, (size_t)n4, kp, c->w + (size_t)og * (size_t)kp, noc, acc16);
				rq_silu_begin();
				if (noc == 16)
					rq_silu16_strip(acc16, n, bf + og, rq->Fl + og, rq->silu, q + p0 * qstride + og, qstride);
				else
					rq_silu8_strip(acc16, n, bf + og, rq->Fl + og, rq->silu, q + p0 * qstride + og, qstride);
			}
			continue;
		}
		if (qs_fit_ok(rq, q, qps, oc)) {
			int32_t acc16[STRIP * 16] __attribute__((aligned(16)));

			for (int og = 0; og < oc; og += 16) {
				ojzdl_head4x4_mxu2(xs, (size_t)n4, kp, c->w + (size_t)og * (size_t)kp, 16, acc16);
				qs_fit_begin(rq->qs->lo, rq->qs->hi);
				qs_fit_strip16(acc16, n, bf + og, rcp_use + og, q + p0 * qstride + og, qstride, rq->qs->lo);
			}
			continue;
		}
		if (qs_exact_ok(rq, q, qps, oc)) {
			int32_t acc16[STRIP * 16] __attribute__((aligned(16)));

			for (int og = 0; og < oc; og += 16) {
				ojzdl_head4x4_mxu2(xs, (size_t)n4, kp, c->w + (size_t)og * (size_t)kp, 16, acc16);
				qs_exact_begin(rq->qs->lo, rq->qs->hi);
				qs_exact_strip16(acc16, n, bf + og, rcp_use + og, rq->T + og, q + p0 * qstride + og, qstride, rq->qs->lo, rq->qs->hi);
			}
			continue;
		}
#endif
		dot(xs, n4, kp, c->w, co, acc);
		conv_epilogue(c, oc, bf, rcp_use, rq, acc, S, q, qps, p0, n, co);
	}
}

void mx2_conv(const struct mx2conv *c, int kh, int kw, int stride, int pad, int pad_x, int padval, int oc, int ic,
	      const uint8_t *x, int H, int W, int ps, int32_t *S, void *scratch)
{
	conv_impl(c, kh, kw, stride, pad, pad_x, padval, oc, ic, x, H, W, ps, S, scratch, NULL, NULL, 0);
}

void mx2_conv_lut(const struct mx2conv *c, int kh, int kw, int stride, int pad, int pad_x, int padval, int oc, int ic,
		  const uint8_t *x, int H, int W, int ps, const struct mx2rq *rq, uint8_t *q, int qps, void *scratch)
{
	conv_impl(c, kh, kw, stride, pad, pad_x, padval, oc, ic, x, H, W, ps, NULL, scratch, rq, q, qps);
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

static int fit_ok(const uint8_t *lut, float a)
{
	for (int t = 32767; t >= -1; t--) {	/* from the top: a wrong slope shows there first */
		int u = rint_nearest((float)t * a);

		u = u < 0 ? 0 : u > 255 ? 255 : u;
		if (u != lut[t + 1])
			return 0;
	}
	return 1;
}

/* with `noclamp`: the unclamped map rint(f32(t) * a) also equals the table (in 0 .. 255 by itself) for t = -1 .. 32767 and its value at t = 32768 (what an
 * unclamped stage 1 can produce for a sum >= 32767.5) equals lut[32768], so the vector stages can drop all four of their integer clamps */
static int fit_noclamp(const uint8_t *lut, float a)
{
	for (int t = 32768; t >= -1; t--) {
		int u = rint_nearest((float)t * a);

		if (u < 0 || u > 255 || u != lut[t > 32767 ? 32768 : t + 1])
			return 0;
	}
	return 1;
}

float mx2_fit_requant(const uint8_t *lut, int dy, int *noclamp)
{
	float a0 = (float)dy / 131072.0f, a = a0;

	*noclamp = 0;
	if (dy <= 0)
		return 0.0f;
	for (int dir = 0; dir <= 2; dir++) {
		for (int k = dir ? 1 : 0; k < 49; k++) {
			if (dir) {
				a = a0;
				for (int i = 0; i < k; i++)
					a = nextafterf(a, dir == 1 ? 0.0f : 1.0f);
			}
			if (fit_ok(lut, a)) {
				*noclamp = fit_noclamp(lut, a);
				return a;
			}
		}
	}
	return 0.0f;
}

#if CONV_HAVE_MXU2
static const float rq_cf[8] __attribute__((aligned(16))) = { -1.0f, -1.0f, -1.0f, -1.0f, 32768.0f, 32768.0f, 32768.0f, 32768.0f };
static const int32_t rq_ci[8] __attribute__((aligned(16))) = { -1, -1, -1, -1, 32767, 32767, 32767, 32767 };

/* Assumes MCSR is at its reset value (round to nearest even, as the scalar FPU's `cvt.w.s` path); nothing in this tree writes it (grep CTCMXU).
 * Revisit if OGX ever shares a process with code that changes the MXU2 rounding mode.
 * v20 = -1.0f, v21 = 32768.0f, v22 = -1, v23 = 32767 (the dot kernels use the other registers' contents freely: call per strip) */
static inline void rq_begin(void)
{
	register const void *a __asm__("$8") = rq_cf;
	register const void *b __asm__("$9") = rq_ci;

	__asm__ volatile(LU1Q(20, 0, GP0) LU1Q(21, 16, GP0) LU1Q(22, 0, GP1) LU1Q(23, 16, GP1) : : "r"(a), "r"(b) : "memory");
}

/* t[0..15] = clamp(rint(clamp(f32(s + bf) * Fl))) for 16 channels (clamp to -1 .. 32767 on codes) */
static inline void rq_t16(const int32_t *s, const int32_t *bf, const float *Fl, int32_t *t)
{
	register const void *a __asm__("$8") = s;
	register const void *b __asm__("$9") = bf;
	register const void *f __asm__("$10") = Fl;
	register void *o __asm__("$11") = t;

	__asm__ volatile(
		LU1Q(0, 0, GP0) LU1Q(1, 16, GP0) LU1Q(2, 32, GP0) LU1Q(3, 48, GP0)
		LU1Q(4, 0, GP1) LU1Q(5, 16, GP1) LU1Q(6, 32, GP1) LU1Q(7, 48, GP1)
		LU1Q(8, 0, GP2) LU1Q(9, 16, GP2) LU1Q(10, 32, GP2) LU1Q(11, 48, GP2)
		ADD(0, 0, 4, DF_W) ADD(1, 1, 5, DF_W) ADD(2, 2, 6, DF_W) ADD(3, 3, 7, DF_W)
		V_CVTS(0, 0) V_CVTS(1, 1) V_CVTS(2, 2) V_CVTS(3, 3)
		V_FMUL(0, 0, 8) V_FMUL(1, 1, 9) V_FMUL(2, 2, 10) V_FMUL(3, 3, 11)
		V_FMAX(0, 0, 20) V_FMAX(1, 1, 20) V_FMAX(2, 2, 20) V_FMAX(3, 3, 20)
		V_FMIN(0, 0, 21) V_FMIN(1, 1, 21) V_FMIN(2, 2, 21) V_FMIN(3, 3, 21)
		V_CVTFS(0, 0) V_CVTFS(1, 1) V_CVTFS(2, 2) V_CVTFS(3, 3)
		MAXS(0, 0, 22, DF_W) MAXS(1, 1, 22, DF_W) MAXS(2, 2, 22, DF_W) MAXS(3, 3, 22, DF_W)
		MINS(0, 0, 23, DF_W) MINS(1, 1, 23, DF_W) MINS(2, 2, 23, DF_W) MINS(3, 3, 23, DF_W)
		SU1Q(0, 0, GP3) SU1Q(1, 16, GP3) SU1Q(2, 32, GP3) SU1Q(3, 48, GP3)
		: : "r"(a), "r"(b), "r"(f), "r"(o) : "memory");
}

static inline void rq_t4(const int32_t *s, const int32_t *bf, const float *Fl, int32_t *t)
{
	register const void *a __asm__("$8") = s;
	register const void *b __asm__("$9") = bf;
	register const void *f __asm__("$10") = Fl;
	register void *o __asm__("$11") = t;

	__asm__ volatile(
		LU1Q(0, 0, GP0) LU1Q(4, 0, GP1) LU1Q(8, 0, GP2)
		ADD(0, 0, 4, DF_W) V_CVTS(0, 0) V_FMUL(0, 0, 8) V_FMAX(0, 0, 20) V_FMIN(0, 0, 21) V_CVTFS(0, 0)
		MAXS(0, 0, 22, DF_W) MINS(0, 0, 23, DF_W) SU1Q(0, 0, GP3)
		: : "r"(a), "r"(b), "r"(f), "r"(o) : "memory");
}

/* stage 2 on the vector path (fitted tables): v24 = amul, v25 = 0, v26 = 255 (int32), v27 / v28 = the SHUFV narrowing controls */
static const uint8_t rq_sel[2][16] __attribute__((aligned(16))) = {
	{ 0, 8, 16, 24, 1, 9, 17, 25, 0, 8, 16, 24, 1, 9, 17, 25 },	/* low bytes of the words of t (v0) then s (v1): bytes 0-7 */
	{ 0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15 },	/* bytes 0-7 of t (v4) then of s (v5) */
};

static inline void rq_begin_fit(float amul)
{
	float av[4] __attribute__((aligned(16))) = { amul, amul, amul, amul };
	register const void *a __asm__("$8") = av;
	register const void *b __asm__("$9") = rq_sel;

	__asm__ volatile(LU1Q(24, 0, GP0) LU1Q(27, 0, GP1) LU1Q(28, 16, GP1) LI(25, 0, DF_W) LI(26, 255, DF_W) : : "r"(a), "r"(b), "m"(av) : "memory");
}

/* the pieces of the fitted requant (v20..v23 stage-1 constants, v24 = amul, v25 = 0, v26 = 255, v27 / v28 = narrowing controls) */
#define RQF_LOAD	LU1Q(0, 0, GP0) LU1Q(1, 16, GP0) LU1Q(2, 32, GP0) LU1Q(3, 48, GP0) \
			LU1Q(4, 0, GP1) LU1Q(5, 16, GP1) LU1Q(6, 32, GP1) LU1Q(7, 48, GP1) \
			LU1Q(8, 0, GP2) LU1Q(9, 16, GP2) LU1Q(10, 32, GP2) LU1Q(11, 48, GP2)
#define RQF_S1		ADD(0, 0, 4, DF_W) ADD(1, 1, 5, DF_W) ADD(2, 2, 6, DF_W) ADD(3, 3, 7, DF_W) \
			V_CVTS(0, 0) V_CVTS(1, 1) V_CVTS(2, 2) V_CVTS(3, 3) \
			V_FMUL(0, 0, 8) V_FMUL(1, 1, 9) V_FMUL(2, 2, 10) V_FMUL(3, 3, 11) \
			V_FMAX(0, 0, 20) V_FMAX(1, 1, 20) V_FMAX(2, 2, 20) V_FMAX(3, 3, 20) \
			V_FMIN(0, 0, 21) V_FMIN(1, 1, 21) V_FMIN(2, 2, 21) V_FMIN(3, 3, 21) \
			V_CVTFS(0, 0) V_CVTFS(1, 1) V_CVTFS(2, 2) V_CVTFS(3, 3)
#define RQF_S1CLAMP	MAXS(0, 0, 22, DF_W) MAXS(1, 1, 22, DF_W) MAXS(2, 2, 22, DF_W) MAXS(3, 3, 22, DF_W) \
			MINS(0, 0, 23, DF_W) MINS(1, 1, 23, DF_W) MINS(2, 2, 23, DF_W) MINS(3, 3, 23, DF_W)
#define RQF_S2		V_CVTS(0, 0) V_CVTS(1, 1) V_CVTS(2, 2) V_CVTS(3, 3) \
			V_FMUL(0, 0, 24) V_FMUL(1, 1, 24) V_FMUL(2, 2, 24) V_FMUL(3, 3, 24) \
			V_CVTFS(0, 0) V_CVTFS(1, 1) V_CVTFS(2, 2) V_CVTFS(3, 3)
#define RQF_S2CLAMP	MAXS(0, 0, 25, DF_W) MAXS(1, 1, 25, DF_W) MAXS(2, 2, 25, DF_W) MAXS(3, 3, 25, DF_W) \
			MINS(0, 0, 26, DF_W) MINS(1, 1, 26, DF_W) MINS(2, 2, 26, DF_W) MINS(3, 3, 26, DF_W)
#define RQF_NARROW	SHUFV(4, 1, 0, 27) SHUFV(5, 3, 2, 27) SHUFV(6, 5, 4, 28) SU1Q(6, 0, GP3)

/* q[0..15] = clamp(rint(f32(t) * amul), 0, 255), t as in rq_t16 (the clamped integer codes stay in registers). anc: the fit proved every clamp redundant. */
static inline void rq_q16(const int32_t *s, const int32_t *bf, const float *Fl, uint8_t *o, int anc)
{
	register const void *a __asm__("$8") = s;
	register const void *b __asm__("$9") = bf;
	register const void *f __asm__("$10") = Fl;
	register void *p __asm__("$11") = o;

	if (anc)
		__asm__ volatile(RQF_LOAD RQF_S1 RQF_S2 RQF_NARROW : : "r"(a), "r"(b), "r"(f), "r"(p) : "memory");
	else
		__asm__ volatile(RQF_LOAD RQF_S1 RQF_S1CLAMP RQF_S2 RQF_S2CLAMP RQF_NARROW : : "r"(a), "r"(b), "r"(f), "r"(p) : "memory");
}

static inline int rq_fit_ok(const struct mx2rq *rq, const uint8_t *q, int qps, int noc)
{
	return rq->amul != 0.0f && noc % 16 == 0 && (qps > 0 || ((uintptr_t)q & 15) == 0);
}

static inline void rq_rowv(const int32_t *s, const int32_t *bf, const float *Fl, uint8_t *o, int noc, int anc)
{
	for (int c = 0; c < noc; c += 16)
		rq_q16(s + c, bf + c, Fl + c, o + c, anc);
}

/* Strip-inverted fitted requant for 16 output channels: loads bf/Fl once per strip, interleaves 2 pixels when anc==1 */
static inline void rq_strip16(const int32_t *acc16, int n, const int32_t *bf, const float *Fl, uint8_t *q, int qstride, int anc)
{
	int j = 0;
	register const void *pb __asm__("$8") = bf;
	register const void *pf __asm__("$9") = Fl;

	__asm__ volatile(
		LU1Q(4, 0, GP0) LU1Q(5, 16, GP0) LU1Q(6, 32, GP0) LU1Q(7, 48, GP0)
		LU1Q(8, 0, GP1) LU1Q(9, 16, GP1) LU1Q(10, 32, GP1) LU1Q(11, 48, GP1)
		: : "r"(pb), "r"(pf) : "memory");
	if (anc) {
		for (; j + 2 <= n; j += 2) {
			register const int32_t *a0 __asm__("$8") = acc16 + (long)j * 16;
			register const int32_t *a1 __asm__("$9") = a0 + 16;
			register uint8_t *o0 __asm__("$10") = q + (long)j * qstride;
			register uint8_t *o1 __asm__("$11") = o0 + qstride;

			__asm__ volatile(
				LU1Q(0, 0, GP0) LU1Q(12, 0, GP1) LU1Q(1, 16, GP0) LU1Q(13, 16, GP1)
				LU1Q(2, 32, GP0) LU1Q(14, 32, GP1) LU1Q(3, 48, GP0) LU1Q(15, 48, GP1)
				ADD(0, 0, 4, DF_W) ADD(12, 12, 4, DF_W) ADD(1, 1, 5, DF_W) ADD(13, 13, 5, DF_W)
				ADD(2, 2, 6, DF_W) ADD(14, 14, 6, DF_W) ADD(3, 3, 7, DF_W) ADD(15, 15, 7, DF_W)
				V_CVTS(0, 0) V_CVTS(12, 12) V_CVTS(1, 1) V_CVTS(13, 13)
				V_CVTS(2, 2) V_CVTS(14, 14) V_CVTS(3, 3) V_CVTS(15, 15)
				V_FMUL(0, 0, 8) V_FMUL(12, 12, 8) V_FMUL(1, 1, 9) V_FMUL(13, 13, 9)
				V_FMUL(2, 2, 10) V_FMUL(14, 14, 10) V_FMUL(3, 3, 11) V_FMUL(15, 15, 11)
				V_FMAX(0, 0, 20) V_FMAX(12, 12, 20) V_FMAX(1, 1, 20) V_FMAX(13, 13, 20)
				V_FMAX(2, 2, 20) V_FMAX(14, 14, 20) V_FMAX(3, 3, 20) V_FMAX(15, 15, 20)
				V_FMIN(0, 0, 21) V_FMIN(12, 12, 21) V_FMIN(1, 1, 21) V_FMIN(13, 13, 21)
				V_FMIN(2, 2, 21) V_FMIN(14, 14, 21) V_FMIN(3, 3, 21) V_FMIN(15, 15, 21)
				V_CVTFS(0, 0) V_CVTFS(12, 12) V_CVTFS(1, 1) V_CVTFS(13, 13)
				V_CVTFS(2, 2) V_CVTFS(14, 14) V_CVTFS(3, 3) V_CVTFS(15, 15)
				V_CVTS(0, 0) V_CVTS(12, 12) V_CVTS(1, 1) V_CVTS(13, 13)
				V_CVTS(2, 2) V_CVTS(14, 14) V_CVTS(3, 3) V_CVTS(15, 15)
				V_FMUL(0, 0, 24) V_FMUL(12, 12, 24) V_FMUL(1, 1, 24) V_FMUL(13, 13, 24)
				V_FMUL(2, 2, 24) V_FMUL(14, 14, 24) V_FMUL(3, 3, 24) V_FMUL(15, 15, 24)
				V_CVTFS(0, 0) V_CVTFS(12, 12) V_CVTFS(1, 1) V_CVTFS(13, 13)
				V_CVTFS(2, 2) V_CVTFS(14, 14) V_CVTFS(3, 3) V_CVTFS(15, 15)
				SHUFV(16, 1, 0, 27) SHUFV(19, 13, 12, 27)
				SHUFV(17, 3, 2, 27) SHUFV(29, 15, 14, 27)
				SHUFV(18, 17, 16, 28) SHUFV(30, 29, 19, 28)
				SU1Q(18, 0, GP2) SU1Q(30, 0, GP3)
				: : "r"(a0), "r"(a1), "r"(o0), "r"(o1) : "memory");
		}
	}
	for (; j < n; j++) {
		register const int32_t *a0 __asm__("$8") = acc16 + (long)j * 16;
		register uint8_t *o0 __asm__("$9") = q + (long)j * qstride;

		if (anc)
			__asm__ volatile(
				LU1Q(0, 0, GP0) LU1Q(1, 16, GP0) LU1Q(2, 32, GP0) LU1Q(3, 48, GP0)
				ADD(0, 0, 4, DF_W) ADD(1, 1, 5, DF_W) ADD(2, 2, 6, DF_W) ADD(3, 3, 7, DF_W)
				V_CVTS(0, 0) V_CVTS(1, 1) V_CVTS(2, 2) V_CVTS(3, 3)
				V_FMUL(0, 0, 8) V_FMUL(1, 1, 9) V_FMUL(2, 2, 10) V_FMUL(3, 3, 11)
				V_FMAX(0, 0, 20) V_FMAX(1, 1, 20) V_FMAX(2, 2, 20) V_FMAX(3, 3, 20)
				V_FMIN(0, 0, 21) V_FMIN(1, 1, 21) V_FMIN(2, 2, 21) V_FMIN(3, 3, 21)
				V_CVTFS(0, 0) V_CVTFS(1, 1) V_CVTFS(2, 2) V_CVTFS(3, 3)
				RQF_S2
				SHUFV(16, 1, 0, 27) SHUFV(17, 3, 2, 27) SHUFV(18, 17, 16, 28) SU1Q(18, 0, GP1)
				: : "r"(a0), "r"(o0) : "memory");
		else
			__asm__ volatile(
				LU1Q(0, 0, GP0) LU1Q(1, 16, GP0) LU1Q(2, 32, GP0) LU1Q(3, 48, GP0)
				ADD(0, 0, 4, DF_W) ADD(1, 1, 5, DF_W) ADD(2, 2, 6, DF_W) ADD(3, 3, 7, DF_W)
				V_CVTS(0, 0) V_CVTS(1, 1) V_CVTS(2, 2) V_CVTS(3, 3)
				V_FMUL(0, 0, 8) V_FMUL(1, 1, 9) V_FMUL(2, 2, 10) V_FMUL(3, 3, 11)
				V_FMAX(0, 0, 20) V_FMAX(1, 1, 20) V_FMAX(2, 2, 20) V_FMAX(3, 3, 20)
				V_FMIN(0, 0, 21) V_FMIN(1, 1, 21) V_FMIN(2, 2, 21) V_FMIN(3, 3, 21)
				V_CVTFS(0, 0) V_CVTFS(1, 1) V_CVTFS(2, 2) V_CVTFS(3, 3)
				RQF_S1CLAMP RQF_S2 RQF_S2CLAMP
				SHUFV(16, 1, 0, 27) SHUFV(17, 3, 2, 27) SHUFV(18, 17, 16, 28) SU1Q(18, 0, GP1)
				: : "r"(a0), "r"(o0) : "memory");
	}
}

static inline void rq_row(const int32_t *s, const int32_t *bf, const float *Fl, const uint8_t *lut, uint8_t *o, int noc)
{
	int32_t t[16] __attribute__((aligned(16)));
	int c = 0;

	for (; c + 16 <= noc; c += 16) {
		rq_t16(s + c, bf + c, Fl + c, t);
		for (int i = 0; i < 16; i++)
			o[c + i] = lut[t[i] + 1];
	}
	for (; c + 4 <= noc; c += 4) {
		rq_t4(s + c, bf + c, Fl + c, t);
		for (int i = 0; i < 4; i++)
			o[c + i] = lut[t[i] + 1];
	}
	for (; c < noc; c++)
		o[c] = lut[clampt(rint_nearest(clampf((float)(int32_t)((uint32_t)s[c] + (uint32_t)bf[c]) * Fl[c]))) + 1];
}

static const float rq_silu_cf[8] __attribute__((aligned(16))) = { 0.0f, 0.0f, 0.0f, 0.0f, 32767.0f, 32767.0f, 32767.0f, 32767.0f };
static const float rq_silu_cf2[8] __attribute__((aligned(16))) = {
	1.0f / 1024.0f, 1.0f / 1024.0f, 1.0f / 1024.0f, 1.0f / 1024.0f,
	1.0f / 128.0f, 1.0f / 128.0f, 1.0f / 128.0f, 1.0f / 128.0f,
};
static const int32_t rq_silu_ci[8] __attribute__((aligned(16))) = { 1023, 1023, 1023, 1023, 255, 255, 255, 255 };
static const uint8_t rq_silu_sext[4][16] __attribute__((aligned(16))) = {
	{ 0x80, 0x80,  0,  1, 0x80, 0x80,  2,  3, 0x80, 0x80,  4,  5, 0x80, 0x80,  6,  7 },
	{ 0x80, 0x80,  8,  9, 0x80, 0x80, 10, 11, 0x80, 0x80, 12, 13, 0x80, 0x80, 14, 15 },
	{ 0x80, 0x80, 16, 17, 0x80, 0x80, 18, 19, 0x80, 0x80, 20, 21, 0x80, 0x80, 22, 23 },
	{ 0x80, 0x80, 24, 25, 0x80, 0x80, 26, 27, 0x80, 0x80, 28, 29, 0x80, 0x80, 30, 31 },
};

static inline void rq_silu_begin(void)
{
	register const void *a __asm__("$8") = rq_silu_cf;
	register const void *b __asm__("$9") = rq_silu_cf2;
	register const void *c __asm__("$10") = rq_silu_ci;
	register const void *d __asm__("$11") = rq_silu_sext;
	register const void *e __asm__("$12") = rq_sel;

	__asm__ volatile(
		LU1Q(20, 0, GP0) LU1Q(21, 16, GP0)
		LU1Q(23, 0, GP1) LU1Q(24, 16, GP1)
		LU1Q(22, 0, GP2) LU1Q(25, 16, GP2)
		LU1Q(26, 0, GP3) LU1Q(27, 16, GP3) LU1Q(28, 32, GP3) LU1Q(29, 48, GP3)
		LU1Q(30, 0, GP4) LU1Q(31, 16, GP4)
		: : "r"(a), "r"(b), "r"(c), "r"(d), "r"(e) : "memory");
}

static inline void rq_silu16_strip(const int32_t *acc16, int n, const int32_t *bf, const float *Fl, const struct mx2silu *silu, uint8_t *q, int qstride)
{
	register const void *pb __asm__("$8") = bf;
	register const void *pf __asm__("$9") = Fl;

	__asm__ volatile(
		LU1Q(12, 0, GP0) LU1Q(13, 16, GP0) LU1Q(14, 32, GP0) LU1Q(15, 48, GP0)
		LU1Q(16, 0, GP1) LU1Q(17, 16, GP1) LU1Q(18, 32, GP1) LU1Q(19, 48, GP1)
		: : "r"(pb), "r"(pf) : "memory");
	for (int j = 0; j < n; j++) {
		register const int32_t *pa __asm__("$8") = acc16 + (long)j * 16;
		register const struct mx2silu *ps __asm__("$9") = silu;
		register uint8_t *po __asm__("$10") = q + (long)j * qstride;

		__asm__ volatile(
			LU1Q(0, 0, GP0) LU1Q(1, 16, GP0) LU1Q(2, 32, GP0) LU1Q(3, 48, GP0)
			ADD(0, 0, 12, DF_W) ADD(1, 1, 13, DF_W) ADD(2, 2, 14, DF_W) ADD(3, 3, 15, DF_W)
			V_CVTS(0, 0) V_CVTS(1, 1) V_CVTS(2, 2) V_CVTS(3, 3)
			V_FMUL(0, 0, 16) V_FMUL(1, 1, 17) V_FMUL(2, 2, 18) V_FMUL(3, 3, 19)
			V_FMAX(0, 0, 20) V_FMAX(1, 1, 20) V_FMAX(2, 2, 20) V_FMAX(3, 3, 20)
			V_FMIN(0, 0, 21) V_FMIN(1, 1, 21) V_FMIN(2, 2, 21) V_FMIN(3, 3, 21)
			V_CVTFS(0, 0) V_CVTFS(1, 1) V_CVTFS(2, 2) V_CVTFS(3, 3)
			SRAI(4, 0, 10, DF_W) SRAI(5, 1, 10, DF_W) SRAI(6, 2, 10, DF_W) SRAI(7, 3, 10, DF_W)
			V_ANDV(0, 0, 22) V_ANDV(1, 1, 22) V_ANDV(2, 2, 22) V_ANDV(3, 3, 22)
			V_CVTS(0, 0) V_CVTS(1, 1) V_CVTS(2, 2) V_CVTS(3, 3)
			SHUFV(4, 5, 4, 30) SHUFV(5, 7, 6, 30) SHUFV(4, 5, 4, 31)
			LU1Q(8, 0, GP1) LU1Q(9, 16, GP1) LU1Q(10, 32, GP1) LU1Q(11, 48, GP1)
			SHUFV(5, 9, 8, 4) SHUFV(6, 11, 10, 4)
			LU1Q(8, 64, GP1) LU1Q(9, 80, GP1) LU1Q(10, 96, GP1) LU1Q(11, 112, GP1)
			SHUFV(7, 9, 8, 4) SHUFV(8, 11, 10, 4)
			SHUFV(9, 8, 7, 26) SHUFV(10, 8, 7, 27) SHUFV(11, 8, 7, 28) SHUFV(4, 8, 7, 29)
			SRAI(9, 9, 16, DF_W) SRAI(10, 10, 16, DF_W) SRAI(11, 11, 16, DF_W) SRAI(4, 4, 16, DF_W)
			V_CVTS(9, 9) V_CVTS(10, 10) V_CVTS(11, 11) V_CVTS(4, 4)
			V_FMUL(0, 9, 0) V_FMUL(1, 10, 1) V_FMUL(2, 11, 2) V_FMUL(3, 4, 3)
			V_FMUL(0, 0, 23) V_FMUL(1, 1, 23) V_FMUL(2, 2, 23) V_FMUL(3, 3, 23)
			SHUFV(9, 6, 5, 26) SHUFV(10, 6, 5, 27) SHUFV(11, 6, 5, 28) SHUFV(4, 6, 5, 29)
			SRAI(9, 9, 16, DF_W) SRAI(10, 10, 16, DF_W) SRAI(11, 11, 16, DF_W) SRAI(4, 4, 16, DF_W)
			V_CVTS(9, 9) V_CVTS(10, 10) V_CVTS(11, 11) V_CVTS(4, 4)
			V_FADD(0, 9, 0) V_FADD(1, 10, 1) V_FADD(2, 11, 2) V_FADD(3, 4, 3)
			V_FMUL(0, 0, 24) V_FMUL(1, 1, 24) V_FMUL(2, 2, 24) V_FMUL(3, 3, 24)
			V_CVTFS(0, 0) V_CVTFS(1, 1) V_CVTFS(2, 2) V_CVTFS(3, 3)
			MAXS(0, 0, 20, DF_W) MAXS(1, 1, 20, DF_W) MAXS(2, 2, 20, DF_W) MAXS(3, 3, 20, DF_W)
			MINS(0, 0, 25, DF_W) MINS(1, 1, 25, DF_W) MINS(2, 2, 25, DF_W) MINS(3, 3, 25, DF_W)
			SHUFV(4, 1, 0, 30) SHUFV(5, 3, 2, 30) SHUFV(6, 5, 4, 31) SU1Q(6, 0, GP2)
			: : "r"(pa), "r"(ps), "r"(po) : "memory");
	}
}

static inline void rq_silu8_strip(const int32_t *acc8, int n, const int32_t *bf, const float *Fl, const struct mx2silu *silu, uint8_t *q, int qstride)
{
	uint8_t out16[16] __attribute__((aligned(16)));
	register const void *pb __asm__("$8") = bf;
	register const void *pf __asm__("$9") = Fl;

	__asm__ volatile(
		LU1Q(12, 0, GP0) LU1Q(13, 16, GP0)
		LU1Q(16, 0, GP1) LU1Q(17, 16, GP1)
		: : "r"(pb), "r"(pf) : "memory");
	for (int j = 0; j < n; j++) {
		register const int32_t *pa __asm__("$8") = acc8 + (long)j * 8;
		register const struct mx2silu *ps __asm__("$9") = silu;
		register uint8_t *po __asm__("$10") = out16;

		__asm__ volatile(
			LU1Q(0, 0, GP0) LU1Q(1, 16, GP0)
			ADD(0, 0, 12, DF_W) ADD(1, 1, 13, DF_W)
			V_CVTS(0, 0) V_CVTS(1, 1)
			V_FMUL(0, 0, 16) V_FMUL(1, 1, 17)
			V_FMAX(0, 0, 20) V_FMAX(1, 1, 20)
			V_FMIN(0, 0, 21) V_FMIN(1, 1, 21)
			V_CVTFS(0, 0) V_CVTFS(1, 1)
			SRAI(4, 0, 10, DF_W) SRAI(5, 1, 10, DF_W)
			V_ANDV(0, 0, 22) V_ANDV(1, 1, 22)
			V_CVTS(0, 0) V_CVTS(1, 1)
			SHUFV(4, 5, 4, 30) SHUFV(4, 4, 4, 31)
			LU1Q(8, 0, GP1) LU1Q(9, 16, GP1) LU1Q(10, 32, GP1) LU1Q(11, 48, GP1)
			SHUFV(5, 9, 8, 4) SHUFV(6, 11, 10, 4)
			LU1Q(8, 64, GP1) LU1Q(9, 80, GP1) LU1Q(10, 96, GP1) LU1Q(11, 112, GP1)
			SHUFV(7, 9, 8, 4) SHUFV(8, 11, 10, 4)
			SHUFV(9, 8, 7, 26) SHUFV(10, 8, 7, 27)
			SRAI(9, 9, 16, DF_W) SRAI(10, 10, 16, DF_W)
			V_CVTS(9, 9) V_CVTS(10, 10)
			V_FMUL(0, 9, 0) V_FMUL(1, 10, 1)
			V_FMUL(0, 0, 23) V_FMUL(1, 1, 23)
			SHUFV(9, 6, 5, 26) SHUFV(10, 6, 5, 27)
			SRAI(9, 9, 16, DF_W) SRAI(10, 10, 16, DF_W)
			V_CVTS(9, 9) V_CVTS(10, 10)
			V_FADD(0, 9, 0) V_FADD(1, 10, 1)
			V_FMUL(0, 0, 24) V_FMUL(1, 1, 24)
			V_CVTFS(0, 0) V_CVTFS(1, 1)
			MAXS(0, 0, 20, DF_W) MAXS(1, 1, 20, DF_W)
			MINS(0, 0, 25, DF_W) MINS(1, 1, 25, DF_W)
			SHUFV(4, 1, 0, 30) SHUFV(6, 4, 4, 31) SU1Q(6, 0, GP2)
			: : "r"(pa), "r"(ps), "r"(po) : "memory");
		memcpy(q + (long)j * qstride, out16, 8);
	}
}
#else
static inline void rq_begin(void) {}
static inline void rq_begin_fit(float amul) { (void)amul; }
static inline int rq_fit_ok(const struct mx2rq *rq, const uint8_t *q, int qps, int noc) { (void)rq, (void)q, (void)qps, (void)noc; return 0; }
static inline void rq_rowv(const int32_t *s, const int32_t *bf, const float *Fl, uint8_t *o, int noc, int anc) { (void)s, (void)bf, (void)Fl, (void)o, (void)noc, (void)anc; }

static inline void rq_row(const int32_t *s, const int32_t *bf, const float *Fl, const uint8_t *lut, uint8_t *o, int noc)
{
	int c = 0;

#define SV(k) ((int32_t)((uint32_t)s[k] + (uint32_t)bf[k]))
	for (; c + 4 <= noc; c += 4) {
		float f0 = clampf((float)SV(c) * Fl[c]), f1 = clampf((float)SV(c + 1) * Fl[c + 1]);
		float f2 = clampf((float)SV(c + 2) * Fl[c + 2]), f3 = clampf((float)SV(c + 3) * Fl[c + 3]);
		int t0 = rint_nearest(f0), t1 = rint_nearest(f1), t2 = rint_nearest(f2), t3 = rint_nearest(f3);

		o[c] = lut[clampt(t0) + 1], o[c + 1] = lut[clampt(t1) + 1];
		o[c + 2] = lut[clampt(t2) + 1], o[c + 3] = lut[clampt(t3) + 1];
	}
	for (; c < noc; c++)
		o[c] = lut[clampt(rint_nearest(clampf((float)SV(c) * Fl[c]))) + 1];
#undef SV
}
#endif

/* act 6 for one element, the same arithmetic as nna_requant_qsum on a sum that fits 32 bits (r = 4 S + B, wrapping is exact: mx2_qsum_safe) */
static inline int qs_one(int32_t r32, float rcp, int32_t t)
{
	float f = (float)r32 * rcp;
	int32_t k;
	int64_t rem;

	if (f > 300.0f)
		return 255;
	if (f < -300.0f)
		return 0;
	k = (int32_t)f;
	rem = r32 - (int64_t)k * t;
	if (rem < 0)
		k--, rem += t;
	else if (rem >= t)
		k++, rem -= t;
	if (rem < 0)
		k--, rem += t;
	else if (rem >= t)
		k++;
	return k + 128 < 0 ? 0 : k + 128 > 255 ? 255 : k + 128;
}

int mx2_qsum_safe(const int8_t *w, int taps, int oc, int ic, const int32_t *B, const int32_t *T)
{
	for (int o = 0; o < oc; o++) {
		int64_t sw = 0;

		if (T[o] <= 0 || T[o] >= (1 << 26))
			return 0;
		for (int t = 0; t < taps; t++)
			for (int i = 0; i < ic; i++)
				sw += w[((long)t * oc + o) * ic + i] < 0 ? -(int64_t)w[((long)t * oc + o) * ic + i] : w[((long)t * oc + o) * ic + i];
		if (4 * 255 * sw + (B[o] < 0 ? -(int64_t)B[o] : (int64_t)B[o]) + 4 * 128 * sw >= (int64_t)1 << 30)
			return 0;
	}
	return 1;
}

static int qs_post_clamp(const uint8_t *post, int *lo, int *hi)
{
	int l, h;

	if (!post) {
		*lo = 0, *hi = 255;
		return 1;
	}
	l = post[0], h = post[255];
	if (l > h)
		return 0;
	for (int u = 0; u < 256; u++) {
		int c = u < l ? l : u > h ? h : u;

		if (post[u] != c)
			return 0;
	}
	*lo = l, *hi = h;
	return 1;
}

static int qs_r2_safe(const int8_t *w, int taps, int oc, int ic, const int32_t *B, const int32_t *T)
{
	for (int o = 0; o < oc; o++) {
		int64_t sw = 0, ab, tt;

		if (T[o] <= 0 || T[o] >= (1 << 26))
			return 0;
		for (int t = 0; t < taps; t++)
			for (int i = 0; i < ic; i++) {
				int8_t v = w[((long)t * oc + o) * ic + i];

				sw += v < 0 ? -(int64_t)v : (int64_t)v;
			}
		ab = B[o] < 0 ? -(int64_t)B[o] : (int64_t)B[o];
		tt = 128LL * T[o];
		if (4 * 255 * sw + ab + tt >= (int64_t)1 << 31)
			return 0;
		if (ab + 4 * 128 * sw + tt >= (int64_t)1 << 31)
			return 0;
	}
	return 1;
}

static int qs_fit_rcp(int32_t T, int hi, float *out_rcp)
{
	static const int steps[] = { 0, -1, 1, -2, 2, -3, 3, -4, 4 };
	float base;

	if (T <= 0 || T >= (1 << 26))
		return 0;
	if (hi <= 0) {
		*out_rcp = 0.0f;
		return 1;
	}
	base = 1.0f / (float)T;
	for (size_t st_i = 0; st_i < sizeof(steps) / sizeof(*steps); st_i++) {
		float cand = base;
		int st = steps[st_i], ok = 1;

		for (int k = 0; k < (st < 0 ? -st : st); k++)
			cand = nextafterf(cand, st < 0 ? 0.0f : 2.0f);
		if (!(cand > 0.0f))
			continue;
		for (int m = 1; m <= hi; m++) {
			float f_hi = (float)((int64_t)m * T - 1) * cand;
			float f_lo = (float)((int64_t)m * T) * cand;

			if (!(f_hi >= 0.0f && (int32_t)f_hi == m - 1 && f_lo >= (float)m && (int32_t)f_lo == m)) {
				ok = 0;
				break;
			}
		}
		if (ok) {
			*out_rcp = cand;
			return 1;
		}
	}
	return 0;
}

/* Exact accumulation range [smin, smax] of one output channel over n = taps*ic int8 weights with x in [x_lo, x_hi]. */
#define QS_W(o, k) w[((long)((k) / ic) * oc + (o)) * ic + (k) % ic]
static void qs_chan_span(const int8_t *w, int o, int oc, int ic, int k0, int n, int x_lo, int x_hi, int64_t *smin, int64_t *smax)
{
	int64_t lo = 0, hi = 0;

	for (int i = k0; i < k0 + n; i++) {
		int64_t wv = QS_W(o, i);

		if (wv >= 0)
			lo += wv * x_lo, hi += wv * x_hi;
		else
			lo += wv * x_hi, hi += wv * x_lo;
	}
	*smin = lo;
	*smax = hi;
}

int mx2_qsum_prepare(struct mx2qs *qs, const int8_t *w, int taps, int oc, int ic, const int32_t *B, const int32_t *T, const uint8_t *post,
		     int x_lo, int x_hi)
{
	static const int perm[16] = { 0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15 };

	memset(qs, 0, sizeof(*qs));
	qs->clamp_only = qs_post_clamp(post, &qs->lo, &qs->hi);
	if (!qs->clamp_only || !qs_r2_safe(w, taps, oc, ic, B, T))
		return 0;
	qs->rcp = malloc(sizeof(float) * (size_t)oc);
	qs->b128 = malloc(sizeof(int32_t) * (size_t)oc);
	if (!qs->rcp || !qs->b128)
		return mx2_qsum_free(qs), -1;
	for (int o = 0; o < oc; o++) {
		if (!qs_fit_rcp(T[o], qs->hi, &qs->rcp[o])) {
			free(qs->rcp), free(qs->b128);
			qs->rcp = NULL, qs->b128 = NULL;
			return 0;
		}
		qs->b128[o] = (int32_t)((int64_t)B[o] + 128LL * T[o]);
	}
	qs->fit = 1;
	qs->x_lo = x_lo, qs->x_hi = x_hi;
	/* 1x1 (K = ic) or dense 3x3 (K = 9 ic, (ky, kx, ci) order; w is [tap][oc][ic]). A dense 3x3 whose
	 * whole sum does not fit 16 bits may still fit per kernel row: nseg 3 keeps one mid per row and
	 * the kernel widens each row into int32 before the next. */
	if ((taps == 1 || (taps == 9 && (oc & 31) == 0)) && (ic & 15) == 0 && (oc & 15) == 0 && x_lo >= 0 && x_hi <= 127 &&
	    x_lo <= x_hi) {
		int64_t *mid = malloc(sizeof(int64_t) * 3 * (size_t)oc);
		int fit16 = 0, K = taps * ic, nseg = 1;

		for (nseg = 1; mid && !fit16 && nseg <= (taps == 9 ? 3 : 1); nseg += 2) {
			int L = K / nseg;

			fit16 = 1;
			for (int o = 0; fit16 && o < oc; o++)
				for (int sg = 0; fit16 && sg < nseg; sg++) {
					int64_t smin, smax;

					qs_chan_span(w, o, oc, ic, sg * L, L, x_lo, x_hi, &smin, &smax);
					if (smax - smin > 65535)
						fit16 = 0;
					else
						mid[(size_t)sg * oc + o] = (smin + smax + 1) >> 1;
				}
		}
		nseg -= 2;
		if (fit16) {
			void *wp = NULL;

			if (posix_memalign(&wp, 16, (size_t)oc * (size_t)K))
				return free(mid), mx2_qsum_free(qs), -1;
			qs->wp16 = wp;
			qs->mid16 = malloc(sizeof(int16_t) * (size_t)nseg * (size_t)oc);
			qs->bfp_mid = malloc(sizeof(int32_t) * (size_t)oc);
			qs->rcpp = malloc(sizeof(float) * (size_t)oc);
			if (!qs->mid16 || !qs->bfp_mid || !qs->rcpp)
				return free(mid), mx2_qsum_free(qs), -1;
			for (int og = 0; og < oc / 16; og++)
				for (int p = 0; p < K / 2; p++)
					for (int h = 0; h < 2; h++)
						for (int k = 0; k < 8; k++) {
							int co = og * 16 + h * 8 + k;
							int8_t *dst = qs->wp16 + ((size_t)og * (size_t)(K / 2) + (size_t)p) * 32 + h * 16 + k * 2;

							dst[0] = QS_W(co, 2 * p);
							dst[1] = QS_W(co, 2 * p + 1);
						}
			for (int i = 0; i < nseg * oc; i++)
				qs->mid16[i] = (int16_t)mid[i];
			for (int og = 0; og < oc / 16; og++)
				for (int k = 0; k < 16; k++) {
					int co = og * 16 + perm[k];
					int64_t msum = 0;

					for (int sg = 0; sg < nseg; sg++)
						msum += mid[(size_t)sg * oc + co];
					qs->bfp_mid[og * 16 + k] = (int32_t)((int64_t)B[co] + 128LL * T[co] + 4LL * msum);
					qs->rcpp[og * 16 + k] = qs->rcp[co];
				}
			qs->dadds_ok = 1;
			qs->taps = taps;
			qs->nseg = nseg;
		}
		free(mid);
	}
	return 0;
}

void mx2_qsum_free(struct mx2qs *qs)
{
	free(qs->rcp), free(qs->b128);
	free(qs->wp16), free(qs->mid16), free(qs->bfp_mid), free(qs->rcpp);
	memset(qs, 0, sizeof(*qs));
}

#if !CONV_HAVE_MXU2
static inline int qs_fit_one(int32_t acc, int32_t bf4_128, float rcp, int lo, int hi)
{
	int32_t r2 = (int32_t)(4u * (uint32_t)acc + (uint32_t)bf4_128);
	float f;

	if (r2 < 0)
		r2 = 0;
	f = (float)r2 * rcp;
	if (f < (float)lo)
		f = (float)lo;
	if (f > (float)hi)
		f = (float)hi;
	return (int32_t)f;
}
#endif

#if CONV_HAVE_MXU2
static const float qs_cf[8] __attribute__((aligned(16))) = { -300.0f, -300.0f, -300.0f, -300.0f, 300.0f, 300.0f, 300.0f, 300.0f };

/* v20 = -300.0f, v21 = 300.0f, v22 = 128, v23 = 255, v28 = 0 */
static inline void qs_begin(void)
{
	register const void *a __asm__("$8") = qs_cf;

	__asm__ volatile(LU1Q(20, 0, GP0) LU1Q(21, 16, GP0) LI(22, 128, DF_W) LI(23, 255, DF_W) LI(28, 0, DF_W) : : "r"(a) : "memory");
}

/* the per-vector body: v(j) = acc -> r, v(16 + j) = u. v0..3 acc, v4..7 bf4, v8..11 rcp, v12..15 T */
#define QS_ONE(j)                                                                                  \
	ADD(j, j, j, DF_W) ADD(j, j, j, DF_W) ADD(j, j, 4 + (j), DF_W)                            \
	V_CVTS(16 + (j), j) V_FMUL(16 + (j), 16 + (j), 8 + (j)) V_FMAX(16 + (j), 16 + (j), 20)    \
	V_FMIN(16 + (j), 16 + (j), 21) V_TRUNC(16 + (j), 16 + (j))                                  \
	V_MUL(4 + (j), 16 + (j), 12 + (j)) SUB(4 + (j), j, 4 + (j), DF_W)                          \
	SRAI(8 + (j), 4 + (j), 31, DF_W) ADD(16 + (j), 16 + (j), 8 + (j), DF_W)                    \
	V_ANDV(8 + (j), 12 + (j), 8 + (j)) ADD(4 + (j), 4 + (j), 8 + (j), DF_W)                    \
	SUB(8 + (j), 4 + (j), 12 + (j), DF_W) SRAI(8 + (j), 8 + (j), 31, DF_W)                     \
	V_NORV(8 + (j), 8 + (j), 8 + (j)) SUB(16 + (j), 16 + (j), 8 + (j), DF_W)                   \
	ADD(16 + (j), 16 + (j), 22, DF_W) MAXS(16 + (j), 16 + (j), 28, DF_W) MINS(16 + (j), 16 + (j), 23, DF_W)

static inline void qs_u16(const int32_t *s, const int32_t *bf4, const float *rcp, const int32_t *T, int32_t *u)
{
	register const void *a __asm__("$8") = s;
	register const void *b __asm__("$9") = bf4;
	register const void *f __asm__("$10") = rcp;
	register const void *t __asm__("$11") = T;
	register void *o __asm__("$12") = u;

	__asm__ volatile(
		LU1Q(0, 0, GP0) LU1Q(1, 16, GP0) LU1Q(2, 32, GP0) LU1Q(3, 48, GP0)
		LU1Q(4, 0, GP1) LU1Q(5, 16, GP1) LU1Q(6, 32, GP1) LU1Q(7, 48, GP1)
		LU1Q(8, 0, GP2) LU1Q(9, 16, GP2) LU1Q(10, 32, GP2) LU1Q(11, 48, GP2)
		LU1Q(12, 0, GP3) LU1Q(13, 16, GP3) LU1Q(14, 32, GP3) LU1Q(15, 48, GP3)
		QS_ONE(0) QS_ONE(1) QS_ONE(2) QS_ONE(3)
		SU1Q(16, 0, GP4) SU1Q(17, 16, GP4) SU1Q(18, 32, GP4) SU1Q(19, 48, GP4)
		: : "r"(a), "r"(b), "r"(f), "r"(t), "r"(o) : "memory");
}

static inline void qs_u4(const int32_t *s, const int32_t *bf4, const float *rcp, const int32_t *T, int32_t *u)
{
	register const void *a __asm__("$8") = s;
	register const void *b __asm__("$9") = bf4;
	register const void *f __asm__("$10") = rcp;
	register const void *t __asm__("$11") = T;
	register void *o __asm__("$12") = u;

	__asm__ volatile(LU1Q(0, 0, GP0) LU1Q(4, 0, GP1) LU1Q(8, 0, GP2) LU1Q(12, 0, GP3) QS_ONE(0) SU1Q(16, 0, GP4)
			 : : "r"(a), "r"(b), "r"(f), "r"(t), "r"(o) : "memory");
}

static inline void qs_row(const int32_t *s, const int32_t *bf4, const float *rcp, const int32_t *T, const uint8_t *post, uint8_t *o, int noc)
{
	int32_t u[16] __attribute__((aligned(16)));
	int c = 0;

	for (; c + 16 <= noc; c += 16) {
		qs_u16(s + c, bf4 + c, rcp + c, T + c, u);
		if (post)
			for (int i = 0; i < 16; i++)
				o[c + i] = post[u[i]];
		else
			for (int i = 0; i < 16; i++)
				o[c + i] = (uint8_t)u[i];
	}
	for (; c + 4 <= noc; c += 4) {
		qs_u4(s + c, bf4 + c, rcp + c, T + c, u);
		for (int i = 0; i < 4; i++)
			o[c + i] = post ? post[u[i]] : (uint8_t)u[i];
	}
	for (; c < noc; c++) {
		int v = qs_one((int32_t)(4u * (uint32_t)s[c] + (uint32_t)bf4[c]), rcp[c], T[c]);

		o[c] = post ? post[v] : (uint8_t)v;
	}
}

/* Zero-correction fitted QSUM: v20 = 0, v21 = (float)lo, v22 = (float)hi, v27 = rq_sel[0], v28 = rq_sel[1] */
static inline void qs_fit_begin(int lo, int hi)
{
	float flh[8] __attribute__((aligned(16))) = { (float)lo, (float)lo, (float)lo, (float)lo, (float)hi, (float)hi, (float)hi, (float)hi };
	register const void *pf __asm__("$8") = flh;
	register const void *ps __asm__("$9") = rq_sel;

	__asm__ volatile(
		LI(20, 0, DF_W) LU1Q(21, 0, GP0) LU1Q(22, 16, GP0)
		LU1Q(27, 0, GP1) LU1Q(28, 16, GP1)
		: : "r"(pf), "r"(ps), "m"(flh) : "memory");
}

static inline void qs_fit_strip16(const int32_t *acc16, int n, const int32_t *bf, const float *rcp, uint8_t *q, int qstride, int lo)
{
	int j = 0;
	register const void *pb __asm__("$8") = bf;
	register const void *pr __asm__("$9") = rcp;

	__asm__ volatile(
		LU1Q(4, 0, GP0) LU1Q(5, 16, GP0) LU1Q(6, 32, GP0) LU1Q(7, 48, GP0)
		LU1Q(8, 0, GP1) LU1Q(9, 16, GP1) LU1Q(10, 32, GP1) LU1Q(11, 48, GP1)
		: : "r"(pb), "r"(pr) : "memory");
	if (lo == 0) {
		for (; j + 2 <= n; j += 2) {
			register const int32_t *a0 __asm__("$8") = acc16 + (long)j * 16;
			register const int32_t *a1 __asm__("$9") = a0 + 16;
			register uint8_t *o0 __asm__("$10") = q + (long)j * qstride;
			register uint8_t *o1 __asm__("$11") = o0 + qstride;

			__asm__ volatile(
				LU1Q(0, 0, GP0) LU1Q(12, 0, GP1) LU1Q(1, 16, GP0) LU1Q(13, 16, GP1)
				LU1Q(2, 32, GP0) LU1Q(14, 32, GP1) LU1Q(3, 48, GP0) LU1Q(15, 48, GP1)
				ADD(0, 0, 0, DF_W) ADD(12, 12, 12, DF_W) ADD(1, 1, 1, DF_W) ADD(13, 13, 13, DF_W)
				ADD(2, 2, 2, DF_W) ADD(14, 14, 14, DF_W) ADD(3, 3, 3, DF_W) ADD(15, 15, 15, DF_W)
				ADD(0, 0, 0, DF_W) ADD(12, 12, 12, DF_W) ADD(1, 1, 1, DF_W) ADD(13, 13, 13, DF_W)
				ADD(2, 2, 2, DF_W) ADD(14, 14, 14, DF_W) ADD(3, 3, 3, DF_W) ADD(15, 15, 15, DF_W)
				ADD(0, 0, 4, DF_W) ADD(12, 12, 4, DF_W) ADD(1, 1, 5, DF_W) ADD(13, 13, 5, DF_W)
				ADD(2, 2, 6, DF_W) ADD(14, 14, 6, DF_W) ADD(3, 3, 7, DF_W) ADD(15, 15, 7, DF_W)
				MAXS(0, 0, 20, DF_W) MAXS(12, 12, 20, DF_W) MAXS(1, 1, 20, DF_W) MAXS(13, 13, 20, DF_W)
				MAXS(2, 2, 20, DF_W) MAXS(14, 14, 20, DF_W) MAXS(3, 3, 20, DF_W) MAXS(15, 15, 20, DF_W)
				V_CVTS(0, 0) V_CVTS(12, 12) V_CVTS(1, 1) V_CVTS(13, 13)
				V_CVTS(2, 2) V_CVTS(14, 14) V_CVTS(3, 3) V_CVTS(15, 15)
				V_FMUL(0, 0, 8) V_FMUL(12, 12, 8) V_FMUL(1, 1, 9) V_FMUL(13, 13, 9)
				V_FMUL(2, 2, 10) V_FMUL(14, 14, 10) V_FMUL(3, 3, 11) V_FMUL(15, 15, 11)
				V_FMIN(0, 0, 22) V_FMIN(12, 12, 22) V_FMIN(1, 1, 22) V_FMIN(13, 13, 22)
				V_FMIN(2, 2, 22) V_FMIN(14, 14, 22) V_FMIN(3, 3, 22) V_FMIN(15, 15, 22)
				V_TRUNC(0, 0) V_TRUNC(12, 12) V_TRUNC(1, 1) V_TRUNC(13, 13)
				V_TRUNC(2, 2) V_TRUNC(14, 14) V_TRUNC(3, 3) V_TRUNC(15, 15)
				SHUFV(16, 1, 0, 27) SHUFV(19, 13, 12, 27)
				SHUFV(17, 3, 2, 27) SHUFV(29, 15, 14, 27)
				SHUFV(18, 17, 16, 28) SHUFV(30, 29, 19, 28)
				SU1Q(18, 0, GP2) SU1Q(30, 0, GP3)
				: : "r"(a0), "r"(a1), "r"(o0), "r"(o1) : "memory");
		}
	}
	for (; j < n; j++) {
		register const int32_t *a0 __asm__("$8") = acc16 + (long)j * 16;
		register uint8_t *o0 __asm__("$9") = q + (long)j * qstride;

		if (lo == 0)
			__asm__ volatile(
				LU1Q(0, 0, GP0) LU1Q(1, 16, GP0) LU1Q(2, 32, GP0) LU1Q(3, 48, GP0)
				ADD(0, 0, 0, DF_W) ADD(1, 1, 1, DF_W) ADD(2, 2, 2, DF_W) ADD(3, 3, 3, DF_W)
				ADD(0, 0, 0, DF_W) ADD(1, 1, 1, DF_W) ADD(2, 2, 2, DF_W) ADD(3, 3, 3, DF_W)
				ADD(0, 0, 4, DF_W) ADD(1, 1, 5, DF_W) ADD(2, 2, 6, DF_W) ADD(3, 3, 7, DF_W)
				MAXS(0, 0, 20, DF_W) MAXS(1, 1, 20, DF_W) MAXS(2, 2, 20, DF_W) MAXS(3, 3, 20, DF_W)
				V_CVTS(0, 0) V_CVTS(1, 1) V_CVTS(2, 2) V_CVTS(3, 3)
				V_FMUL(0, 0, 8) V_FMUL(1, 1, 9) V_FMUL(2, 2, 10) V_FMUL(3, 3, 11)
				V_FMIN(0, 0, 22) V_FMIN(1, 1, 22) V_FMIN(2, 2, 22) V_FMIN(3, 3, 22)
				V_TRUNC(0, 0) V_TRUNC(1, 1) V_TRUNC(2, 2) V_TRUNC(3, 3)
				SHUFV(16, 1, 0, 27) SHUFV(17, 3, 2, 27) SHUFV(18, 17, 16, 28) SU1Q(18, 0, GP1)
				: : "r"(a0), "r"(o0) : "memory");
		else
			__asm__ volatile(
				LU1Q(0, 0, GP0) LU1Q(1, 16, GP0) LU1Q(2, 32, GP0) LU1Q(3, 48, GP0)
				ADD(0, 0, 0, DF_W) ADD(1, 1, 1, DF_W) ADD(2, 2, 2, DF_W) ADD(3, 3, 3, DF_W)
				ADD(0, 0, 0, DF_W) ADD(1, 1, 1, DF_W) ADD(2, 2, 2, DF_W) ADD(3, 3, 3, DF_W)
				ADD(0, 0, 4, DF_W) ADD(1, 1, 5, DF_W) ADD(2, 2, 6, DF_W) ADD(3, 3, 7, DF_W)
				MAXS(0, 0, 20, DF_W) MAXS(1, 1, 20, DF_W) MAXS(2, 2, 20, DF_W) MAXS(3, 3, 20, DF_W)
				V_CVTS(0, 0) V_CVTS(1, 1) V_CVTS(2, 2) V_CVTS(3, 3)
				V_FMUL(0, 0, 8) V_FMUL(1, 1, 9) V_FMUL(2, 2, 10) V_FMUL(3, 3, 11)
				V_FMAX(0, 0, 21) V_FMAX(1, 1, 21) V_FMAX(2, 2, 21) V_FMAX(3, 3, 21)
				V_FMIN(0, 0, 22) V_FMIN(1, 1, 22) V_FMIN(2, 2, 22) V_FMIN(3, 3, 22)
				V_TRUNC(0, 0) V_TRUNC(1, 1) V_TRUNC(2, 2) V_TRUNC(3, 3)
				SHUFV(16, 1, 0, 27) SHUFV(17, 3, 2, 27) SHUFV(18, 17, 16, 28) SU1Q(18, 0, GP1)
				: : "r"(a0), "r"(o0) : "memory");
	}
}

/* Exact QSUM 16-ch L1 strip path when rcp cannot prove zero correction (v20=-300, v21=300, v22=128, v23=hi, v28=lo, v29/v30=rq_sel) */
static inline void qs_exact_begin(int lo, int hi)
{
	int32_t clh[8] __attribute__((aligned(16))) = { lo, lo, lo, lo, hi, hi, hi, hi };
	register const void *a __asm__("$8") = qs_cf;
	register const void *b __asm__("$9") = clh;
	register const void *c __asm__("$10") = rq_sel;

	__asm__ volatile(
		LU1Q(20, 0, GP0) LU1Q(21, 16, GP0) LI(22, 128, DF_W)
		LU1Q(28, 0, GP1) LU1Q(23, 16, GP1)
		LU1Q(29, 0, GP2) LU1Q(30, 16, GP2)
		: : "r"(a), "r"(b), "r"(c), "m"(clh) : "memory");
}

static inline void qs_exact_strip16(const int32_t *acc16, int n, const int32_t *bf4, const float *rcp, const int32_t *T, uint8_t *q, int qstride, int lo, int hi)
{
	(void)lo, (void)hi;
	for (int j = 0; j < n; j++) {
		register const void *a __asm__("$8") = acc16 + (long)j * 16;
		register const void *b __asm__("$9") = bf4;
		register const void *f __asm__("$10") = rcp;
		register const void *t __asm__("$11") = T;
		register void *o __asm__("$12") = q + (long)j * qstride;

		__asm__ volatile(
			LU1Q(0, 0, GP0) LU1Q(1, 16, GP0) LU1Q(2, 32, GP0) LU1Q(3, 48, GP0)
			LU1Q(4, 0, GP1) LU1Q(5, 16, GP1) LU1Q(6, 32, GP1) LU1Q(7, 48, GP1)
			LU1Q(8, 0, GP2) LU1Q(9, 16, GP2) LU1Q(10, 32, GP2) LU1Q(11, 48, GP2)
			LU1Q(12, 0, GP3) LU1Q(13, 16, GP3) LU1Q(14, 32, GP3) LU1Q(15, 48, GP3)
			QS_ONE(0) QS_ONE(1) QS_ONE(2) QS_ONE(3)
			SHUFV(0, 17, 16, 29) SHUFV(1, 19, 18, 29) SHUFV(2, 1, 0, 30) SU1Q(2, 0, GP4)
			: : "r"(a), "r"(b), "r"(f), "r"(t), "r"(o) : "memory");
	}
}
#else
static inline void qs_begin(void) {}

static inline void qs_row(const int32_t *s, const int32_t *bf4, const float *rcp, const int32_t *T, const uint8_t *post, uint8_t *o, int noc)
{
	for (int c = 0; c < noc; c++) {
		int v = qs_one((int32_t)(4u * (uint32_t)s[c] + (uint32_t)bf4[c]), rcp[c], T[c]);

		o[c] = post ? post[v] : (uint8_t)v;
	}
}
#endif

void mx2_requant_lut(const int32_t *S, int npx, int noc, const int32_t *B, const float *Fl, const uint8_t *lut, uint8_t *q)
{
	rq_begin();
	for (int p = 0; p < npx; p++)
		rq_row(S + (long)p * noc, B, Fl, lut, q + (long)p * noc, noc);
}

void mx2_requant_fit(const int32_t *S, int npx, int noc, const int32_t *B, const float *Fl, const uint8_t *lut, float amul, int anc, uint8_t *q)
{
	struct mx2rq rq = { B, Fl, lut, 0, NULL, NULL, amul, anc, NULL, NULL, 0 };

	rq_begin();
	if (rq_fit_ok(&rq, q, 0, noc)) {
		rq_begin_fit(amul);
		for (int p = 0; p < npx; p++)
			rq_rowv(S + (long)p * noc, B, Fl, q + (long)p * noc, noc, anc);
		return;
	}
	for (int p = 0; p < npx; p++)
		rq_row(S + (long)p * noc, B, Fl, lut, q + (long)p * noc, noc);
}

void mx2_silu_prepare(struct mx2silu *s, const int16_t y[32], const int16_t dy[32])
{
	for (int i = 0; i < 16; i++) {
		uint16_t ye = (uint16_t)y[2 * i], yo = (uint16_t)y[2 * i + 1];
		uint16_t de = (uint16_t)dy[2 * i], d_o = (uint16_t)dy[2 * i + 1];

		s->ylo[i] = (uint8_t)ye, s->ylo[16 + i] = (uint8_t)yo;
		s->yhi[i] = (uint8_t)(ye >> 8), s->yhi[16 + i] = (uint8_t)(yo >> 8);
		s->dlo[i] = (uint8_t)de, s->dlo[16 + i] = (uint8_t)d_o;
		s->dhi[i] = (uint8_t)(de >> 8), s->dhi[16 + i] = (uint8_t)(d_o >> 8);
	}
}

/* ------------------------------------------------------------------------------------------------
 * depthwise conv + table requant, fused. 16 channels at a time: two taps interleave per byte pair
 * (SHUFV), DOTPS.h sums each pair into an int16 (|pair| <= 2 * 127 * 128), DADDS.w widens and
 * accumulates into int32 (even / odd channels apart), so the sums are exact; then the same vector
 * requant as above. x is held as x ^ 0x80; the fold 128 * sum(w) goes into the bias.
 * ---------------------------------------------------------------------------------------------- */
static int dw_prepare(struct mx2dw *d, const int8_t *w, int kh, int kw, int oc, const int32_t *B, const float *Fl, const int32_t *T,
		      const uint8_t *post, int x_lo, int x_hi)
{
	static const int perm[16] = { 0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15 };
	int taps = kh * kw, np = (taps + 1) / 2, ng = oc / 16;

	memset(d, 0, sizeof(*d));
	if (oc % 16 || oc < 16 || taps < 1 || taps > 64 || oc > 2048)
		return -1;
	d->w = malloc((size_t)taps * (size_t)oc);
	d->wi = malloc((size_t)ng * (size_t)np * 32 + 16);
	d->bfp = malloc(sizeof(int32_t) * (size_t)oc);
	d->flp = malloc(sizeof(float) * (size_t)oc);
	d->bf = malloc(sizeof(int32_t) * (size_t)oc);
	d->b0 = malloc(sizeof(int32_t) * (size_t)oc);
	d->fl0 = malloc(sizeof(float) * (size_t)oc);
	d->tp = malloc(sizeof(int32_t) * (size_t)oc);
	d->t0 = malloc(sizeof(int32_t) * (size_t)oc);
	if (!d->w || !d->wi || !d->bfp || !d->flp || !d->bf || !d->b0 || !d->fl0 || !d->tp || !d->t0)
		return mx2_dw_free(d), -1;
	memcpy(d->w, w, (size_t)taps * (size_t)oc);
	for (long i = 0; i < (long)taps * oc; i++)
		if (w[i] == -128)
			return mx2_dw_free(d), -1;
	for (int o = 0; o < oc; o++) {
		int32_t fold = 0;

		for (int t = 0; t < taps; t++)
			fold += 128 * w[(long)t * oc + o];
		d->bf[o] = T ? (int32_t)((uint32_t)B[o] + 4u * (uint32_t)fold) : (int32_t)((uint32_t)B[o] + (uint32_t)fold);
	}
	for (int g = 0; g < ng; g++) {
		for (int p = 0; p < np; p++)
			for (int h = 0; h < 2; h++)
				for (int i = 0; i < 8; i++) {
					int c = g * 16 + h * 8 + i, ta = 2 * p, tb = 2 * p + 1;
					int8_t *dst = d->wi + ((long)g * np + p) * 32 + h * 16 + i * 2;

					dst[0] = w[(long)ta * oc + c];
					dst[1] = tb < taps ? w[(long)tb * oc + c] : 0;
				}
		for (int k = 0; k < 16; k++)
			d->bfp[g * 16 + k] = d->bf[g * 16 + perm[k]], d->flp[g * 16 + k] = T ? 1.0f / (float)T[g * 16 + perm[k]] : Fl[g * 16 + perm[k]],
			d->tp[g * 16 + k] = T ? T[g * 16 + perm[k]] : 1;
	}
	memcpy(d->b0, B, sizeof(int32_t) * (size_t)oc);
	if (Fl)
		memcpy(d->fl0, Fl, sizeof(float) * (size_t)oc);
	if (T)
		memcpy(d->t0, T, sizeof(int32_t) * (size_t)oc);
	d->qsum = T != NULL;
	d->kh = kh, d->kw = kw, d->oc = oc, d->ng = ng, d->np = np;
	if (T && qs_post_clamp(post, &d->qs_lo, &d->qs_hi) && qs_r2_safe(w, taps, oc, 1, B, T)) {
		int all = 1;

		for (int o = 0; o < oc; o++)
			if (!qs_fit_rcp(T[o], d->qs_hi, &d->fl0[o])) {
				all = 0;
				break;
			}
		if (all) {
			d->qbfp = malloc(sizeof(int32_t) * (size_t)oc);
			d->qflp = malloc(sizeof(float) * (size_t)oc);
			if (!d->qbfp || !d->qflp)
				return mx2_dw_free(d), -1;
			for (int g = 0; g < ng; g++)
				for (int k = 0; k < 16; k++) {
					int c = g * 16 + perm[k];

					d->qbfp[g * 16 + k] = (int32_t)((uint32_t)d->bf[c] + 128u * (uint32_t)T[c]);
					d->qflp[g * 16 + k] = d->fl0[c];
				}
			d->qs_fit = 1;
			d->x_lo = x_lo, d->x_hi = x_hi;
			if (kh == 3 && kw == 3 && oc % 16 == 0 && x_lo >= 0 && x_hi <= 127 && x_lo <= x_hi) {
				int64_t *mid = malloc(sizeof(int64_t) * (size_t)oc);
				int fit16 = mid != NULL;

				for (int o = 0; fit16 && o < oc; o++) {
					int64_t smin = 0, smax = 0;

					for (int tt = 0; tt < taps; tt++) {
						int64_t wv = w[(long)tt * oc + o];

						if (wv >= 0)
							smin += wv * x_lo, smax += wv * x_hi;
						else
							smin += wv * x_hi, smax += wv * x_lo;
					}
					if (smax - smin > 65535)
						fit16 = 0;
					else
						mid[o] = (smin + smax + 1) >> 1;
				}
				if (fit16) {
					d->mid16 = malloc(sizeof(int16_t) * (size_t)oc);
					d->qbfp_mid = malloc(sizeof(int32_t) * (size_t)oc);
					if (!d->mid16 || !d->qbfp_mid)
						return free(mid), mx2_dw_free(d), -1;
					for (int o = 0; o < oc; o++)
						d->mid16[o] = (int16_t)mid[o];
					for (int g = 0; g < ng; g++)
						for (int k = 0; k < 16; k++) {
							int c = g * 16 + perm[k];

							d->qbfp_mid[g * 16 + k] = (int32_t)((int64_t)B[c] + 128LL * T[c] + 4LL * mid[c]);
						}
					d->dadds_ok = 1;
				}
				free(mid);
			}
		}
	}
	return 0;
}

int mx2_dw_prepare(struct mx2dw *d, const int8_t *w, int kh, int kw, int oc, const int32_t *B, const float *Fl)
{
	return dw_prepare(d, w, kh, kw, oc, B, Fl, NULL, NULL, 0, 255);
}

int mx2_dw_prepare_qsum(struct mx2dw *d, const int8_t *w, int kh, int kw, int oc, const int32_t *B, const int32_t *T, const uint8_t *post,
			int x_lo, int x_hi)
{
	return dw_prepare(d, w, kh, kw, oc, B, NULL, T, post, x_lo, x_hi);
}

void mx2_dw_free(struct mx2dw *d)
{
	free(d->w), free(d->wi), free(d->bfp), free(d->flp), free(d->bf), free(d->b0), free(d->fl0), free(d->tp), free(d->t0);
	free(d->qbfp), free(d->qflp), free(d->mid16), free(d->qbfp_mid);
	memset(d, 0, sizeof(*d));
}

#if CONV_HAVE_MXU2
static const uint8_t dw_rlo[16] __attribute__((aligned(16))) = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
static const uint8_t dw_rhi[16] __attribute__((aligned(16))) = { 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31 };
static const uint32_t dw_mev[4] __attribute__((aligned(16))) = { 1, 1, 1, 1 };
static const uint32_t dw_mod[4] __attribute__((aligned(16))) = { 0x10000, 0x10000, 0x10000, 0x10000 };

/* v24 = interleave-low selector, v25 = high, v26 = even-halfword mask, v27 = odd; v0..v3 = the accumulators */
static inline void dw_begin(void)
{
	register const void *a __asm__("$8") = dw_rlo;
	register const void *b __asm__("$9") = dw_rhi;
	register const void *c __asm__("$10") = dw_mev;
	register const void *e __asm__("$11") = dw_mod;

	__asm__ volatile(LU1Q(24, 0, GP0) LU1Q(25, 0, GP1) LU1Q(26, 0, GP2) LU1Q(27, 0, GP3) : : "r"(a), "r"(b), "r"(c), "r"(e) : "memory");
}

static inline void dw_zero(void)
{
	__asm__ volatile(LI(0, 0, DF_W) LI(1, 0, DF_W) LI(2, 0, DF_W) LI(3, 0, DF_W) : : : "memory");
}

/* one tap pair: a, b = 16 channel bytes (x codes, not yet xored), w = 32 bytes of interleaved weights */
static inline void dw_pair(const uint8_t *a, const uint8_t *b, const int8_t *w)
{
	register const void *pa __asm__("$8") = a;
	register const void *pb __asm__("$9") = b;
	register const void *pw __asm__("$10") = w;

	__asm__ volatile(
		LU1Q(4, 0, GP0) LU1Q(5, 0, GP1) XORIB(4, 4, 0x80) XORIB(5, 5, 0x80)
		SHUFV(6, 5, 4, 24) SHUFV(7, 5, 4, 25)
		LU1Q(8, 0, GP2) LU1Q(9, 16, GP2)
		DOTPS(10, 6, 8, DF_H) DOTPS(11, 7, 9, DF_H)
		DADDS(0, 10, 26, DF_W) DADDS(1, 10, 27, DF_W) DADDS(2, 11, 26, DF_W) DADDS(3, 11, 27, DF_W)
		: : "r"(pa), "r"(pb), "r"(pw) : "memory");
}

/* act 6 finish: v0..v3 = the sums (no fold), bf4 / rcp / T permuted like the lanes -> u[16] */
static inline void dw_finish_qs(const int32_t *bf4, const float *rcp, const int32_t *T, int32_t *u)
{
	register const void *b __asm__("$9") = bf4;
	register const void *f __asm__("$10") = rcp;
	register const void *t __asm__("$11") = T;
	register void *o __asm__("$12") = u;

	__asm__ volatile(
		LU1Q(4, 0, GP1) LU1Q(5, 16, GP1) LU1Q(6, 32, GP1) LU1Q(7, 48, GP1)
		LU1Q(8, 0, GP2) LU1Q(9, 16, GP2) LU1Q(10, 32, GP2) LU1Q(11, 48, GP2)
		LU1Q(12, 0, GP3) LU1Q(13, 16, GP3) LU1Q(14, 32, GP3) LU1Q(15, 48, GP3)
		QS_ONE(0) QS_ONE(1) QS_ONE(2) QS_ONE(3)
		SU1Q(16, 0, GP4) SU1Q(17, 16, GP4) SU1Q(18, 32, GP4) SU1Q(19, 48, GP4)
		: : "r"(b), "r"(f), "r"(t), "r"(o) : "memory");
}

/* acc v0..v3 + bf -> t[16] (permuted channel order), v20..v23 hold the requant constants */
static inline void dw_finish(const int32_t *bfp, const float *flp, int32_t *t)
{
	register const void *b __asm__("$9") = bfp;
	register const void *f __asm__("$10") = flp;
	register void *o __asm__("$11") = t;

	__asm__ volatile(
		LU1Q(4, 0, GP1) LU1Q(5, 16, GP1) LU1Q(6, 32, GP1) LU1Q(7, 48, GP1)
		LU1Q(8, 0, GP2) LU1Q(9, 16, GP2) LU1Q(10, 32, GP2) LU1Q(11, 48, GP2)
		ADD(0, 0, 4, DF_W) ADD(1, 1, 5, DF_W) ADD(2, 2, 6, DF_W) ADD(3, 3, 7, DF_W)
		V_CVTS(0, 0) V_CVTS(1, 1) V_CVTS(2, 2) V_CVTS(3, 3)
		V_FMUL(0, 0, 8) V_FMUL(1, 1, 9) V_FMUL(2, 2, 10) V_FMUL(3, 3, 11)
		V_FMAX(0, 0, 20) V_FMAX(1, 1, 20) V_FMAX(2, 2, 20) V_FMAX(3, 3, 20)
		V_FMIN(0, 0, 21) V_FMIN(1, 1, 21) V_FMIN(2, 2, 21) V_FMIN(3, 3, 21)
		V_CVTFS(0, 0) V_CVTFS(1, 1) V_CVTFS(2, 2) V_CVTFS(3, 3)
		MAXS(0, 0, 22, DF_W) MAXS(1, 1, 22, DF_W) MAXS(2, 2, 22, DF_W) MAXS(3, 3, 22, DF_W)
		MINS(0, 0, 23, DF_W) MINS(1, 1, 23, DF_W) MINS(2, 2, 23, DF_W) MINS(3, 3, 23, DF_W)
		SU1Q(0, 0, GP3) SU1Q(1, 16, GP3) SU1Q(2, 32, GP3) SU1Q(3, 48, GP3)
		: : "r"(b), "r"(f), "r"(o) : "memory");
}

/* stage 2 constants for dw_finish_fit (v12 = amul, v13 = 0, v14 = 255, v15 = narrowing control 1, v16 = control 2 with the lane permutation folded in) */
static uint8_t dw_selp[16] __attribute__((aligned(16)));

static inline void dw_begin_fit(float amul)
{
	float av[4] __attribute__((aligned(16))) = { amul, amul, amul, amul };
	register const void *a __asm__("$8") = av;
	register const void *b __asm__("$9") = rq_sel;
	register const void *c __asm__("$10") = dw_selp;

	if (!dw_selp[1]) {		/* out[c] = lane inv[c] of the 16 narrowed bytes (lane j is byte 2j or 2(j-8)+1 of the concatenation) */
		static const int perm[16] = { 0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15 };
		uint8_t sel[16];

		for (int k = 0; k < 16; k++)
			sel[perm[k]] = (uint8_t)(k < 8 ? 2 * k : 2 * (k - 8) + 1);
		memcpy(dw_selp, sel, 16);
	}
	__asm__ volatile(LU1Q(12, 0, GP0) LU1Q(15, 0, GP1) LU1Q(16, 0, GP2) LI(13, 0, DF_W) LI(14, 255, DF_W) : : "r"(a), "r"(b), "r"(c), "m"(av), "m"(dw_selp) : "memory");
}

/* acc v0..v3 + bf -> 16 requantized bytes in channel order, one store to o (16-byte aligned). The stage-2 constants are v12 = amul, v13 = 0, v14 = 255, v15 / v16 = controls */
#define DWF_S1		LU1Q(4, 0, GP1) LU1Q(5, 16, GP1) LU1Q(6, 32, GP1) LU1Q(7, 48, GP1) \
			LU1Q(8, 0, GP2) LU1Q(9, 16, GP2) LU1Q(10, 32, GP2) LU1Q(11, 48, GP2) \
			ADD(0, 0, 4, DF_W) ADD(1, 1, 5, DF_W) ADD(2, 2, 6, DF_W) ADD(3, 3, 7, DF_W) \
			V_CVTS(0, 0) V_CVTS(1, 1) V_CVTS(2, 2) V_CVTS(3, 3) \
			V_FMUL(0, 0, 8) V_FMUL(1, 1, 9) V_FMUL(2, 2, 10) V_FMUL(3, 3, 11) \
			V_FMAX(0, 0, 20) V_FMAX(1, 1, 20) V_FMAX(2, 2, 20) V_FMAX(3, 3, 20) \
			V_FMIN(0, 0, 21) V_FMIN(1, 1, 21) V_FMIN(2, 2, 21) V_FMIN(3, 3, 21) \
			V_CVTFS(0, 0) V_CVTFS(1, 1) V_CVTFS(2, 2) V_CVTFS(3, 3)
#define DWF_S1CLAMP	MAXS(0, 0, 22, DF_W) MAXS(1, 1, 22, DF_W) MAXS(2, 2, 22, DF_W) MAXS(3, 3, 22, DF_W) \
			MINS(0, 0, 23, DF_W) MINS(1, 1, 23, DF_W) MINS(2, 2, 23, DF_W) MINS(3, 3, 23, DF_W)
#define DWF_S2		V_CVTS(0, 0) V_CVTS(1, 1) V_CVTS(2, 2) V_CVTS(3, 3) \
			V_FMUL(0, 0, 12) V_FMUL(1, 1, 12) V_FMUL(2, 2, 12) V_FMUL(3, 3, 12) \
			V_CVTFS(0, 0) V_CVTFS(1, 1) V_CVTFS(2, 2) V_CVTFS(3, 3)
#define DWF_S2CLAMP	MAXS(0, 0, 13, DF_W) MAXS(1, 1, 13, DF_W) MAXS(2, 2, 13, DF_W) MAXS(3, 3, 13, DF_W) \
			MINS(0, 0, 14, DF_W) MINS(1, 1, 14, DF_W) MINS(2, 2, 14, DF_W) MINS(3, 3, 14, DF_W)
#define DWF_NARROW	SHUFV(4, 1, 0, 15) SHUFV(5, 3, 2, 15) SHUFV(6, 5, 4, 16) SU1Q(6, 0, GP3)

static inline void dw_finish_fit(const int32_t *bfp, const float *flp, uint8_t *o, int anc)
{
	register const void *b __asm__("$9") = bfp;
	register const void *f __asm__("$10") = flp;
	register void *p __asm__("$11") = o;

	if (anc)
		__asm__ volatile(DWF_S1 DWF_S2 DWF_NARROW : : "r"(b), "r"(f), "r"(p) : "memory");
	else
		__asm__ volatile(DWF_S1 DWF_S1CLAMP DWF_S2 DWF_S2CLAMP DWF_NARROW : : "r"(b), "r"(f), "r"(p) : "memory");
}

static void dw_fill_row(uint8_t *dst, const uint8_t *x, int H, int W, int oc, int ps, int iy, int pad_l, int pad_r, uint8_t padb)
{
	size_t rw = (size_t)(W + pad_l + pad_r) * (size_t)oc;

	if (iy < 0 || iy >= H) {
		memset(dst, padb, rw);
		return;
	}
	if (pad_l > 0)
		memset(dst, padb, (size_t)pad_l * (size_t)oc);
	if (pad_r > 0)
		memset(dst + (size_t)(pad_l + W) * (size_t)oc, padb, (size_t)pad_r * (size_t)oc);
	uint8_t *mid = dst + (size_t)pad_l * (size_t)oc;

	if (ps == oc) {
		xor80_v(mid, x + (size_t)iy * (size_t)W * (size_t)oc, W * oc);
	} else {
		const uint8_t *src = x + (size_t)iy * (size_t)W * (size_t)ps;

		for (int ix = 0; ix < W; ix++)
			xor80_v(mid + (size_t)ix * (size_t)oc, src + (size_t)ix * (size_t)ps, oc);
	}
}

/* 3x3 depthwise with fitted stage 2 and anc==1: 3-row pre-XORed/padded L1 ring buffer,
 * all 10 weight vectors and flp[0..3] hoisted out of the ox loop, bfp loaded straight into v0..v3 */
static void dw3x3_fit_anc(const struct mx2dw *d, int stride, int pad, int pad_x, int padval,
			  const uint8_t *x, int H, int W, int ps, uint8_t *q, int qps)
{
	int oc = d->oc, ng = d->ng, qstride = qps ? qps : oc;
	int OH = (H + 2 * pad + pad_x - 3) / stride + 1;
	int OW = (W + 2 * pad + pad_x - 3) / stride + 1;
	int pad_l = pad;
	int max_ix = (OW - 1) * stride + 2 - pad;
	int pad_r = max_ix >= W ? max_ix - (W - 1) : 0;
	size_t rs = (size_t)(W + pad_l + pad_r) * (size_t)oc;
	uint8_t padb = (uint8_t)((uint8_t)padval ^ 0x80);
	uint8_t sbuf[16384] __attribute__((aligned(16)));
	uint8_t *heap = 3 * rs <= sizeof(sbuf) ? NULL : malloc(3 * rs + 16);
	uint8_t *ring = heap ? (uint8_t *)(((uintptr_t)heap + 15) & ~(uintptr_t)15) : sbuf;
	int slot_iy[3] = { -0x40000000, -0x40000000, -0x40000000 };
	float av[4] __attribute__((aligned(16))) = { d->amul, d->amul, d->amul, d->amul };

	if (!dw_selp[1]) {
		static const int perm[16] = { 0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15 };
		uint8_t sel[16];

		for (int k = 0; k < 16; k++)
			sel[perm[k]] = (uint8_t)(k < 8 ? 2 * k : 2 * (k - 8) + 1);
		memcpy(dw_selp, sel, 16);
	}
	{
		register const void *a0 __asm__("$8") = dw_rlo;
		register const void *a1 __asm__("$9") = dw_rhi;
		register const void *a2 __asm__("$10") = dw_mev;
		register const void *a3 __asm__("$11") = dw_mod;
		register const void *a4 __asm__("$12") = rq_cf;
		register const void *a5 __asm__("$13") = av;
		register const void *a6 __asm__("$14") = rq_sel;
		register const void *a7 __asm__("$15") = dw_selp;

		__asm__ volatile(
			LU1Q(18, 0, GP0) LU1Q(19, 0, GP1) LU1Q(20, 0, GP2) LU1Q(21, 0, GP3)
			LU1Q(22, 0, GP4) LU1Q(23, 16, GP4) LU1Q(24, 0, GP5)
			LU1Q(25, 0, GP6) LU1Q(26, 0, GP7)
			: : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(a4), "r"(a5), "r"(a6), "r"(a7),
			    "m"(av), "m"(dw_selp) : "memory");
	}
	for (int oy = 0; oy < OH; oy++) {
		int y0 = oy * stride - pad;
		const uint8_t *rp[3];

		for (int ky = 0; ky < 3; ky++) {
			int iy = y0 + ky;
			int s = (iy + pad) % 3;

			if (slot_iy[s] != iy) {
				dw_fill_row(ring + (size_t)s * rs, x, H, W, oc, ps, iy, pad_l, pad_r, padb);
				slot_iy[s] = iy;
			}
			rp[ky] = ring + (size_t)s * rs;
		}
		for (int g = 0; g < ng; g++) {
			{
				register const int8_t *pw __asm__("$8") = d->wi + (long)g * 5 * 32;
				register const float *pf __asm__("$9") = d->flp + 16 * g;

				__asm__ volatile(
					LU1Q(8, 0, GP0) LU1Q(9, 16, GP0) LU1Q(10, 32, GP0) LU1Q(11, 48, GP0)
					LU1Q(12, 64, GP0) LU1Q(13, 80, GP0) LU1Q(14, 96, GP0) LU1Q(15, 112, GP0)
					LU1Q(16, 128, GP0) LU1Q(17, 144, GP0)
					LU1Q(27, 0, GP1) LU1Q(28, 16, GP1) LU1Q(29, 32, GP1) LU1Q(30, 48, GP1)
					: : "r"(pw), "r"(pf) : "memory");
			}
			size_t c1 = (size_t)oc, c2 = 2 * (size_t)oc;
			const int32_t *bf = d->bfp + 16 * g;
			uint8_t *qo = q + (size_t)oy * (size_t)OW * (size_t)qstride + 16 * g;

			for (int ox = 0; ox < OW; ox++) {
				size_t xoff = (size_t)ox * (size_t)stride * (size_t)oc + 16 * g;
				register const uint8_t *p0 __asm__("$8") = rp[0] + xoff;
				register const uint8_t *p1 __asm__("$9") = rp[1] + xoff;
				register const uint8_t *p2 __asm__("$10") = rp[2] + xoff;
				register size_t rc1 __asm__("$11") = c1;
				register size_t rc2 __asm__("$12") = c2;
				register const int32_t *pbf __asm__("$13") = bf;
				register uint8_t *po __asm__("$14") = qo + (size_t)ox * (size_t)qstride;

				__asm__ volatile(
					LU1Q(0, 0, GP5) LU1Q(1, 16, GP5) LU1Q(2, 32, GP5) LU1Q(3, 48, GP5)
					LU1Q(4, 0, GP0) LU1QX(5, GP0, GP3)
					SHUFV(6, 5, 4, 18) SHUFV(7, 5, 4, 19)
					DOTPS(6, 6, 8, DF_H) DOTPS(7, 7, 9, DF_H)
					LU1QX(4, GP0, GP4) LU1Q(5, 0, GP1)
					DADDS(0, 6, 20, DF_W) DADDS(1, 6, 21, DF_W) DADDS(2, 7, 20, DF_W) DADDS(3, 7, 21, DF_W)

					SHUFV(6, 5, 4, 18) SHUFV(7, 5, 4, 19)
					DOTPS(6, 6, 10, DF_H) DOTPS(7, 7, 11, DF_H)
					LU1QX(4, GP1, GP3) LU1QX(5, GP1, GP4)
					DADDS(0, 6, 20, DF_W) DADDS(1, 6, 21, DF_W) DADDS(2, 7, 20, DF_W) DADDS(3, 7, 21, DF_W)

					SHUFV(6, 5, 4, 18) SHUFV(7, 5, 4, 19)
					DOTPS(6, 6, 12, DF_H) DOTPS(7, 7, 13, DF_H)
					LU1Q(4, 0, GP2) LU1QX(5, GP2, GP3)
					DADDS(0, 6, 20, DF_W) DADDS(1, 6, 21, DF_W) DADDS(2, 7, 20, DF_W) DADDS(3, 7, 21, DF_W)

					SHUFV(6, 5, 4, 18) SHUFV(7, 5, 4, 19)
					DOTPS(6, 6, 14, DF_H) DOTPS(7, 7, 15, DF_H)
					LU1QX(4, GP2, GP4)
					DADDS(0, 6, 20, DF_W) DADDS(1, 6, 21, DF_W) DADDS(2, 7, 20, DF_W) DADDS(3, 7, 21, DF_W)

					SHUFV(6, 4, 4, 18) SHUFV(7, 4, 4, 19)
					DOTPS(6, 6, 16, DF_H) DOTPS(7, 7, 17, DF_H)
					DADDS(0, 6, 20, DF_W) DADDS(1, 6, 21, DF_W) DADDS(2, 7, 20, DF_W) DADDS(3, 7, 21, DF_W)

					V_CVTS(0, 0) V_CVTS(1, 1) V_CVTS(2, 2) V_CVTS(3, 3)
					V_FMUL(0, 0, 27) V_FMUL(1, 1, 28) V_FMUL(2, 2, 29) V_FMUL(3, 3, 30)
					V_FMAX(0, 0, 22) V_FMAX(1, 1, 22) V_FMAX(2, 2, 22) V_FMAX(3, 3, 22)
					V_FMIN(0, 0, 23) V_FMIN(1, 1, 23) V_FMIN(2, 2, 23) V_FMIN(3, 3, 23)
					V_CVTFS(0, 0) V_CVTFS(1, 1) V_CVTFS(2, 2) V_CVTFS(3, 3)
					V_CVTS(0, 0) V_CVTS(1, 1) V_CVTS(2, 2) V_CVTS(3, 3)
					V_FMUL(0, 0, 24) V_FMUL(1, 1, 24) V_FMUL(2, 2, 24) V_FMUL(3, 3, 24)
					V_CVTFS(0, 0) V_CVTFS(1, 1) V_CVTFS(2, 2) V_CVTFS(3, 3)
					SHUFV(4, 1, 0, 25) SHUFV(5, 3, 2, 25) SHUFV(6, 5, 4, 26) SU1Q(6, 0, GP6)
					: : "r"(p0), "r"(p1), "r"(p2), "r"(rc1), "r"(rc2), "r"(pbf), "r"(po) : "memory");
			}
		}
	}
	free(heap);
}

/* 1x1 depthwise (stride 1, no pad) with fitted stage 2 and anc==1: 2 pixels interleaved per step, w/bfp/flp hoisted per group */
static void dw1x1_fit_anc(const struct mx2dw *d, const uint8_t *x, int H, int W, int ps, uint8_t *q, int qps)
{
	int oc = d->oc, ng = d->ng, qstride = qps ? qps : oc;
	long npx = (long)H * W;
	float av[4] __attribute__((aligned(16))) = { d->amul, d->amul, d->amul, d->amul };

	if (!dw_selp[1]) {
		static const int perm[16] = { 0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15 };
		uint8_t sel[16];

		for (int k = 0; k < 16; k++)
			sel[perm[k]] = (uint8_t)(k < 8 ? 2 * k : 2 * (k - 8) + 1);
		memcpy(dw_selp, sel, 16);
	}
	{
		register const void *a0 __asm__("$8") = dw_rlo;
		register const void *a1 __asm__("$9") = dw_rhi;
		register const void *a2 __asm__("$10") = dw_mev;
		register const void *a3 __asm__("$11") = dw_mod;
		register const void *a4 __asm__("$12") = rq_cf;
		register const void *a5 __asm__("$13") = av;
		register const void *a6 __asm__("$14") = rq_sel;
		register const void *a7 __asm__("$15") = dw_selp;

		__asm__ volatile(
			LU1Q(18, 0, GP0) LU1Q(19, 0, GP1) LU1Q(20, 0, GP2) LU1Q(21, 0, GP3)
			LU1Q(22, 0, GP4) LU1Q(23, 16, GP4) LU1Q(24, 0, GP5)
			LU1Q(25, 0, GP6) LU1Q(26, 0, GP7)
			: : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(a4), "r"(a5), "r"(a6), "r"(a7),
			    "m"(av), "m"(dw_selp) : "memory");
	}
	for (int g = 0; g < ng; g++) {
		{
			register const int8_t *pw __asm__("$8") = d->wi + (long)g * 32;
			register const int32_t *pb __asm__("$9") = d->bfp + 16 * g;
			register const float *pf __asm__("$10") = d->flp + 16 * g;

			__asm__ volatile(
				LU1Q(8, 0, GP0) LU1Q(9, 16, GP0)
				LU1Q(12, 0, GP1) LU1Q(13, 16, GP1) LU1Q(14, 32, GP1) LU1Q(15, 48, GP1)
				LU1Q(27, 0, GP2) LU1Q(28, 16, GP2) LU1Q(29, 32, GP2) LU1Q(30, 48, GP2)
				: : "r"(pw), "r"(pb), "r"(pf) : "memory");
		}
		long p = 0;

		for (; p + 2 <= npx; p += 2) {
			register const uint8_t *x0 __asm__("$8") = x + p * ps + 16 * g;
			register const uint8_t *x1 __asm__("$9") = x0 + ps;
			register uint8_t *o0 __asm__("$10") = q + p * qstride + 16 * g;
			register uint8_t *o1 __asm__("$11") = o0 + qstride;

			__asm__ volatile(
				LU1Q(10, 0, GP0) LU1Q(11, 0, GP1)
				XORIB(10, 10, 0x80) XORIB(11, 11, 0x80)
				SHUFV(16, 10, 10, 18) SHUFV(17, 10, 10, 19)
				DOTPS(16, 16, 8, DF_H) DOTPS(17, 17, 9, DF_H)
				SHUFV(10, 11, 11, 18) SHUFV(11, 11, 11, 19)
				DOTPS(10, 10, 8, DF_H) DOTPS(11, 11, 9, DF_H)
				DOTPS(0, 16, 20, DF_W) DOTPS(1, 16, 21, DF_W) DOTPS(2, 17, 20, DF_W) DOTPS(3, 17, 21, DF_W)
				DOTPS(4, 10, 20, DF_W) DOTPS(5, 10, 21, DF_W) DOTPS(6, 11, 20, DF_W) DOTPS(7, 11, 21, DF_W)
				ADD(0, 0, 12, DF_W) ADD(1, 1, 13, DF_W) ADD(2, 2, 14, DF_W) ADD(3, 3, 15, DF_W)
				ADD(4, 4, 12, DF_W) ADD(5, 5, 13, DF_W) ADD(6, 6, 14, DF_W) ADD(7, 7, 15, DF_W)
				V_CVTS(0, 0) V_CVTS(4, 4) V_CVTS(1, 1) V_CVTS(5, 5)
				V_CVTS(2, 2) V_CVTS(6, 6) V_CVTS(3, 3) V_CVTS(7, 7)
				V_FMUL(0, 0, 27) V_FMUL(4, 4, 27) V_FMUL(1, 1, 28) V_FMUL(5, 5, 28)
				V_FMUL(2, 2, 29) V_FMUL(6, 6, 29) V_FMUL(3, 3, 30) V_FMUL(7, 7, 30)
				V_FMAX(0, 0, 22) V_FMAX(4, 4, 22) V_FMAX(1, 1, 22) V_FMAX(5, 5, 22)
				V_FMAX(2, 2, 22) V_FMAX(6, 6, 22) V_FMAX(3, 3, 22) V_FMAX(7, 7, 22)
				V_FMIN(0, 0, 23) V_FMIN(4, 4, 23) V_FMIN(1, 1, 23) V_FMIN(5, 5, 23)
				V_FMIN(2, 2, 23) V_FMIN(6, 6, 23) V_FMIN(3, 3, 23) V_FMIN(7, 7, 23)
				V_CVTFS(0, 0) V_CVTFS(4, 4) V_CVTFS(1, 1) V_CVTFS(5, 5)
				V_CVTFS(2, 2) V_CVTFS(6, 6) V_CVTFS(3, 3) V_CVTFS(7, 7)
				V_CVTS(0, 0) V_CVTS(4, 4) V_CVTS(1, 1) V_CVTS(5, 5)
				V_CVTS(2, 2) V_CVTS(6, 6) V_CVTS(3, 3) V_CVTS(7, 7)
				V_FMUL(0, 0, 24) V_FMUL(4, 4, 24) V_FMUL(1, 1, 24) V_FMUL(5, 5, 24)
				V_FMUL(2, 2, 24) V_FMUL(6, 6, 24) V_FMUL(3, 3, 24) V_FMUL(7, 7, 24)
				V_CVTFS(0, 0) V_CVTFS(4, 4) V_CVTFS(1, 1) V_CVTFS(5, 5)
				V_CVTFS(2, 2) V_CVTFS(6, 6) V_CVTFS(3, 3) V_CVTFS(7, 7)
				SHUFV(10, 1, 0, 25) SHUFV(11, 3, 2, 25) SHUFV(16, 11, 10, 26) SU1Q(16, 0, GP2)
				SHUFV(10, 5, 4, 25) SHUFV(11, 7, 6, 25) SHUFV(17, 11, 10, 26) SU1Q(17, 0, GP3)
				: : "r"(x0), "r"(x1), "r"(o0), "r"(o1) : "memory");
		}
		if (p < npx) {
			register const uint8_t *x0 __asm__("$8") = x + p * ps + 16 * g;
			register uint8_t *o0 __asm__("$10") = q + p * qstride + 16 * g;

			__asm__ volatile(
				LU1Q(10, 0, GP0) XORIB(10, 10, 0x80)
				SHUFV(16, 10, 10, 18) SHUFV(17, 10, 10, 19)
				DOTPS(16, 16, 8, DF_H) DOTPS(17, 17, 9, DF_H)
				DOTPS(0, 16, 20, DF_W) DOTPS(1, 16, 21, DF_W) DOTPS(2, 17, 20, DF_W) DOTPS(3, 17, 21, DF_W)
				ADD(0, 0, 12, DF_W) ADD(1, 1, 13, DF_W) ADD(2, 2, 14, DF_W) ADD(3, 3, 15, DF_W)
				V_CVTS(0, 0) V_CVTS(1, 1) V_CVTS(2, 2) V_CVTS(3, 3)
				V_FMUL(0, 0, 27) V_FMUL(1, 1, 28) V_FMUL(2, 2, 29) V_FMUL(3, 3, 30)
				V_FMAX(0, 0, 22) V_FMAX(1, 1, 22) V_FMAX(2, 2, 22) V_FMAX(3, 3, 22)
				V_FMIN(0, 0, 23) V_FMIN(1, 1, 23) V_FMIN(2, 2, 23) V_FMIN(3, 3, 23)
				V_CVTFS(0, 0) V_CVTFS(1, 1) V_CVTFS(2, 2) V_CVTFS(3, 3)
				V_CVTS(0, 0) V_CVTS(1, 1) V_CVTS(2, 2) V_CVTS(3, 3)
				V_FMUL(0, 0, 24) V_FMUL(1, 1, 24) V_FMUL(2, 2, 24) V_FMUL(3, 3, 24)
				V_CVTFS(0, 0) V_CVTFS(1, 1) V_CVTFS(2, 2) V_CVTFS(3, 3)
				SHUFV(10, 1, 0, 25) SHUFV(11, 3, 2, 25) SHUFV(16, 11, 10, 26) SU1Q(16, 0, GP2)
				: : "r"(x0), "r"(o0) : "memory");
		}
	}
}

/* 3x3 depthwise with modular DADDS.h + qs_fit: 3-row L1 ring buffer (raw u8, no xor80), shared ojzdl_dw_row_dadds_qs_mxu2 */
static void dw_fill_row_raw(uint8_t *dst, const uint8_t *x, int H, int W, int oc, int ps, int iy, int pad_l, int pad_r, uint8_t padb)
{
	size_t rw = (size_t)(W + pad_l + pad_r) * (size_t)oc;

	if (iy < 0 || iy >= H) {
		memset(dst, padb, rw);
		return;
	}
	if (pad_l > 0)
		memset(dst, padb, (size_t)pad_l * (size_t)oc);
	if (pad_r > 0)
		memset(dst + (size_t)(pad_l + W) * (size_t)oc, padb, (size_t)pad_r * (size_t)oc);
	uint8_t *mid = dst + (size_t)pad_l * (size_t)oc;

	if (ps == oc) {
		memcpy(mid, x + (size_t)iy * (size_t)W * (size_t)oc, (size_t)W * (size_t)oc);
	} else {
		const uint8_t *src = x + (size_t)iy * (size_t)W * (size_t)ps;

		for (int ix = 0; ix < W; ix++)
			memcpy(mid + (size_t)ix * (size_t)oc, src + (size_t)ix * (size_t)ps, (size_t)oc);
	}
}

static void dw3x3_dadds_qs(const struct mx2dw *d, int stride, int pad, int pad_x, int padval,
			   const uint8_t *x, int H, int W, int ps, uint8_t *q, int qps)
{
	int oc = d->oc, qstride = qps ? qps : oc;
	int OH = (H + 2 * pad + pad_x - 3) / stride + 1;
	int OW = (W + 2 * pad + pad_x - 3) / stride + 1;
	int pad_l = pad;
	int max_ix = (OW - 1) * stride + 2 - pad;
	int pad_r = max_ix >= W ? max_ix - (W - 1) : 0;
	size_t rs = ((size_t)(W + pad_l + pad_r) * (size_t)oc + 15) & ~(size_t)15;
	uint8_t padb = (uint8_t)padval;
	uint8_t sbuf[16384] __attribute__((aligned(16)));
	uint8_t *heap = 3 * rs <= sizeof(sbuf) ? NULL : malloc(3 * rs + 16);
	uint8_t *ring = heap ? (uint8_t *)(((uintptr_t)heap + 15) & ~(uintptr_t)15) : sbuf;
	int slot_iy[3] = { -0x40000000, -0x40000000, -0x40000000 };

	for (int oy = 0; oy < OH; oy++) {
		int y0 = oy * stride - pad;
		const uint8_t *rp[3];

		for (int ky = 0; ky < 3; ky++) {
			int iy = y0 + ky;
			int s = (iy + pad) % 3;

			if (slot_iy[s] != iy) {
				dw_fill_row_raw(ring + (size_t)s * rs, x, H, W, oc, ps, iy, pad_l, pad_r, padb);
				slot_iy[s] = iy;
			}
			rp[ky] = ring + (size_t)s * rs;
		}
		ojzdl_dw_row_dadds_qs_mxu2(rp[0], rp[1], rp[2], OW, oc, stride, d->wi, d->mid16, d->qbfp_mid, d->qflp,
					   d->qs_lo, d->qs_hi, q + (size_t)oy * (size_t)OW * (size_t)qstride, (size_t)qstride);
	}
	free(heap);
}

/* 3x3 depthwise with fitted QSUM: 3-row L1 ring buffer, hoisted weights & rcp, exact V_TRUNC path */
static void dw3x3_qs_fit(const struct mx2dw *d, int stride, int pad, int pad_x, int padval,
			 const uint8_t *x, int H, int W, int ps, uint8_t *q, int qps)
{
	int oc = d->oc, ng = d->ng, lo = d->qs_lo, qstride = qps ? qps : oc;
	int OH = (H + 2 * pad + pad_x - 3) / stride + 1;
	int OW = (W + 2 * pad + pad_x - 3) / stride + 1;
	int pad_l = pad;
	int max_ix = (OW - 1) * stride + 2 - pad;
	int pad_r = max_ix >= W ? max_ix - (W - 1) : 0;
	size_t rs = (size_t)(W + pad_l + pad_r) * (size_t)oc;
	uint8_t padb = (uint8_t)((uint8_t)padval ^ 0x80);
	uint8_t sbuf[16384] __attribute__((aligned(16)));
	uint8_t *heap = 3 * rs <= sizeof(sbuf) ? NULL : malloc(3 * rs + 16);
	uint8_t *ring = heap ? (uint8_t *)(((uintptr_t)heap + 15) & ~(uintptr_t)15) : sbuf;
	int slot_iy[3] = { -0x40000000, -0x40000000, -0x40000000 };
	float flh[8] __attribute__((aligned(16))) = { (float)lo, (float)lo, (float)lo, (float)lo,
						      (float)d->qs_hi, (float)d->qs_hi, (float)d->qs_hi, (float)d->qs_hi };

	if (!dw_selp[1]) {
		static const int perm[16] = { 0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15 };
		uint8_t sel[16];

		for (int k = 0; k < 16; k++)
			sel[perm[k]] = (uint8_t)(k < 8 ? 2 * k : 2 * (k - 8) + 1);
		memcpy(dw_selp, sel, 16);
	}
	{
		register const void *a0 __asm__("$8") = dw_rlo;
		register const void *a1 __asm__("$9") = dw_rhi;
		register const void *a2 __asm__("$10") = dw_mev;
		register const void *a3 __asm__("$11") = dw_mod;
		register const void *a4 __asm__("$12") = flh;
		register const void *a5 __asm__("$13") = rq_sel;
		register const void *a6 __asm__("$14") = dw_selp;

		__asm__ volatile(
			LU1Q(18, 0, GP0) LU1Q(19, 0, GP1) LU1Q(20, 0, GP2) LU1Q(21, 0, GP3)
			LI(22, 0, DF_W) LU1Q(24, 0, GP4) LU1Q(23, 16, GP4)
			LU1Q(25, 0, GP5) LU1Q(26, 0, GP6)
			: : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(a4), "r"(a5), "r"(a6),
			    "m"(flh), "m"(dw_selp) : "memory");
	}
	for (int oy = 0; oy < OH; oy++) {
		int y0 = oy * stride - pad;
		const uint8_t *rp[3];

		for (int ky = 0; ky < 3; ky++) {
			int iy = y0 + ky;
			int s = (iy + pad) % 3;

			if (slot_iy[s] != iy) {
				dw_fill_row(ring + (size_t)s * rs, x, H, W, oc, ps, iy, pad_l, pad_r, padb);
				slot_iy[s] = iy;
			}
			rp[ky] = ring + (size_t)s * rs;
		}
		for (int g = 0; g < ng; g++) {
			{
				register const int8_t *pw __asm__("$8") = d->wi + (long)g * 5 * 32;
				register const float *pf __asm__("$9") = d->qflp + 16 * g;

				__asm__ volatile(
					LU1Q(8, 0, GP0) LU1Q(9, 16, GP0) LU1Q(10, 32, GP0) LU1Q(11, 48, GP0)
					LU1Q(12, 64, GP0) LU1Q(13, 80, GP0) LU1Q(14, 96, GP0) LU1Q(15, 112, GP0)
					LU1Q(16, 128, GP0) LU1Q(17, 144, GP0)
					LU1Q(27, 0, GP1) LU1Q(28, 16, GP1) LU1Q(29, 32, GP1) LU1Q(30, 48, GP1)
					: : "r"(pw), "r"(pf) : "memory");
			}
			size_t c1 = (size_t)oc, c2 = 2 * (size_t)oc;
			const int32_t *bf = d->qbfp + 16 * g;
			uint8_t *qo = q + (size_t)oy * (size_t)OW * (size_t)qstride + 16 * g;

			for (int ox = 0; ox < OW; ox++) {
				size_t xoff = (size_t)ox * (size_t)stride * (size_t)oc + 16 * g;
				register const uint8_t *p0 __asm__("$8") = rp[0] + xoff;
				register const uint8_t *p1 __asm__("$9") = rp[1] + xoff;
				register const uint8_t *p2 __asm__("$10") = rp[2] + xoff;
				register size_t rc1 __asm__("$11") = c1;
				register size_t rc2 __asm__("$12") = c2;
				register const int32_t *pbf __asm__("$13") = bf;
				register uint8_t *po __asm__("$14") = qo + (size_t)ox * (size_t)qstride;

				if (lo == 0)
					__asm__ volatile(
						LU1Q(4, 0, GP0) LU1QX(5, GP0, GP3)
						SHUFV(6, 5, 4, 18) SHUFV(7, 5, 4, 19)
						DOTPS(6, 6, 8, DF_H) DOTPS(7, 7, 9, DF_H)
						LU1QX(4, GP0, GP4) LU1Q(5, 0, GP1)
						DOTPS(0, 6, 20, DF_W) DOTPS(1, 6, 21, DF_W) DOTPS(2, 7, 20, DF_W) DOTPS(3, 7, 21, DF_W)
						SHUFV(6, 5, 4, 18) SHUFV(7, 5, 4, 19)
						DOTPS(6, 6, 10, DF_H) DOTPS(7, 7, 11, DF_H)
						LU1QX(4, GP1, GP3) LU1QX(5, GP1, GP4)
						DADDS(0, 6, 20, DF_W) DADDS(1, 6, 21, DF_W) DADDS(2, 7, 20, DF_W) DADDS(3, 7, 21, DF_W)
						SHUFV(6, 5, 4, 18) SHUFV(7, 5, 4, 19)
						DOTPS(6, 6, 12, DF_H) DOTPS(7, 7, 13, DF_H)
						LU1Q(4, 0, GP2) LU1QX(5, GP2, GP3)
						DADDS(0, 6, 20, DF_W) DADDS(1, 6, 21, DF_W) DADDS(2, 7, 20, DF_W) DADDS(3, 7, 21, DF_W)
						SHUFV(6, 5, 4, 18) SHUFV(7, 5, 4, 19)
						DOTPS(6, 6, 14, DF_H) DOTPS(7, 7, 15, DF_H)
						LU1QX(4, GP2, GP4)
						DADDS(0, 6, 20, DF_W) DADDS(1, 6, 21, DF_W) DADDS(2, 7, 20, DF_W) DADDS(3, 7, 21, DF_W)
						SHUFV(6, 4, 4, 18) SHUFV(7, 4, 4, 19)
						DOTPS(6, 6, 16, DF_H) DOTPS(7, 7, 17, DF_H)
						DADDS(0, 6, 20, DF_W) DADDS(1, 6, 21, DF_W) DADDS(2, 7, 20, DF_W) DADDS(3, 7, 21, DF_W)
						LU1Q(4, 0, GP5) LU1Q(5, 16, GP5) LU1Q(6, 32, GP5) LU1Q(7, 48, GP5)
						ADD(0, 0, 0, DF_W) ADD(1, 1, 1, DF_W) ADD(2, 2, 2, DF_W) ADD(3, 3, 3, DF_W)
						ADD(0, 0, 0, DF_W) ADD(1, 1, 1, DF_W) ADD(2, 2, 2, DF_W) ADD(3, 3, 3, DF_W)
						ADD(0, 0, 4, DF_W) ADD(1, 1, 5, DF_W) ADD(2, 2, 6, DF_W) ADD(3, 3, 7, DF_W)
						MAXS(0, 0, 22, DF_W) MAXS(1, 1, 22, DF_W) MAXS(2, 2, 22, DF_W) MAXS(3, 3, 22, DF_W)
						V_CVTS(0, 0) V_CVTS(1, 1) V_CVTS(2, 2) V_CVTS(3, 3)
						V_FMUL(0, 0, 27) V_FMUL(1, 1, 28) V_FMUL(2, 2, 29) V_FMUL(3, 3, 30)
						V_FMIN(0, 0, 23) V_FMIN(1, 1, 23) V_FMIN(2, 2, 23) V_FMIN(3, 3, 23)
						V_TRUNC(0, 0) V_TRUNC(1, 1) V_TRUNC(2, 2) V_TRUNC(3, 3)
						SHUFV(4, 1, 0, 25) SHUFV(5, 3, 2, 25) SHUFV(6, 5, 4, 26) SU1Q(6, 0, GP6)
						: : "r"(p0), "r"(p1), "r"(p2), "r"(rc1), "r"(rc2), "r"(pbf), "r"(po) : "memory");
				else
					__asm__ volatile(
						LU1Q(4, 0, GP0) LU1QX(5, GP0, GP3)
						SHUFV(6, 5, 4, 18) SHUFV(7, 5, 4, 19)
						DOTPS(6, 6, 8, DF_H) DOTPS(7, 7, 9, DF_H)
						LU1QX(4, GP0, GP4) LU1Q(5, 0, GP1)
						DOTPS(0, 6, 20, DF_W) DOTPS(1, 6, 21, DF_W) DOTPS(2, 7, 20, DF_W) DOTPS(3, 7, 21, DF_W)
						SHUFV(6, 5, 4, 18) SHUFV(7, 5, 4, 19)
						DOTPS(6, 6, 10, DF_H) DOTPS(7, 7, 11, DF_H)
						LU1QX(4, GP1, GP3) LU1QX(5, GP1, GP4)
						DADDS(0, 6, 20, DF_W) DADDS(1, 6, 21, DF_W) DADDS(2, 7, 20, DF_W) DADDS(3, 7, 21, DF_W)
						SHUFV(6, 5, 4, 18) SHUFV(7, 5, 4, 19)
						DOTPS(6, 6, 12, DF_H) DOTPS(7, 7, 13, DF_H)
						LU1Q(4, 0, GP2) LU1QX(5, GP2, GP3)
						DADDS(0, 6, 20, DF_W) DADDS(1, 6, 21, DF_W) DADDS(2, 7, 20, DF_W) DADDS(3, 7, 21, DF_W)
						SHUFV(6, 5, 4, 18) SHUFV(7, 5, 4, 19)
						DOTPS(6, 6, 14, DF_H) DOTPS(7, 7, 15, DF_H)
						LU1QX(4, GP2, GP4)
						DADDS(0, 6, 20, DF_W) DADDS(1, 6, 21, DF_W) DADDS(2, 7, 20, DF_W) DADDS(3, 7, 21, DF_W)
						SHUFV(6, 4, 4, 18) SHUFV(7, 4, 4, 19)
						DOTPS(6, 6, 16, DF_H) DOTPS(7, 7, 17, DF_H)
						DADDS(0, 6, 20, DF_W) DADDS(1, 6, 21, DF_W) DADDS(2, 7, 20, DF_W) DADDS(3, 7, 21, DF_W)
						LU1Q(4, 0, GP5) LU1Q(5, 16, GP5) LU1Q(6, 32, GP5) LU1Q(7, 48, GP5)
						ADD(0, 0, 0, DF_W) ADD(1, 1, 1, DF_W) ADD(2, 2, 2, DF_W) ADD(3, 3, 3, DF_W)
						ADD(0, 0, 0, DF_W) ADD(1, 1, 1, DF_W) ADD(2, 2, 2, DF_W) ADD(3, 3, 3, DF_W)
						ADD(0, 0, 4, DF_W) ADD(1, 1, 5, DF_W) ADD(2, 2, 6, DF_W) ADD(3, 3, 7, DF_W)
						MAXS(0, 0, 22, DF_W) MAXS(1, 1, 22, DF_W) MAXS(2, 2, 22, DF_W) MAXS(3, 3, 22, DF_W)
						V_CVTS(0, 0) V_CVTS(1, 1) V_CVTS(2, 2) V_CVTS(3, 3)
						V_FMUL(0, 0, 27) V_FMUL(1, 1, 28) V_FMUL(2, 2, 29) V_FMUL(3, 3, 30)
						V_FMAX(0, 0, 24) V_FMAX(1, 1, 24) V_FMAX(2, 2, 24) V_FMAX(3, 3, 24)
						V_FMIN(0, 0, 23) V_FMIN(1, 1, 23) V_FMIN(2, 2, 23) V_FMIN(3, 3, 23)
						V_TRUNC(0, 0) V_TRUNC(1, 1) V_TRUNC(2, 2) V_TRUNC(3, 3)
						SHUFV(4, 1, 0, 25) SHUFV(5, 3, 2, 25) SHUFV(6, 5, 4, 26) SU1Q(6, 0, GP6)
						: : "r"(p0), "r"(p1), "r"(p2), "r"(rc1), "r"(rc2), "r"(pbf), "r"(po) : "memory");
			}
		}
	}
	free(heap);
}

/* 1x1 depthwise (stride 1, no pad) with fitted QSUM: 2 pixels interleaved per step */
static void dw1x1_qs_fit(const struct mx2dw *d, const uint8_t *x, int H, int W, int ps, uint8_t *q, int qps)
{
	int oc = d->oc, ng = d->ng, lo = d->qs_lo, qstride = qps ? qps : oc;
	long npx = (long)H * W;
	float flh[8] __attribute__((aligned(16))) = { (float)lo, (float)lo, (float)lo, (float)lo,
						      (float)d->qs_hi, (float)d->qs_hi, (float)d->qs_hi, (float)d->qs_hi };

	if (!dw_selp[1]) {
		static const int perm[16] = { 0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15 };
		uint8_t sel[16];

		for (int k = 0; k < 16; k++)
			sel[perm[k]] = (uint8_t)(k < 8 ? 2 * k : 2 * (k - 8) + 1);
		memcpy(dw_selp, sel, 16);
	}
	{
		register const void *a0 __asm__("$8") = dw_rlo;
		register const void *a1 __asm__("$9") = dw_rhi;
		register const void *a2 __asm__("$10") = dw_mev;
		register const void *a3 __asm__("$11") = dw_mod;
		register const void *a4 __asm__("$12") = flh;
		register const void *a5 __asm__("$13") = rq_sel;
		register const void *a6 __asm__("$14") = dw_selp;

		__asm__ volatile(
			LU1Q(18, 0, GP0) LU1Q(19, 0, GP1) LU1Q(20, 0, GP2) LU1Q(21, 0, GP3)
			LI(22, 0, DF_W) LU1Q(24, 0, GP4) LU1Q(23, 16, GP4)
			LU1Q(25, 0, GP5) LU1Q(26, 0, GP6)
			: : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(a4), "r"(a5), "r"(a6),
			    "m"(flh), "m"(dw_selp) : "memory");
	}
	for (int g = 0; g < ng; g++) {
		{
			register const int8_t *pw __asm__("$8") = d->wi + (long)g * 32;
			register const int32_t *pb __asm__("$9") = d->qbfp + 16 * g;
			register const float *pf __asm__("$10") = d->qflp + 16 * g;

			__asm__ volatile(
				LU1Q(8, 0, GP0) LU1Q(9, 16, GP0)
				LU1Q(12, 0, GP1) LU1Q(13, 16, GP1) LU1Q(14, 32, GP1) LU1Q(15, 48, GP1)
				LU1Q(27, 0, GP2) LU1Q(28, 16, GP2) LU1Q(29, 32, GP2) LU1Q(30, 48, GP2)
				: : "r"(pw), "r"(pb), "r"(pf) : "memory");
		}
		long p = 0;

		for (; p + 2 <= npx; p += 2) {
			register const uint8_t *x0 __asm__("$8") = x + p * ps + 16 * g;
			register const uint8_t *x1 __asm__("$9") = x0 + ps;
			register uint8_t *o0 __asm__("$10") = q + p * qstride + 16 * g;
			register uint8_t *o1 __asm__("$11") = o0 + qstride;

			if (lo == 0)
				__asm__ volatile(
					LU1Q(10, 0, GP0) LU1Q(11, 0, GP1)
					XORIB(10, 10, 0x80) XORIB(11, 11, 0x80)
					SHUFV(16, 10, 10, 18) SHUFV(17, 10, 10, 19)
					DOTPS(16, 16, 8, DF_H) DOTPS(17, 17, 9, DF_H)
					SHUFV(10, 11, 11, 18) SHUFV(11, 11, 11, 19)
					DOTPS(10, 10, 8, DF_H) DOTPS(11, 11, 9, DF_H)
					DOTPS(0, 16, 20, DF_W) DOTPS(1, 16, 21, DF_W) DOTPS(2, 17, 20, DF_W) DOTPS(3, 17, 21, DF_W)
					DOTPS(4, 10, 20, DF_W) DOTPS(5, 10, 21, DF_W) DOTPS(6, 11, 20, DF_W) DOTPS(7, 11, 21, DF_W)
					ADD(0, 0, 0, DF_W) ADD(4, 4, 4, DF_W) ADD(1, 1, 1, DF_W) ADD(5, 5, 5, DF_W)
					ADD(2, 2, 2, DF_W) ADD(6, 6, 6, DF_W) ADD(3, 3, 3, DF_W) ADD(7, 7, 7, DF_W)
					ADD(0, 0, 0, DF_W) ADD(4, 4, 4, DF_W) ADD(1, 1, 1, DF_W) ADD(5, 5, 5, DF_W)
					ADD(2, 2, 2, DF_W) ADD(6, 6, 6, DF_W) ADD(3, 3, 3, DF_W) ADD(7, 7, 7, DF_W)
					ADD(0, 0, 12, DF_W) ADD(4, 4, 12, DF_W) ADD(1, 1, 13, DF_W) ADD(5, 5, 13, DF_W)
					ADD(2, 2, 14, DF_W) ADD(6, 6, 14, DF_W) ADD(3, 3, 15, DF_W) ADD(7, 7, 15, DF_W)
					MAXS(0, 0, 22, DF_W) MAXS(4, 4, 22, DF_W) MAXS(1, 1, 22, DF_W) MAXS(5, 5, 22, DF_W)
					MAXS(2, 2, 22, DF_W) MAXS(6, 6, 22, DF_W) MAXS(3, 3, 22, DF_W) MAXS(7, 7, 22, DF_W)
					V_CVTS(0, 0) V_CVTS(4, 4) V_CVTS(1, 1) V_CVTS(5, 5)
					V_CVTS(2, 2) V_CVTS(6, 6) V_CVTS(3, 3) V_CVTS(7, 7)
					V_FMUL(0, 0, 27) V_FMUL(4, 4, 27) V_FMUL(1, 1, 28) V_FMUL(5, 5, 28)
					V_FMUL(2, 2, 29) V_FMUL(6, 6, 29) V_FMUL(3, 3, 30) V_FMUL(7, 7, 30)
					V_FMIN(0, 0, 23) V_FMIN(4, 4, 23) V_FMIN(1, 1, 23) V_FMIN(5, 5, 23)
					V_FMIN(2, 2, 23) V_FMIN(6, 6, 23) V_FMIN(3, 3, 23) V_FMIN(7, 7, 23)
					V_TRUNC(0, 0) V_TRUNC(4, 4) V_TRUNC(1, 1) V_TRUNC(5, 5)
					V_TRUNC(2, 2) V_TRUNC(6, 6) V_TRUNC(3, 3) V_TRUNC(7, 7)
					SHUFV(10, 1, 0, 25) SHUFV(11, 3, 2, 25) SHUFV(16, 11, 10, 26) SU1Q(16, 0, GP2)
					SHUFV(10, 5, 4, 25) SHUFV(11, 7, 6, 25) SHUFV(17, 11, 10, 26) SU1Q(17, 0, GP3)
					: : "r"(x0), "r"(x1), "r"(o0), "r"(o1) : "memory");
			else
				__asm__ volatile(
					LU1Q(10, 0, GP0) LU1Q(11, 0, GP1)
					XORIB(10, 10, 0x80) XORIB(11, 11, 0x80)
					SHUFV(16, 10, 10, 18) SHUFV(17, 10, 10, 19)
					DOTPS(16, 16, 8, DF_H) DOTPS(17, 17, 9, DF_H)
					SHUFV(10, 11, 11, 18) SHUFV(11, 11, 11, 19)
					DOTPS(10, 10, 8, DF_H) DOTPS(11, 11, 9, DF_H)
					DOTPS(0, 16, 20, DF_W) DOTPS(1, 16, 21, DF_W) DOTPS(2, 17, 20, DF_W) DOTPS(3, 17, 21, DF_W)
					DOTPS(4, 10, 20, DF_W) DOTPS(5, 10, 21, DF_W) DOTPS(6, 11, 20, DF_W) DOTPS(7, 11, 21, DF_W)
					ADD(0, 0, 0, DF_W) ADD(4, 4, 4, DF_W) ADD(1, 1, 1, DF_W) ADD(5, 5, 5, DF_W)
					ADD(2, 2, 2, DF_W) ADD(6, 6, 6, DF_W) ADD(3, 3, 3, DF_W) ADD(7, 7, 7, DF_W)
					ADD(0, 0, 0, DF_W) ADD(4, 4, 4, DF_W) ADD(1, 1, 1, DF_W) ADD(5, 5, 5, DF_W)
					ADD(2, 2, 2, DF_W) ADD(6, 6, 6, DF_W) ADD(3, 3, 3, DF_W) ADD(7, 7, 7, DF_W)
					ADD(0, 0, 12, DF_W) ADD(4, 4, 12, DF_W) ADD(1, 1, 13, DF_W) ADD(5, 5, 13, DF_W)
					ADD(2, 2, 14, DF_W) ADD(6, 6, 14, DF_W) ADD(3, 3, 15, DF_W) ADD(7, 7, 15, DF_W)
					MAXS(0, 0, 22, DF_W) MAXS(4, 4, 22, DF_W) MAXS(1, 1, 22, DF_W) MAXS(5, 5, 22, DF_W)
					MAXS(2, 2, 22, DF_W) MAXS(6, 6, 22, DF_W) MAXS(3, 3, 22, DF_W) MAXS(7, 7, 22, DF_W)
					V_CVTS(0, 0) V_CVTS(4, 4) V_CVTS(1, 1) V_CVTS(5, 5)
					V_CVTS(2, 2) V_CVTS(6, 6) V_CVTS(3, 3) V_CVTS(7, 7)
					V_FMUL(0, 0, 27) V_FMUL(4, 4, 27) V_FMUL(1, 1, 28) V_FMUL(5, 5, 28)
					V_FMUL(2, 2, 29) V_FMUL(6, 6, 29) V_FMUL(3, 3, 30) V_FMUL(7, 7, 30)
					V_FMAX(0, 0, 24) V_FMAX(4, 4, 24) V_FMAX(1, 1, 24) V_FMAX(5, 5, 24)
					V_FMAX(2, 2, 24) V_FMAX(6, 6, 24) V_FMAX(3, 3, 24) V_FMAX(7, 7, 24)
					V_FMIN(0, 0, 23) V_FMIN(4, 4, 23) V_FMIN(1, 1, 23) V_FMIN(5, 5, 23)
					V_FMIN(2, 2, 23) V_FMIN(6, 6, 23) V_FMIN(3, 3, 23) V_FMIN(7, 7, 23)
					V_TRUNC(0, 0) V_TRUNC(4, 4) V_TRUNC(1, 1) V_TRUNC(5, 5)
					V_TRUNC(2, 2) V_TRUNC(6, 6) V_TRUNC(3, 3) V_TRUNC(7, 7)
					SHUFV(10, 1, 0, 25) SHUFV(11, 3, 2, 25) SHUFV(16, 11, 10, 26) SU1Q(16, 0, GP2)
					SHUFV(10, 5, 4, 25) SHUFV(11, 7, 6, 25) SHUFV(17, 11, 10, 26) SU1Q(17, 0, GP3)
					: : "r"(x0), "r"(x1), "r"(o0), "r"(o1) : "memory");
		}
		if (p < npx) {
			register const uint8_t *x0 __asm__("$8") = x + p * ps + 16 * g;
			register uint8_t *o0 __asm__("$10") = q + p * qstride + 16 * g;

			if (lo == 0)
				__asm__ volatile(
					LU1Q(10, 0, GP0) XORIB(10, 10, 0x80)
					SHUFV(16, 10, 10, 18) SHUFV(17, 10, 10, 19)
					DOTPS(16, 16, 8, DF_H) DOTPS(17, 17, 9, DF_H)
					DOTPS(0, 16, 20, DF_W) DOTPS(1, 16, 21, DF_W) DOTPS(2, 17, 20, DF_W) DOTPS(3, 17, 21, DF_W)
					ADD(0, 0, 0, DF_W) ADD(1, 1, 1, DF_W) ADD(2, 2, 2, DF_W) ADD(3, 3, 3, DF_W)
					ADD(0, 0, 0, DF_W) ADD(1, 1, 1, DF_W) ADD(2, 2, 2, DF_W) ADD(3, 3, 3, DF_W)
					ADD(0, 0, 12, DF_W) ADD(1, 1, 13, DF_W) ADD(2, 2, 14, DF_W) ADD(3, 3, 15, DF_W)
					MAXS(0, 0, 22, DF_W) MAXS(1, 1, 22, DF_W) MAXS(2, 2, 22, DF_W) MAXS(3, 3, 22, DF_W)
					V_CVTS(0, 0) V_CVTS(1, 1) V_CVTS(2, 2) V_CVTS(3, 3)
					V_FMUL(0, 0, 27) V_FMUL(1, 1, 28) V_FMUL(2, 2, 29) V_FMUL(3, 3, 30)
					V_FMIN(0, 0, 23) V_FMIN(1, 1, 23) V_FMIN(2, 2, 23) V_FMIN(3, 3, 23)
					V_TRUNC(0, 0) V_TRUNC(1, 1) V_TRUNC(2, 2) V_TRUNC(3, 3)
					SHUFV(10, 1, 0, 25) SHUFV(11, 3, 2, 25) SHUFV(16, 11, 10, 26) SU1Q(16, 0, GP2)
					: : "r"(x0), "r"(o0) : "memory");
			else
				__asm__ volatile(
					LU1Q(10, 0, GP0) XORIB(10, 10, 0x80)
					SHUFV(16, 10, 10, 18) SHUFV(17, 10, 10, 19)
					DOTPS(16, 16, 8, DF_H) DOTPS(17, 17, 9, DF_H)
					DOTPS(0, 16, 20, DF_W) DOTPS(1, 16, 21, DF_W) DOTPS(2, 17, 20, DF_W) DOTPS(3, 17, 21, DF_W)
					ADD(0, 0, 0, DF_W) ADD(1, 1, 1, DF_W) ADD(2, 2, 2, DF_W) ADD(3, 3, 3, DF_W)
					ADD(0, 0, 0, DF_W) ADD(1, 1, 1, DF_W) ADD(2, 2, 2, DF_W) ADD(3, 3, 3, DF_W)
					ADD(0, 0, 12, DF_W) ADD(1, 1, 13, DF_W) ADD(2, 2, 14, DF_W) ADD(3, 3, 15, DF_W)
					MAXS(0, 0, 22, DF_W) MAXS(1, 1, 22, DF_W) MAXS(2, 2, 22, DF_W) MAXS(3, 3, 22, DF_W)
					V_CVTS(0, 0) V_CVTS(1, 1) V_CVTS(2, 2) V_CVTS(3, 3)
					V_FMUL(0, 0, 27) V_FMUL(1, 1, 28) V_FMUL(2, 2, 29) V_FMUL(3, 3, 30)
					V_FMAX(0, 0, 24) V_FMAX(1, 1, 24) V_FMAX(2, 2, 24) V_FMAX(3, 3, 24)
					V_FMIN(0, 0, 23) V_FMIN(1, 1, 23) V_FMIN(2, 2, 23) V_FMIN(3, 3, 23)
					V_TRUNC(0, 0) V_TRUNC(1, 1) V_TRUNC(2, 2) V_TRUNC(3, 3)
					SHUFV(10, 1, 0, 25) SHUFV(11, 3, 2, 25) SHUFV(16, 11, 10, 26) SU1Q(16, 0, GP2)
					: : "r"(x0), "r"(o0) : "memory");
		}
	}
}
#endif

void mx2_dw_lut(const struct mx2dw *d, int stride, int pad, int pad_x, int padval, const uint8_t *x, int H, int W, int ps, const uint8_t *lut,
		uint8_t *q, int qps)
{
	int kh = d->kh, kw = d->kw, oc = d->oc, taps = kh * kw, np = d->np, ng = d->ng, qstride = qps ? qps : oc;
	int OH = (H + 2 * pad + pad_x - kh) / stride + 1;
	int OW = (W + 2 * pad + pad_x - kw) / stride + 1;
	uint8_t padb[16] __attribute__((aligned(16)));
#if CONV_HAVE_MXU2
	static const int perm[16] = { 0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15 };
	int32_t t[16] __attribute__((aligned(16)));
	const uint8_t *tp[64];
#else
	int32_t acc[2048];
#endif

	(void)np, (void)ng, (void)taps;
	memset(padb, padval, sizeof(padb));
#if CONV_HAVE_MXU2
	int aligned = qps > 0 || ((uintptr_t)q & 15) == 0;
	int fit = !d->qsum && d->amul != 0.0f && oc % 16 == 0 && aligned;

	if (kh == 3 && kw == 3 && d->dadds_ok && (stride == 1 || stride == 2) && aligned &&
	    ((pad == 0 && pad_x == 0) || (padval >= d->x_lo && padval <= d->x_hi)) && use_dadds()) {
		dw3x3_dadds_qs(d, stride, pad, pad_x, padval, x, H, W, ps, q, qps);
		return;
	}
	if (kh == 3 && kw == 3 && d->qsum && d->qs_fit && oc % 16 == 0 && aligned) {
		dw3x3_qs_fit(d, stride, pad, pad_x, padval, x, H, W, ps, q, qps);
		return;
	}
	if (kh == 1 && kw == 1 && stride == 1 && pad == 0 && pad_x == 0 && d->qsum && d->qs_fit && oc % 16 == 0 && aligned) {
		dw1x1_qs_fit(d, x, H, W, ps, q, qps);
		return;
	}
	if (kh == 3 && kw == 3 && fit && d->anc) {
		dw3x3_fit_anc(d, stride, pad, pad_x, padval, x, H, W, ps, q, qps);
		return;
	}
	if (kh == 1 && kw == 1 && stride == 1 && pad == 0 && pad_x == 0 && fit && d->anc) {
		dw1x1_fit_anc(d, x, H, W, ps, q, qps);
		return;
	}

	/* the vector constants live in registers the loops below never touch: loaded once */
	if (d->qsum)
		qs_begin();
	else
		rq_begin();
	dw_begin();
	if (fit)
		dw_begin_fit(d->amul);
#endif
	for (int oy = 0; oy < OH; oy++)
		for (int ox = 0; ox < OW; ox++) {
			uint8_t *o = q + ((long)oy * OW + ox) * qstride;
#if CONV_HAVE_MXU2
			for (int ky = 0; ky < kh; ky++)
				for (int kx = 0; kx < kw; kx++) {
					int iy = oy * stride + ky - pad, ix = ox * stride + kx - pad;

					tp[ky * kw + kx] = iy < 0 || iy >= H || ix < 0 || ix >= W ? NULL : x + ((long)iy * W + ix) * ps;
				}
			for (int g = 0; g < ng; g++) {
				dw_zero();
				for (int p = 0; p < np; p++) {
					const uint8_t *a = tp[2 * p] ? tp[2 * p] + 16 * g : padb;
					const uint8_t *b = 2 * p + 1 < taps ? (tp[2 * p + 1] ? tp[2 * p + 1] + 16 * g : padb) : padb;

					dw_pair(a, b, d->wi + ((long)g * np + p) * 32);
				}
				if (d->qsum) {		/* lut is the post table here (or NULL) */
					dw_finish_qs(d->bfp + 16 * g, d->flp + 16 * g, d->tp + 16 * g, t);
					for (int k = 0; k < 16; k++)
						o[16 * g + perm[k]] = lut ? lut[t[k]] : (uint8_t)t[k];
				} else if (fit) {
					dw_finish_fit(d->bfp + 16 * g, d->flp + 16 * g, o + 16 * g, d->anc);
				} else {
					dw_finish(d->bfp + 16 * g, d->flp + 16 * g, t);
					for (int k = 0; k < 16; k++)
						o[16 * g + perm[k]] = lut[t[k] + 1];
				}
			}
#else
			memset(acc, 0, sizeof(int32_t) * (size_t)oc);
			for (int ky = 0; ky < kh; ky++)
				for (int kx = 0; kx < kw; kx++) {
					int iy = oy * stride + ky - pad, ix = ox * stride + kx - pad;
					const int8_t *wr = d->w + ((long)ky * kw + kx) * oc;

					for (int c = 0; c < oc; c++)
						acc[c] += wr[c] * (iy < 0 || iy >= H || ix < 0 || ix >= W ? padval : x[((long)iy * W + ix) * ps + c]);
				}
			if (d->qsum) {
#if !CONV_HAVE_MXU2
				if (d->qs_fit) {
					for (int c = 0; c < oc; c++)
						o[c] = (uint8_t)qs_fit_one(acc[c], (int32_t)((uint32_t)d->b0[c] + 128u * (uint32_t)d->t0[c]),
									   d->fl0[c], d->qs_lo, d->qs_hi);
					continue;
				}
#endif
				for (int c = 0; c < oc; c++) {
					int v = qs_one((int32_t)(4u * (uint32_t)acc[c] + (uint32_t)d->b0[c]), 1.0f / (float)d->t0[c], d->t0[c]);

					o[c] = lut ? lut[v] : (uint8_t)v;
				}
			} else {
				rq_row(acc, d->b0, d->fl0, lut, o, oc);
			}
#endif
		}
}

/* ------------------------------------------------------------------------------------------------
 * average pool: bytes zero-extended to halfwords (SHUFV against zero), summed, + n / 2, >> log2(n) (n <= 16: the sum is at most 4080),
 * narrowed back with SHUFV. Tail path: v0 / v1 = the sums of channels 0..7 / 8..15, v2 = a tap, v3 / v4 = its halfwords,
 * v5 = 0, v6 = n / 2, v7 / v8 = the zero-extension controls, v9 = the narrowing control.
 * The paired path (C % 32 == 0) runs two pixels x two 16-byte chunks as four chains in v10..v29
 * (per chain: sums lo / hi, tap, its halfwords), same instruction sequence per chunk. */
#if CONV_HAVE_MXU2
static const uint8_t ap_sel[3][16] __attribute__((aligned(16))) = {
	{ 0, 1, 2, 1, 4, 1, 6, 1, 8, 1, 10, 1, 12, 1, 14, 1 },		/* halfwords of bytes 0..7 (cat[2i] = t[i]; byte 1 of cat is zero) */
	{ 16, 1, 18, 1, 20, 1, 22, 1, 24, 1, 26, 1, 28, 1, 30, 1 },	/* bytes 8..15 */
	{ 0, 4, 8, 12, 16, 20, 24, 28, 1, 5, 9, 13, 17, 21, 25, 29 },	/* low bytes of the halfwords of t, then of s */
};
#endif

int mx2_avgpool(const uint8_t *x, int H, int W, int C, int kh, int kw, int stride, uint8_t *y)
{
#if CONV_HAVE_MXU2
	int n = kh * kw, sh = n == 1 ? 0 : n == 2 ? 1 : n == 4 ? 2 : n == 8 ? 3 : n == 16 ? 4 : -1;
	int OH = (H - kh) / stride + 1, OW = (W - kw) / stride + 1;
	register const void *c0 __asm__("$8") = ap_sel[0];
	register const void *c1 __asm__("$9") = ap_sel[1];
	register const void *c2 __asm__("$10") = ap_sel[2];

	if (sh < 0 || C % 16 || C > 4096 || H < kh || W < kw || stride < 1 || ((uintptr_t)x & 15) || ((uintptr_t)y & 15))
		return -1;
	__asm__ volatile(LU1Q(7, 0, GP0) LU1Q(8, 0, GP1) LU1Q(9, 0, GP2) LI(5, 0, DF_H) : : "r"(c0), "r"(c1), "r"(c2) : "memory");
	{
		int16_t half[8] __attribute__((aligned(16)));
		register const void *hp __asm__("$8") = half;

		for (int i = 0; i < 8; i++)
			half[i] = (int16_t)(n / 2);
		__asm__ volatile(LU1Q(6, 0, GP0) : : "r"(hp), "m"(half) : "memory");
	}
	for (int oy = 0; oy < OH; oy++) {
		int ox = 0;

		if (C % 32 == 0)
			for (; ox + 2 <= OW; ox += 2) {	/* 2 px x 2 chunks: four independent sum chains hide the load and shuffle latency */
				const uint8_t *xb = x + ((long)oy * stride * W + (long)ox * stride) * C;
				uint8_t *yo = y + ((long)oy * OW + ox) * C;

				for (int c = 0; c < C; c += 32) {
					__asm__ volatile(ADD(10, 6, 5, DF_H) ADD(11, 6, 5, DF_H) ADD(15, 6, 5, DF_H) ADD(16, 6, 5, DF_H)
					                 ADD(20, 6, 5, DF_H) ADD(21, 6, 5, DF_H) ADD(25, 6, 5, DF_H) ADD(26, 6, 5, DF_H) ::: "memory");
					for (int ky = 0; ky < kh; ky++)
						for (int kx = 0; kx < kw; kx++) {
							register const uint8_t *p0 __asm__("$8") = xb + ((long)ky * W + (long)kx) * C + c;
							register const uint8_t *p1 __asm__("$9") = p0 + (long)stride * C;
							register const uint8_t *p2 __asm__("$10") = p0 + 16;
							register const uint8_t *p3 __asm__("$11") = p1 + 16;

							__asm__ volatile(LU1Q(12, 0, GP0) LU1Q(17, 0, GP1) LU1Q(22, 0, GP2) LU1Q(27, 0, GP3)
							                 SHUFV(13, 5, 12, 7) SHUFV(18, 5, 17, 7) SHUFV(23, 5, 22, 7) SHUFV(28, 5, 27, 7)
							                 SHUFV(14, 5, 12, 8) SHUFV(19, 5, 17, 8) SHUFV(24, 5, 22, 8) SHUFV(29, 5, 27, 8)
							                 ADD(10, 10, 13, DF_H) ADD(15, 15, 18, DF_H) ADD(20, 20, 23, DF_H) ADD(25, 25, 28, DF_H)
							                 ADD(11, 11, 14, DF_H) ADD(16, 16, 19, DF_H) ADD(21, 21, 24, DF_H) ADD(26, 26, 29, DF_H)
							                 : : "r"(p0), "r"(p1), "r"(p2), "r"(p3) : "memory");
						}
					if (sh)
						__asm__ volatile(SRAI(10, 10, 1, DF_H) SRAI(11, 11, 1, DF_H) SRAI(15, 15, 1, DF_H) SRAI(16, 16, 1, DF_H)
						                 SRAI(20, 20, 1, DF_H) SRAI(21, 21, 1, DF_H) SRAI(25, 25, 1, DF_H) SRAI(26, 26, 1, DF_H) ::: "memory");
					if (sh > 1)
						__asm__ volatile(SRAI(10, 10, 1, DF_H) SRAI(11, 11, 1, DF_H) SRAI(15, 15, 1, DF_H) SRAI(16, 16, 1, DF_H)
						                 SRAI(20, 20, 1, DF_H) SRAI(21, 21, 1, DF_H) SRAI(25, 25, 1, DF_H) SRAI(26, 26, 1, DF_H) ::: "memory");
					if (sh > 2)
						__asm__ volatile(SRAI(10, 10, 1, DF_H) SRAI(11, 11, 1, DF_H) SRAI(15, 15, 1, DF_H) SRAI(16, 16, 1, DF_H)
						                 SRAI(20, 20, 1, DF_H) SRAI(21, 21, 1, DF_H) SRAI(25, 25, 1, DF_H) SRAI(26, 26, 1, DF_H) ::: "memory");
					if (sh > 3)
						__asm__ volatile(SRAI(10, 10, 1, DF_H) SRAI(11, 11, 1, DF_H) SRAI(15, 15, 1, DF_H) SRAI(16, 16, 1, DF_H)
						                 SRAI(20, 20, 1, DF_H) SRAI(21, 21, 1, DF_H) SRAI(25, 25, 1, DF_H) SRAI(26, 26, 1, DF_H) ::: "memory");
					{
						register uint8_t *q0 __asm__("$8") = yo + c;
						register uint8_t *q1 __asm__("$9") = q0 + C;
						register uint8_t *q2 __asm__("$10") = q0 + 16;
						register uint8_t *q3 __asm__("$11") = q1 + 16;

						__asm__ volatile(SHUFV(12, 11, 10, 9) SHUFV(17, 16, 15, 9) SHUFV(22, 21, 20, 9) SHUFV(27, 26, 25, 9)
						                 SU1Q(12, 0, GP0) SU1Q(17, 0, GP1) SU1Q(22, 0, GP2) SU1Q(27, 0, GP3)
						                 : : "r"(q0), "r"(q1), "r"(q2), "r"(q3) : "memory");
					}
				}
			}
		for (; ox < OW; ox++) {
			uint8_t *yo = y + ((long)oy * OW + ox) * C;

			for (int c = 0; c < C; c += 16) {
				register const uint8_t *p __asm__("$8");
				register uint8_t *q __asm__("$9") = yo + c;

				__asm__ volatile(ADD(0, 6, 5, DF_H) ADD(1, 6, 5, DF_H) ::: "memory");	/* the sums start at n / 2 */
				for (int ky = 0; ky < kh; ky++)
					for (int kx = 0; kx < kw; kx++) {
						p = x + (((long)oy * stride + ky) * W + (long)ox * stride + kx) * C + c;
						__asm__ volatile(LU1Q(2, 0, GP0) SHUFV(3, 5, 2, 7) SHUFV(4, 5, 2, 8) ADD(0, 0, 3, DF_H) ADD(1, 1, 4, DF_H) : : "r"(p) : "memory");
					}
				if (sh)
					__asm__ volatile(SRAI(0, 0, 1, DF_H) SRAI(1, 1, 1, DF_H) ::: "memory");
				if (sh > 1)
					__asm__ volatile(SRAI(0, 0, 1, DF_H) SRAI(1, 1, 1, DF_H) ::: "memory");
				if (sh > 2)
					__asm__ volatile(SRAI(0, 0, 1, DF_H) SRAI(1, 1, 1, DF_H) ::: "memory");
				if (sh > 3)
					__asm__ volatile(SRAI(0, 0, 1, DF_H) SRAI(1, 1, 1, DF_H) ::: "memory");
				__asm__ volatile(SHUFV(2, 1, 0, 9) SU1Q(2, 0, GP1) : : "r"(q) : "memory");
			}
		}
	}
	return 0;
#else
	(void)x, (void)H, (void)W, (void)C, (void)kh, (void)kw, (void)stride, (void)y;
	return -1;
#endif
}

#if CONV_HAVE_MXU2
/* 5x5 stride 1 pad 2 max pool, separable like nna_maxpool5: a column max into rowmax, then a row
 * max. Clamped taps duplicate the edge pixel, so the max over them is the max over the clamped
 * window. One 16-byte chunk per vector op; the MAXS tree is three levels deep.
 * MAXS.b compares bytes signed, so the column pass XORs every input byte with 0x80 (a monotone
 * map of the unsigned range onto the signed one) and stores the biased rowmax; the row pass
 * unbiases the final result. */
int mx2_maxpool5(const uint8_t *x, int H, int W, int C, uint8_t *rowmax, uint8_t *y)
{
	int nch = C / 16;

	if (C % 16 || H < 1 || W < 1 || ((uintptr_t)x & 15) || ((uintptr_t)y & 15) || !rowmax)
		return -1;
	for (int yy = 0; yy < H; yy++)
		for (int xx = 0; xx < W; xx++) {
			uint8_t *o = rowmax + ((long)yy * W + xx) * C;
			const uint8_t *xr = x + (long)yy * W * C;

			for (int k = 0; k < nch; k++) {
				register const uint8_t *s0 __asm__("$8") = xr + (long)(xx - 2 < 0 ? 0 : xx - 2) * C + k * 16;
				register const uint8_t *s1 __asm__("$9") = xr + (long)(xx - 1 < 0 ? 0 : xx - 1) * C + k * 16;
				register const uint8_t *s2 __asm__("$10") = xr + (long)xx * C + k * 16;
				register const uint8_t *s3 __asm__("$11") = xr + (long)(xx + 1 >= W ? W - 1 : xx + 1) * C + k * 16;
				register const uint8_t *s4 __asm__("$12") = xr + (long)(xx + 2 >= W ? W - 1 : xx + 2) * C + k * 16;
				register uint8_t *q __asm__("$13") = o + k * 16;

				__asm__ volatile(LU1Q(0, 0, GP0) LU1Q(1, 0, GP1) LU1Q(2, 0, GP2) LU1Q(3, 0, GP3) LU1Q(4, 0, GP4)
				                 XORIB(0, 0, 0x80) XORIB(1, 1, 0x80) XORIB(2, 2, 0x80) XORIB(3, 3, 0x80) XORIB(4, 4, 0x80)
				                 MAXS(0, 0, 1, DF_B) MAXS(2, 2, 3, DF_B) MAXS(0, 0, 2, DF_B) MAXS(0, 0, 4, DF_B)
				                 SU1Q(0, 0, GP5)
				                 : : "r"(s0), "r"(s1), "r"(s2), "r"(s3), "r"(s4), "r"(q) : "memory");
			}
		}
	for (int yy = 0; yy < H; yy++)
		for (int xx = 0; xx < W; xx++) {
			uint8_t *o = y + ((long)yy * W + xx) * C;

			for (int k = 0; k < nch; k++) {
				register const uint8_t *s0 __asm__("$8") = rowmax + (long)(yy - 2 < 0 ? 0 : yy - 2) * W * C + (long)xx * C + k * 16;
				register const uint8_t *s1 __asm__("$9") = rowmax + (long)(yy - 1 < 0 ? 0 : yy - 1) * W * C + (long)xx * C + k * 16;
				register const uint8_t *s2 __asm__("$10") = rowmax + (long)yy * W * C + (long)xx * C + k * 16;
				register const uint8_t *s3 __asm__("$11") = rowmax + (long)(yy + 1 >= H ? H - 1 : yy + 1) * W * C + (long)xx * C + k * 16;
				register const uint8_t *s4 __asm__("$12") = rowmax + (long)(yy + 2 >= H ? H - 1 : yy + 2) * W * C + (long)xx * C + k * 16;
				register uint8_t *q __asm__("$13") = o + k * 16;

				__asm__ volatile(LU1Q(0, 0, GP0) LU1Q(1, 0, GP1) LU1Q(2, 0, GP2) LU1Q(3, 0, GP3) LU1Q(4, 0, GP4)
				                 MAXS(0, 0, 1, DF_B) MAXS(2, 2, 3, DF_B) MAXS(0, 0, 2, DF_B) MAXS(0, 0, 4, DF_B)
				                 XORIB(0, 0, 0x80)
				                 SU1Q(0, 0, GP5)
				                 : : "r"(s0), "r"(s1), "r"(s2), "r"(s3), "r"(s4), "r"(q) : "memory");
			}
		}
	return 0;
}
#else
int mx2_maxpool5(const uint8_t *x, int H, int W, int C, uint8_t *rowmax, uint8_t *y)
{
	(void)x, (void)H, (void)W, (void)C, (void)rowmax, (void)y;
	return -1;
}
#endif

#if CONV_HAVE_MXU2
/* 4 px x 16 oc outputs-in-lanes 1x1 kernel for small ic (ic % 16 == 0, oc % 16 == 0, anc == 1):
 * reads raw u8 inputs (no xor80_v), zero-extends to int16 in registers, accumulates exact int32 in output order,
 * and fuses raw rq->B + rq->Fl + anc==1 stage 2 directly in registers. */
#define PWI_PAIR(k, woff, OP) \
	LU1Q(8, (woff), GP4) LU1Q(9, (woff) + 16, GP4) LU1Q(10, (woff) + 32, GP4) LU1Q(11, (woff) + 48, GP4) \
	REPI(28, 4, k, DF_W) REPI(29, 5, k, DF_W) \
	OP(12, 8, 28, DF_W) OP(13, 9, 28, DF_W) OP(14, 10, 28, DF_W) OP(15, 11, 28, DF_W) \
	REPI(28, 6, k, DF_W) \
	OP(16, 8, 29, DF_W) OP(17, 9, 29, DF_W) OP(18, 10, 29, DF_W) OP(19, 11, 29, DF_W) \
	REPI(29, 7, k, DF_W) \
	OP(20, 8, 28, DF_W) OP(21, 9, 28, DF_W) OP(22, 10, 28, DF_W) OP(23, 11, 28, DF_W) \
	OP(24, 8, 29, DF_W) OP(25, 9, 29, DF_W) OP(26, 10, 29, DF_W) OP(27, 11, 29, DF_W)

#define PWI_CHUNK(OP0) \
	LU1Q(0, 0, GP0) LU1Q(1, 0, GP1) LU1Q(2, 0, GP2) LU1Q(3, 0, GP3) \
	SHUFV(4, 30, 0, 31) SHUFV(5, 30, 1, 31) SHUFV(6, 30, 2, 31) SHUFV(7, 30, 3, 31) \
	PWI_PAIR(0,   0, OP0) \
	PWI_PAIR(1,  64, DADDS) \
	PWI_PAIR(2, 128, DADDS) \
	PWI_PAIR(3, 192, DADDS) \
	LU1Q(11, 0, GP5) \
	SHUFV(4, 30, 0, 11) SHUFV(5, 30, 1, 11) SHUFV(6, 30, 2, 11) SHUFV(7, 30, 3, 11) \
	PWI_PAIR(0, 256, DADDS) \
	PWI_PAIR(1, 320, DADDS) \
	PWI_PAIR(2, 384, DADDS) \
	PWI_PAIR(3, 448, DADDS)

static void mx2_pw_i16_fit(const struct mx2conv *c, int oc, int ic, const uint8_t *x, long npx, const struct mx2rq *rq, uint8_t *q, int qps)
{
	int qstride = qps ? qps : oc;

	(void)qstride;
	float av[4] __attribute__((aligned(16))) = { rq->amul, rq->amul, rq->amul, rq->amul };

	{
		register const void *ap0 __asm__("$8") = ap_sel[0];

		__asm__ volatile(LI(30, 0, DF_H) LU1Q(31, 0, GP0) : : "r"(ap0), "m"(ap_sel) : "memory");
	}
	for (int og = 0; og < oc; og += 16) {
		const int16_t *wog = c->wi16 + (size_t)(og / 16) * (size_t)(ic / 2) * 32;
		const int32_t *Bog = rq->B + og;
		const float *Fog = rq->Fl + og;

		for (long px = 0; px < npx; px += 4) {
			const uint8_t *xb = x + px * (long)ic;
			{
				register const uint8_t *x0 __asm__("$8") = xb;
				register const uint8_t *x1 __asm__("$9") = xb + ic;
				register const uint8_t *x2 __asm__("$10") = xb + 2 * ic;
				register const uint8_t *x3 __asm__("$11") = xb + 3 * ic;
				register const int16_t *wp __asm__("$12") = wog;
				register const void *ap1 __asm__("$13") = ap_sel[1];

				__asm__ volatile(PWI_CHUNK(DOTPS)
						 : : "r"(x0), "r"(x1), "r"(x2), "r"(x3), "r"(wp), "r"(ap1), "m"(ap_sel) : "memory");
			}
			for (int c0 = 16; c0 < ic; c0 += 16) {
				register const uint8_t *x0 __asm__("$8") = xb + c0;
				register const uint8_t *x1 __asm__("$9") = x0 + ic;
				register const uint8_t *x2 __asm__("$10") = x0 + 2 * ic;
				register const uint8_t *x3 __asm__("$11") = x0 + 3 * ic;
				register const int16_t *wp __asm__("$12") = wog + (size_t)c0 * 16;
				register const void *ap1 __asm__("$13") = ap_sel[1];

				__asm__ volatile(PWI_CHUNK(DADDS)
						 : : "r"(x0), "r"(x1), "r"(x2), "r"(x3), "r"(wp), "r"(ap1), "m"(ap_sel) : "memory");
			}
			{
				register const int32_t *pb __asm__("$8") = Bog;
				register const float *pf __asm__("$9") = Fog;

				__asm__ volatile(
					LU1Q(0, 0, GP0) LU1Q(1, 16, GP0) LU1Q(2, 32, GP0) LU1Q(3, 48, GP0)
					LU1Q(4, 0, GP1) LU1Q(5, 16, GP1) LU1Q(6, 32, GP1) LU1Q(7, 48, GP1)
					: : "r"(pb), "r"(pf) : "memory");
			}
			{
				register const void *pcf __asm__("$8") = rq_cf;
				register const void *pav __asm__("$9") = av;
				register const void *psel __asm__("$10") = rq_sel;
				register uint8_t *q0 __asm__("$11") = q + px * (long)qstride + og;
				register uint8_t *q1 __asm__("$12") = q0 + qstride;
				register uint8_t *q2 __asm__("$13") = q1 + qstride;
				register uint8_t *q3 __asm__("$14") = q2 + qstride;

				__asm__ volatile(
					LU1Q(8, 0, GP0) LU1Q(9, 16, GP0) LU1Q(10, 0, GP1)
					LU1Q(11, 0, GP2) LU1Q(28, 16, GP2)
					ADD(12, 12, 0, DF_W) ADD(16, 16, 0, DF_W) ADD(20, 20, 0, DF_W) ADD(24, 24, 0, DF_W)
					ADD(13, 13, 1, DF_W) ADD(17, 17, 1, DF_W) ADD(21, 21, 1, DF_W) ADD(25, 25, 1, DF_W)
					ADD(14, 14, 2, DF_W) ADD(18, 18, 2, DF_W) ADD(22, 22, 2, DF_W) ADD(26, 26, 2, DF_W)
					ADD(15, 15, 3, DF_W) ADD(19, 19, 3, DF_W) ADD(23, 23, 3, DF_W) ADD(27, 27, 3, DF_W)
					V_CVTS(12, 12) V_CVTS(16, 16) V_CVTS(20, 20) V_CVTS(24, 24)
					V_CVTS(13, 13) V_CVTS(17, 17) V_CVTS(21, 21) V_CVTS(25, 25)
					V_CVTS(14, 14) V_CVTS(18, 18) V_CVTS(22, 22) V_CVTS(26, 26)
					V_CVTS(15, 15) V_CVTS(19, 19) V_CVTS(23, 23) V_CVTS(27, 27)
					V_FMUL(12, 12, 4) V_FMUL(16, 16, 4) V_FMUL(20, 20, 4) V_FMUL(24, 24, 4)
					V_FMUL(13, 13, 5) V_FMUL(17, 17, 5) V_FMUL(21, 21, 5) V_FMUL(25, 25, 5)
					V_FMUL(14, 14, 6) V_FMUL(18, 18, 6) V_FMUL(22, 22, 6) V_FMUL(26, 26, 6)
					V_FMUL(15, 15, 7) V_FMUL(19, 19, 7) V_FMUL(23, 23, 7) V_FMUL(27, 27, 7)
					V_FMAX(12, 12, 8) V_FMAX(16, 16, 8) V_FMAX(20, 20, 8) V_FMAX(24, 24, 8)
					V_FMAX(13, 13, 8) V_FMAX(17, 17, 8) V_FMAX(21, 21, 8) V_FMAX(25, 25, 8)
					V_FMAX(14, 14, 8) V_FMAX(18, 18, 8) V_FMAX(22, 22, 8) V_FMAX(26, 26, 8)
					V_FMAX(15, 15, 8) V_FMAX(19, 19, 8) V_FMAX(23, 23, 8) V_FMAX(27, 27, 8)
					V_FMIN(12, 12, 9) V_FMIN(16, 16, 9) V_FMIN(20, 20, 9) V_FMIN(24, 24, 9)
					V_FMIN(13, 13, 9) V_FMIN(17, 17, 9) V_FMIN(21, 21, 9) V_FMIN(25, 25, 9)
					V_FMIN(14, 14, 9) V_FMIN(18, 18, 9) V_FMIN(22, 22, 9) V_FMIN(26, 26, 9)
					V_FMIN(15, 15, 9) V_FMIN(19, 19, 9) V_FMIN(23, 23, 9) V_FMIN(27, 27, 9)
					V_CVTFS(12, 12) V_CVTFS(16, 16) V_CVTFS(20, 20) V_CVTFS(24, 24)
					V_CVTFS(13, 13) V_CVTFS(17, 17) V_CVTFS(21, 21) V_CVTFS(25, 25)
					V_CVTFS(14, 14) V_CVTFS(18, 18) V_CVTFS(22, 22) V_CVTFS(26, 26)
					V_CVTFS(15, 15) V_CVTFS(19, 19) V_CVTFS(23, 23) V_CVTFS(27, 27)
					V_CVTS(12, 12) V_CVTS(16, 16) V_CVTS(20, 20) V_CVTS(24, 24)
					V_CVTS(13, 13) V_CVTS(17, 17) V_CVTS(21, 21) V_CVTS(25, 25)
					V_CVTS(14, 14) V_CVTS(18, 18) V_CVTS(22, 22) V_CVTS(26, 26)
					V_CVTS(15, 15) V_CVTS(19, 19) V_CVTS(23, 23) V_CVTS(27, 27)
					V_FMUL(12, 12, 10) V_FMUL(16, 16, 10) V_FMUL(20, 20, 10) V_FMUL(24, 24, 10)
					V_FMUL(13, 13, 10) V_FMUL(17, 17, 10) V_FMUL(21, 21, 10) V_FMUL(25, 25, 10)
					V_FMUL(14, 14, 10) V_FMUL(18, 18, 10) V_FMUL(22, 22, 10) V_FMUL(26, 26, 10)
					V_FMUL(15, 15, 10) V_FMUL(19, 19, 10) V_FMUL(23, 23, 10) V_FMUL(27, 27, 10)
					V_CVTFS(12, 12) V_CVTFS(16, 16) V_CVTFS(20, 20) V_CVTFS(24, 24)
					V_CVTFS(13, 13) V_CVTFS(17, 17) V_CVTFS(21, 21) V_CVTFS(25, 25)
					V_CVTFS(14, 14) V_CVTFS(18, 18) V_CVTFS(22, 22) V_CVTFS(26, 26)
					V_CVTFS(15, 15) V_CVTFS(19, 19) V_CVTFS(23, 23) V_CVTFS(27, 27)
					SHUFV(0, 13, 12, 11) SHUFV(3, 17, 16, 11) SHUFV(6, 21, 20, 11) SHUFV(12, 25, 24, 11)
					SHUFV(1, 15, 14, 11) SHUFV(4, 19, 18, 11) SHUFV(7, 23, 22, 11) SHUFV(13, 27, 26, 11)
					SHUFV(2,  1,  0, 28) SHUFV(5,  4,  3, 28) SHUFV(8,  7,  6, 28) SHUFV(14, 13, 12, 28)
					SU1Q(2, 0, GP3) SU1Q(5, 0, GP4) SU1Q(8, 0, GP5) SU1Q(14, 0, GP6)
					: : "r"(pcf), "r"(pav), "r"(psel), "r"(q0), "r"(q1), "r"(q2), "r"(q3), "m"(av) : "memory");
			}
		}
	}
}

/* 1x1 act 4 (head): the mx2_pw_i16_fit dot (int16 weights, raw u8 inputs zero-extended, exact
 * int32 sums in v12..v27), then the head requant fused per 4 px x 16 oc block: out = (acc + B) * Fl
 * stored as f32. The last npx % 4 pixels go through scalar C. */
static void mx2_pw_head(const struct mx2conv *c, int oc, int ic, const uint8_t *x, long npx,
			const int32_t *B, const float *Fl, float *out)
{
	{
		register const void *ap0 __asm__("$8") = ap_sel[0];

		__asm__ volatile(LI(30, 0, DF_H) LU1Q(31, 0, GP0) : : "r"(ap0), "m"(ap_sel) : "memory");
	}
	for (int og = 0; og < oc; og += 16) {
		const int16_t *wog = c->wi16 + (size_t)(og / 16) * (size_t)(ic / 2) * 32;
		const int32_t *Bog = B + og;
		const float *Fog = Fl + og;

		for (long px = 0; px + 4 <= npx; px += 4) {
			const uint8_t *xb = x + px * (long)ic;
			{
				register const uint8_t *x0 __asm__("$8") = xb;
				register const uint8_t *x1 __asm__("$9") = xb + ic;
				register const uint8_t *x2 __asm__("$10") = xb + 2 * ic;
				register const uint8_t *x3 __asm__("$11") = xb + 3 * ic;
				register const int16_t *wp __asm__("$12") = wog;
				register const void *ap1 __asm__("$13") = ap_sel[1];

				__asm__ volatile(PWI_CHUNK(DOTPS)
						 : : "r"(x0), "r"(x1), "r"(x2), "r"(x3), "r"(wp), "r"(ap1), "m"(ap_sel) : "memory");
			}
			for (int c0 = 16; c0 < ic; c0 += 16) {
				register const uint8_t *x0 __asm__("$8") = xb + c0;
				register const uint8_t *x1 __asm__("$9") = x0 + ic;
				register const uint8_t *x2 __asm__("$10") = x0 + 2 * ic;
				register const uint8_t *x3 __asm__("$11") = x0 + 3 * ic;
				register const int16_t *wp __asm__("$12") = wog + (size_t)c0 * 16;
				register const void *ap1 __asm__("$13") = ap_sel[1];

				__asm__ volatile(PWI_CHUNK(DADDS)
						 : : "r"(x0), "r"(x1), "r"(x2), "r"(x3), "r"(wp), "r"(ap1), "m"(ap_sel) : "memory");
			}
			{
				register const int32_t *pb __asm__("$8") = Bog;
				register const float *pf __asm__("$9") = Fog;

				__asm__ volatile(LU1Q(0, 0, GP0) LU1Q(1, 16, GP0) LU1Q(2, 32, GP0) LU1Q(3, 48, GP0)
				                 LU1Q(4, 0, GP1) LU1Q(5, 16, GP1) LU1Q(6, 32, GP1) LU1Q(7, 48, GP1)
				                 : : "r"(pb), "r"(pf) : "memory");
			}
			{
				float *q0 = out + px * (long)oc + og;
				register float *o0 __asm__("$8") = q0;
				register float *o1 __asm__("$9") = q0 + oc;
				register float *o2 __asm__("$10") = q0 + 2 * oc;
				register float *o3 __asm__("$11") = q0 + 3 * oc;

				__asm__ volatile(
					ADD(12, 12, 0, DF_W) ADD(16, 16, 0, DF_W) ADD(20, 20, 0, DF_W) ADD(24, 24, 0, DF_W)
					ADD(13, 13, 1, DF_W) ADD(17, 17, 1, DF_W) ADD(21, 21, 1, DF_W) ADD(25, 25, 1, DF_W)
					ADD(14, 14, 2, DF_W) ADD(18, 18, 2, DF_W) ADD(22, 22, 2, DF_W) ADD(26, 26, 2, DF_W)
					ADD(15, 15, 3, DF_W) ADD(19, 19, 3, DF_W) ADD(23, 23, 3, DF_W) ADD(27, 27, 3, DF_W)
					V_CVTS(12, 12) V_CVTS(16, 16) V_CVTS(20, 20) V_CVTS(24, 24)
					V_CVTS(13, 13) V_CVTS(17, 17) V_CVTS(21, 21) V_CVTS(25, 25)
					V_CVTS(14, 14) V_CVTS(18, 18) V_CVTS(22, 22) V_CVTS(26, 26)
					V_CVTS(15, 15) V_CVTS(19, 19) V_CVTS(23, 23) V_CVTS(27, 27)
					V_FMUL(12, 12, 4) V_FMUL(16, 16, 4) V_FMUL(20, 20, 4) V_FMUL(24, 24, 4)
					V_FMUL(13, 13, 5) V_FMUL(17, 17, 5) V_FMUL(21, 21, 5) V_FMUL(25, 25, 5)
					V_FMUL(14, 14, 6) V_FMUL(18, 18, 6) V_FMUL(22, 22, 6) V_FMUL(26, 26, 6)
					V_FMUL(15, 15, 7) V_FMUL(19, 19, 7) V_FMUL(23, 23, 7) V_FMUL(27, 27, 7)
					SU1Q(12, 0, GP0) SU1Q(13, 16, GP0) SU1Q(14, 32, GP0) SU1Q(15, 48, GP0)
					SU1Q(16, 0, GP1) SU1Q(17, 16, GP1) SU1Q(18, 32, GP1) SU1Q(19, 48, GP1)
					SU1Q(20, 0, GP2) SU1Q(21, 16, GP2) SU1Q(22, 32, GP2) SU1Q(23, 48, GP2)
					SU1Q(24, 0, GP3) SU1Q(25, 16, GP3) SU1Q(26, 32, GP3) SU1Q(27, 48, GP3)
					: : "r"(o0), "r"(o1), "r"(o2), "r"(o3) : "memory");
			}
		}
		for (long px = npx & ~3L; px < npx; px++) {
			const uint8_t *xb = x + px * (long)ic;
			float *yo = out + px * (long)oc + og;

			for (int o = 0; o < 16; o++) {
				const int8_t *wr = c->w + (size_t)(og + o) * c->kp;
				int32_t s = 0;

				for (int i = 0; i < ic; i++)
					s += (int32_t)wr[i] * (int)xb[i];
				yo[o] = (float)(s + Bog[o]) * Fog[o];
			}
		}
	}
}

static void mx2_pw_i16_silu(const struct mx2conv *c, int oc, int ic, const uint8_t *x, long npx, const struct mx2rq *rq, uint8_t *q, int qps)
{
	int qstride = qps ? qps : oc;

	(void)qstride;
	int32_t acc16[STRIP * 16] __attribute__((aligned(16)));

	for (long p0 = 0; p0 < npx; p0 += STRIP) {
		int n = npx - p0 < STRIP ? (int)(npx - p0) : STRIP;

		for (int og = 0; og < oc; og += 16) {
			const int16_t *wog = c->wi16 + (size_t)(og / 16) * (size_t)(ic / 2) * 32;

			{
				register const void *ap0 __asm__("$8") = ap_sel[0];

				__asm__ volatile(LI(30, 0, DF_H) LU1Q(31, 0, GP0) : : "r"(ap0), "m"(ap_sel) : "memory");
			}
			for (int j = 0; j < n; j += 4) {
				const uint8_t *xb = x + (p0 + j) * (long)ic;
				{
					register const uint8_t *x0 __asm__("$8") = xb;
					register const uint8_t *x1 __asm__("$9") = xb + ic;
					register const uint8_t *x2 __asm__("$10") = xb + 2 * ic;
					register const uint8_t *x3 __asm__("$11") = xb + 3 * ic;
					register const int16_t *wp __asm__("$12") = wog;
					register const void *ap1 __asm__("$13") = ap_sel[1];

					__asm__ volatile(PWI_CHUNK(DOTPS)
							 : : "r"(x0), "r"(x1), "r"(x2), "r"(x3), "r"(wp), "r"(ap1), "m"(ap_sel) : "memory");
				}
				for (int c0 = 16; c0 < ic; c0 += 16) {
					register const uint8_t *x0 __asm__("$8") = xb + c0;
					register const uint8_t *x1 __asm__("$9") = x0 + ic;
					register const uint8_t *x2 __asm__("$10") = x0 + 2 * ic;
					register const uint8_t *x3 __asm__("$11") = x0 + 3 * ic;
					register const int16_t *wp __asm__("$12") = wog + (size_t)c0 * 16;
					register const void *ap1 __asm__("$13") = ap_sel[1];

					__asm__ volatile(PWI_CHUNK(DADDS)
							 : : "r"(x0), "r"(x1), "r"(x2), "r"(x3), "r"(wp), "r"(ap1), "m"(ap_sel) : "memory");
				}
				{
					register int32_t *a0 __asm__("$8") = acc16 + (long)j * 16;
					register int32_t *a1 __asm__("$9") = a0 + 16;
					register int32_t *a2 __asm__("$10") = a1 + 16;
					register int32_t *a3 __asm__("$11") = a2 + 16;

					__asm__ volatile(
						SU1Q(12, 0, GP0) SU1Q(13, 16, GP0) SU1Q(14, 32, GP0) SU1Q(15, 48, GP0)
						SU1Q(16, 0, GP1) SU1Q(17, 16, GP1) SU1Q(18, 32, GP1) SU1Q(19, 48, GP1)
						SU1Q(20, 0, GP2) SU1Q(21, 16, GP2) SU1Q(22, 32, GP2) SU1Q(23, 48, GP2)
						SU1Q(24, 0, GP3) SU1Q(25, 16, GP3) SU1Q(26, 32, GP3) SU1Q(27, 48, GP3)
						: : "r"(a0), "r"(a1), "r"(a2), "r"(a3) : "memory");
				}
			}
			rq_silu_begin();
			rq_silu16_strip(acc16, n, rq->B + og, rq->Fl + og, rq->silu, q + p0 * qstride + og, qstride);
		}
	}
}

static void mx2_pw_i16_qs(const struct mx2conv *c, int oc, int ic, const uint8_t *x, long npx, const struct mx2qs *qs, uint8_t *q, int qps)
{
	int lo = qs->lo, qstride = qps ? qps : oc;
	float flh[8] __attribute__((aligned(16))) = { (float)lo, (float)lo, (float)lo, (float)lo,
						      (float)qs->hi, (float)qs->hi, (float)qs->hi, (float)qs->hi };

	{
		register const void *ap0 __asm__("$8") = ap_sel[0];

		__asm__ volatile(LI(30, 0, DF_H) LU1Q(31, 0, GP0) : : "r"(ap0), "m"(ap_sel) : "memory");
	}
	for (int og = 0; og < oc; og += 16) {
		const int16_t *wog = c->wi16 + (size_t)(og / 16) * (size_t)(ic / 2) * 32;
		const int32_t *Bog = qs->b128 + og;
		const float *Rog = qs->rcp + og;

		for (long px = 0; px < npx; px += 4) {
			const uint8_t *xb = x + px * (long)ic;
			{
				register const uint8_t *x0 __asm__("$8") = xb;
				register const uint8_t *x1 __asm__("$9") = xb + ic;
				register const uint8_t *x2 __asm__("$10") = xb + 2 * ic;
				register const uint8_t *x3 __asm__("$11") = xb + 3 * ic;
				register const int16_t *wp __asm__("$12") = wog;
				register const void *ap1 __asm__("$13") = ap_sel[1];

				__asm__ volatile(PWI_CHUNK(DOTPS)
						 : : "r"(x0), "r"(x1), "r"(x2), "r"(x3), "r"(wp), "r"(ap1), "m"(ap_sel) : "memory");
			}
			for (int c0 = 16; c0 < ic; c0 += 16) {
				register const uint8_t *x0 __asm__("$8") = xb + c0;
				register const uint8_t *x1 __asm__("$9") = x0 + ic;
				register const uint8_t *x2 __asm__("$10") = x0 + 2 * ic;
				register const uint8_t *x3 __asm__("$11") = x0 + 3 * ic;
				register const int16_t *wp __asm__("$12") = wog + (size_t)c0 * 16;
				register const void *ap1 __asm__("$13") = ap_sel[1];

				__asm__ volatile(PWI_CHUNK(DADDS)
						 : : "r"(x0), "r"(x1), "r"(x2), "r"(x3), "r"(wp), "r"(ap1), "m"(ap_sel) : "memory");
			}
			{
				register const int32_t *pb __asm__("$8") = Bog;
				register const float *pf __asm__("$9") = Rog;
				register const void *pflh __asm__("$10") = flh;
				register const void *psel __asm__("$11") = rq_sel;
				register uint8_t *q0 __asm__("$12") = q + px * (long)qstride + og;
				register uint8_t *q1 __asm__("$13") = q0 + qstride;
				register uint8_t *q2 __asm__("$14") = q1 + qstride;
				register uint8_t *q3 __asm__("$15") = q2 + qstride;

				if (lo == 0)
					__asm__ volatile(
						LU1Q(0, 0, GP0) LU1Q(1, 16, GP0) LU1Q(2, 32, GP0) LU1Q(3, 48, GP0)
						LU1Q(4, 0, GP1) LU1Q(5, 16, GP1) LU1Q(6, 32, GP1) LU1Q(7, 48, GP1)
						LI(8, 0, DF_W) LU1Q(9, 16, GP2)
						LU1Q(11, 0, GP3) LU1Q(28, 16, GP3)
						ADD(12, 12, 12, DF_W) ADD(16, 16, 16, DF_W) ADD(20, 20, 20, DF_W) ADD(24, 24, 24, DF_W)
						ADD(13, 13, 13, DF_W) ADD(17, 17, 17, DF_W) ADD(21, 21, 21, DF_W) ADD(25, 25, 25, DF_W)
						ADD(14, 14, 14, DF_W) ADD(18, 18, 18, DF_W) ADD(22, 22, 22, DF_W) ADD(26, 26, 26, DF_W)
						ADD(15, 15, 15, DF_W) ADD(19, 19, 19, DF_W) ADD(23, 23, 23, DF_W) ADD(27, 27, 27, DF_W)
						ADD(12, 12, 12, DF_W) ADD(16, 16, 16, DF_W) ADD(20, 20, 20, DF_W) ADD(24, 24, 24, DF_W)
						ADD(13, 13, 13, DF_W) ADD(17, 17, 17, DF_W) ADD(21, 21, 21, DF_W) ADD(25, 25, 25, DF_W)
						ADD(14, 14, 14, DF_W) ADD(18, 18, 18, DF_W) ADD(22, 22, 22, DF_W) ADD(26, 26, 26, DF_W)
						ADD(15, 15, 15, DF_W) ADD(19, 19, 19, DF_W) ADD(23, 23, 23, DF_W) ADD(27, 27, 27, DF_W)
						ADD(12, 12, 0, DF_W) ADD(16, 16, 0, DF_W) ADD(20, 20, 0, DF_W) ADD(24, 24, 0, DF_W)
						ADD(13, 13, 1, DF_W) ADD(17, 17, 1, DF_W) ADD(21, 21, 1, DF_W) ADD(25, 25, 1, DF_W)
						ADD(14, 14, 2, DF_W) ADD(18, 18, 2, DF_W) ADD(22, 22, 2, DF_W) ADD(26, 26, 2, DF_W)
						ADD(15, 15, 3, DF_W) ADD(19, 19, 3, DF_W) ADD(23, 23, 3, DF_W) ADD(27, 27, 3, DF_W)
						MAXS(12, 12, 8, DF_W) MAXS(16, 16, 8, DF_W) MAXS(20, 20, 8, DF_W) MAXS(24, 24, 8, DF_W)
						MAXS(13, 13, 8, DF_W) MAXS(17, 17, 8, DF_W) MAXS(21, 21, 8, DF_W) MAXS(25, 25, 8, DF_W)
						MAXS(14, 14, 8, DF_W) MAXS(18, 18, 8, DF_W) MAXS(22, 22, 8, DF_W) MAXS(26, 26, 8, DF_W)
						MAXS(15, 15, 8, DF_W) MAXS(19, 19, 8, DF_W) MAXS(23, 23, 8, DF_W) MAXS(27, 27, 8, DF_W)
						V_CVTS(12, 12) V_CVTS(16, 16) V_CVTS(20, 20) V_CVTS(24, 24)
						V_CVTS(13, 13) V_CVTS(17, 17) V_CVTS(21, 21) V_CVTS(25, 25)
						V_CVTS(14, 14) V_CVTS(18, 18) V_CVTS(22, 22) V_CVTS(26, 26)
						V_CVTS(15, 15) V_CVTS(19, 19) V_CVTS(23, 23) V_CVTS(27, 27)
						V_FMUL(12, 12, 4) V_FMUL(16, 16, 4) V_FMUL(20, 20, 4) V_FMUL(24, 24, 4)
						V_FMUL(13, 13, 5) V_FMUL(17, 17, 5) V_FMUL(21, 21, 5) V_FMUL(25, 25, 5)
						V_FMUL(14, 14, 6) V_FMUL(18, 18, 6) V_FMUL(22, 22, 6) V_FMUL(26, 26, 6)
						V_FMUL(15, 15, 7) V_FMUL(19, 19, 7) V_FMUL(23, 23, 7) V_FMUL(27, 27, 7)
						V_FMIN(12, 12, 9) V_FMIN(16, 16, 9) V_FMIN(20, 20, 9) V_FMIN(24, 24, 9)
						V_FMIN(13, 13, 9) V_FMIN(17, 17, 9) V_FMIN(21, 21, 9) V_FMIN(25, 25, 9)
						V_FMIN(14, 14, 9) V_FMIN(18, 18, 9) V_FMIN(22, 22, 9) V_FMIN(26, 26, 9)
						V_FMIN(15, 15, 9) V_FMIN(19, 19, 9) V_FMIN(23, 23, 9) V_FMIN(27, 27, 9)
						V_TRUNC(12, 12) V_TRUNC(16, 16) V_TRUNC(20, 20) V_TRUNC(24, 24)
						V_TRUNC(13, 13) V_TRUNC(17, 17) V_TRUNC(21, 21) V_TRUNC(25, 25)
						V_TRUNC(14, 14) V_TRUNC(18, 18) V_TRUNC(22, 22) V_TRUNC(26, 26)
						V_TRUNC(15, 15) V_TRUNC(19, 19) V_TRUNC(23, 23) V_TRUNC(27, 27)
						SHUFV(0, 13, 12, 11) SHUFV(3, 17, 16, 11) SHUFV(6, 21, 20, 11) SHUFV(12, 25, 24, 11)
						SHUFV(1, 15, 14, 11) SHUFV(4, 19, 18, 11) SHUFV(7, 23, 22, 11) SHUFV(13, 27, 26, 11)
						SHUFV(2,  1,  0, 28) SHUFV(5,  4,  3, 28) SHUFV(8,  7,  6, 28) SHUFV(14, 13, 12, 28)
						SU1Q(2, 0, GP4) SU1Q(5, 0, GP5) SU1Q(8, 0, GP6) SU1Q(14, 0, GP7)
						: : "r"(pb), "r"(pf), "r"(pflh), "r"(psel), "r"(q0), "r"(q1), "r"(q2), "r"(q3), "m"(flh) : "memory");
				else
					__asm__ volatile(
						LU1Q(0, 0, GP0) LU1Q(1, 16, GP0) LU1Q(2, 32, GP0) LU1Q(3, 48, GP0)
						LU1Q(4, 0, GP1) LU1Q(5, 16, GP1) LU1Q(6, 32, GP1) LU1Q(7, 48, GP1)
						LI(8, 0, DF_W) LU1Q(10, 0, GP2) LU1Q(9, 16, GP2)
						LU1Q(11, 0, GP3) LU1Q(28, 16, GP3)
						ADD(12, 12, 12, DF_W) ADD(16, 16, 16, DF_W) ADD(20, 20, 20, DF_W) ADD(24, 24, 24, DF_W)
						ADD(13, 13, 13, DF_W) ADD(17, 17, 17, DF_W) ADD(21, 21, 21, DF_W) ADD(25, 25, 25, DF_W)
						ADD(14, 14, 14, DF_W) ADD(18, 18, 18, DF_W) ADD(22, 22, 22, DF_W) ADD(26, 26, 26, DF_W)
						ADD(15, 15, 15, DF_W) ADD(19, 19, 19, DF_W) ADD(23, 23, 23, DF_W) ADD(27, 27, 27, DF_W)
						ADD(12, 12, 12, DF_W) ADD(16, 16, 16, DF_W) ADD(20, 20, 20, DF_W) ADD(24, 24, 24, DF_W)
						ADD(13, 13, 13, DF_W) ADD(17, 17, 17, DF_W) ADD(21, 21, 21, DF_W) ADD(25, 25, 25, DF_W)
						ADD(14, 14, 14, DF_W) ADD(18, 18, 18, DF_W) ADD(22, 22, 22, DF_W) ADD(26, 26, 26, DF_W)
						ADD(15, 15, 15, DF_W) ADD(19, 19, 19, DF_W) ADD(23, 23, 23, DF_W) ADD(27, 27, 27, DF_W)
						ADD(12, 12, 0, DF_W) ADD(16, 16, 0, DF_W) ADD(20, 20, 0, DF_W) ADD(24, 24, 0, DF_W)
						ADD(13, 13, 1, DF_W) ADD(17, 17, 1, DF_W) ADD(21, 21, 1, DF_W) ADD(25, 25, 1, DF_W)
						ADD(14, 14, 2, DF_W) ADD(18, 18, 2, DF_W) ADD(22, 22, 2, DF_W) ADD(26, 26, 2, DF_W)
						ADD(15, 15, 3, DF_W) ADD(19, 19, 3, DF_W) ADD(23, 23, 3, DF_W) ADD(27, 27, 3, DF_W)
						MAXS(12, 12, 8, DF_W) MAXS(16, 16, 8, DF_W) MAXS(20, 20, 8, DF_W) MAXS(24, 24, 8, DF_W)
						MAXS(13, 13, 8, DF_W) MAXS(17, 17, 8, DF_W) MAXS(21, 21, 8, DF_W) MAXS(25, 25, 8, DF_W)
						MAXS(14, 14, 8, DF_W) MAXS(18, 18, 8, DF_W) MAXS(22, 22, 8, DF_W) MAXS(26, 26, 8, DF_W)
						MAXS(15, 15, 8, DF_W) MAXS(19, 19, 8, DF_W) MAXS(23, 23, 8, DF_W) MAXS(27, 27, 8, DF_W)
						V_CVTS(12, 12) V_CVTS(16, 16) V_CVTS(20, 20) V_CVTS(24, 24)
						V_CVTS(13, 13) V_CVTS(17, 17) V_CVTS(21, 21) V_CVTS(25, 25)
						V_CVTS(14, 14) V_CVTS(18, 18) V_CVTS(22, 22) V_CVTS(26, 26)
						V_CVTS(15, 15) V_CVTS(19, 19) V_CVTS(23, 23) V_CVTS(27, 27)
						V_FMUL(12, 12, 4) V_FMUL(16, 16, 4) V_FMUL(20, 20, 4) V_FMUL(24, 24, 4)
						V_FMUL(13, 13, 5) V_FMUL(17, 17, 5) V_FMUL(21, 21, 5) V_FMUL(25, 25, 5)
						V_FMUL(14, 14, 6) V_FMUL(18, 18, 6) V_FMUL(22, 22, 6) V_FMUL(26, 26, 6)
						V_FMUL(15, 15, 7) V_FMUL(19, 19, 7) V_FMUL(23, 23, 7) V_FMUL(27, 27, 7)
						V_FMAX(12, 12, 10) V_FMAX(16, 16, 10) V_FMAX(20, 20, 10) V_FMAX(24, 24, 10)
						V_FMAX(13, 13, 10) V_FMAX(17, 17, 10) V_FMAX(21, 21, 10) V_FMAX(25, 25, 10)
						V_FMAX(14, 14, 10) V_FMAX(18, 18, 10) V_FMAX(22, 22, 10) V_FMAX(26, 26, 10)
						V_FMAX(15, 15, 10) V_FMAX(19, 19, 10) V_FMAX(23, 23, 10) V_FMAX(27, 27, 10)
						V_FMIN(12, 12, 9) V_FMIN(16, 16, 9) V_FMIN(20, 20, 9) V_FMIN(24, 24, 9)
						V_FMIN(13, 13, 9) V_FMIN(17, 17, 9) V_FMIN(21, 21, 9) V_FMIN(25, 25, 9)
						V_FMIN(14, 14, 9) V_FMIN(18, 18, 9) V_FMIN(22, 22, 9) V_FMIN(26, 26, 9)
						V_FMIN(15, 15, 9) V_FMIN(19, 19, 9) V_FMIN(23, 23, 9) V_FMIN(27, 27, 9)
						V_TRUNC(12, 12) V_TRUNC(16, 16) V_TRUNC(20, 20) V_TRUNC(24, 24)
						V_TRUNC(13, 13) V_TRUNC(17, 17) V_TRUNC(21, 21) V_TRUNC(25, 25)
						V_TRUNC(14, 14) V_TRUNC(18, 18) V_TRUNC(22, 22) V_TRUNC(26, 26)
						V_TRUNC(15, 15) V_TRUNC(19, 19) V_TRUNC(23, 23) V_TRUNC(27, 27)
						SHUFV(0, 13, 12, 11) SHUFV(3, 17, 16, 11) SHUFV(6, 21, 20, 11) SHUFV(12, 25, 24, 11)
						SHUFV(1, 15, 14, 11) SHUFV(4, 19, 18, 11) SHUFV(7, 23, 22, 11) SHUFV(13, 27, 26, 11)
						SHUFV(2,  1,  0, 28) SHUFV(5,  4,  3, 28) SHUFV(8,  7,  6, 28) SHUFV(14, 13, 12, 28)
						SU1Q(2, 0, GP4) SU1Q(5, 0, GP5) SU1Q(8, 0, GP6) SU1Q(14, 0, GP7)
						: : "r"(pb), "r"(pf), "r"(pflh), "r"(psel), "r"(q0), "r"(q1), "r"(q2), "r"(q3), "m"(flh) : "memory");
			}
		}
	}
}
#endif

/* ------------------------------------------------------------------------------------------------
 * elementwise add: exact MXU2 vector form (AVERU / AVEU / DOTPS.w + V_TRUNC), checked over all 65,536 (a, b) pairs */
static int add_ref_one(int a, int b, int wa, int wb, int32_t B, int32_t T)
{
	long long num = 64LL * ((long long)wa * a + (long long)wb * b) + B;
	long long qq = num / T;

	if ((num % T) && ((num < 0) != (T < 0)))
		qq--;
	qq += 128;
	return qq < 0 ? 0 : qq > 255 ? 255 : (int)qq;
}

int mx2_add_fit(struct mx2add *ad, int wa, int wb, int32_t B, int32_t T)
{
	int ok_averu = 1, ok_aveu = 1;

	memset(ad, 0, sizeof(*ad));
	if (T == 0)
		return 0;
	for (int a = 0; a < 256 && (ok_averu || ok_aveu); a++)
		for (int b = 0; b < 256; b++) {
			int r = add_ref_one(a, b, wa, wb, B, T);

			if (ok_averu && ((a + b + 1) >> 1) != r)
				ok_averu = 0;
			if (ok_aveu && ((a + b) >> 1) != r)
				ok_aveu = 0;
		}
	if (ok_averu) {
		ad->mode = 1;
		return 1;
	}
	if (ok_aveu) {
		ad->mode = 2;
		return 1;
	}
	if (T > 0 && wa >= -511 && wa <= 511 && wb >= -511 && wb <= 511) {
		int64_t awa = wa < 0 ? -(int64_t)wa : (int64_t)wa;
		int64_t awb = wb < 0 ? -(int64_t)wb : (int64_t)wb;
		int64_t b2_0 = (int64_t)B + 128LL * T;
		int64_t ab2 = b2_0 < 0 ? -b2_0 : b2_0;

		if (64LL * (awa + awb) * 255LL + ab2 + 16 < (1LL << 30)) {
			static const int dbs[] = { 0, -1, 1, -2, 2, -3, 3, -4, 4 };
			float rcp = 1.0f / (float)T;
			int16_t w0 = (int16_t)(64 * wa), w1 = (int16_t)(64 * wb);

			for (size_t d = 0; d < sizeof(dbs) / sizeof(*dbs); d++) {
				int32_t b2 = (int32_t)(b2_0 + dbs[d]);
				int ok = 1;

				for (int a = 0; a < 256 && ok; a++)
					for (int b = 0; b < 256; b++) {
						float f = (float)(w0 * a + w1 * b + b2) * rcp;

						f = f < 0.0f ? 0.0f : f > 255.0f ? 255.0f : f;
						if ((int32_t)f != add_ref_one(a, b, wa, wb, B, T)) {
							ok = 0;
							break;
						}
					}
				if (ok) {
					ad->mode = 3;
					ad->w[0] = w0, ad->w[1] = w1;
					ad->b2 = b2, ad->rcp = rcp;
					return 1;
				}
			}
		}
	}
	return 0;
}

#if CONV_HAVE_MXU2
/* SHUFV(vd, vs=b, vt=a, sel): cat[2j]=a[j], cat[2j+1]=b[j] -> four int16 pairs [a_i, 0, b_i, 0] */
static const uint8_t add_sel[4][16] __attribute__((aligned(16))) = {
	{  0, 0x80,  1, 0x80,  2, 0x80,  3, 0x80,  4, 0x80,  5, 0x80,  6, 0x80,  7, 0x80 },
	{  8, 0x80,  9, 0x80, 10, 0x80, 11, 0x80, 12, 0x80, 13, 0x80, 14, 0x80, 15, 0x80 },
	{ 16, 0x80, 17, 0x80, 18, 0x80, 19, 0x80, 20, 0x80, 21, 0x80, 22, 0x80, 23, 0x80 },
	{ 24, 0x80, 25, 0x80, 26, 0x80, 27, 0x80, 28, 0x80, 29, 0x80, 30, 0x80, 31, 0x80 },
};
#endif

void mx2_add_apply(const struct mx2add *ad, const uint8_t *a, const uint8_t *b, int n, uint8_t *out)
{
	int i = 0;

#if CONV_HAVE_MXU2
	if (ad->mode == 1) {
		for (; i + 64 <= n; i += 64) {
			register const uint8_t *pa __asm__("$8") = a + i;
			register const uint8_t *pb __asm__("$9") = b + i;
			register uint8_t *po __asm__("$10") = out + i;

			__asm__ volatile(
				LU1Q(0, 0, GP0) LU1Q(1, 16, GP0) LU1Q(2, 32, GP0) LU1Q(3, 48, GP0)
				LU1Q(4, 0, GP1) LU1Q(5, 16, GP1) LU1Q(6, 32, GP1) LU1Q(7, 48, GP1)
				V_AVERU(0, 0, 4) V_AVERU(1, 1, 5) V_AVERU(2, 2, 6) V_AVERU(3, 3, 7)
				SU1Q(0, 0, GP2) SU1Q(1, 16, GP2) SU1Q(2, 32, GP2) SU1Q(3, 48, GP2)
				: : "r"(pa), "r"(pb), "r"(po) : "memory");
		}
		for (; i + 16 <= n; i += 16) {
			register const uint8_t *pa __asm__("$8") = a + i;
			register const uint8_t *pb __asm__("$9") = b + i;
			register uint8_t *po __asm__("$10") = out + i;

			__asm__ volatile(LU1Q(0, 0, GP0) LU1Q(1, 0, GP1) V_AVERU(0, 0, 1) SU1Q(0, 0, GP2)
					 : : "r"(pa), "r"(pb), "r"(po) : "memory");
		}
	} else if (ad->mode == 2) {
		for (; i + 64 <= n; i += 64) {
			register const uint8_t *pa __asm__("$8") = a + i;
			register const uint8_t *pb __asm__("$9") = b + i;
			register uint8_t *po __asm__("$10") = out + i;

			__asm__ volatile(
				LU1Q(0, 0, GP0) LU1Q(1, 16, GP0) LU1Q(2, 32, GP0) LU1Q(3, 48, GP0)
				LU1Q(4, 0, GP1) LU1Q(5, 16, GP1) LU1Q(6, 32, GP1) LU1Q(7, 48, GP1)
				V_AVEU(0, 0, 4) V_AVEU(1, 1, 5) V_AVEU(2, 2, 6) V_AVEU(3, 3, 7)
				SU1Q(0, 0, GP2) SU1Q(1, 16, GP2) SU1Q(2, 32, GP2) SU1Q(3, 48, GP2)
				: : "r"(pa), "r"(pb), "r"(po) : "memory");
		}
		for (; i + 16 <= n; i += 16) {
			register const uint8_t *pa __asm__("$8") = a + i;
			register const uint8_t *pb __asm__("$9") = b + i;
			register uint8_t *po __asm__("$10") = out + i;

			__asm__ volatile(LU1Q(0, 0, GP0) LU1Q(1, 0, GP1) V_AVEU(0, 0, 1) SU1Q(0, 0, GP2)
					 : : "r"(pa), "r"(pb), "r"(po) : "memory");
		}
	} else if (ad->mode == 3) {
		int16_t wv[8] __attribute__((aligned(16))) = { ad->w[0], ad->w[1], ad->w[0], ad->w[1], ad->w[0], ad->w[1], ad->w[0], ad->w[1] };
		int32_t bv[4] __attribute__((aligned(16))) = { ad->b2, ad->b2, ad->b2, ad->b2 };
		float rv[4] __attribute__((aligned(16))) = { ad->rcp, ad->rcp, ad->rcp, ad->rcp };
		static const float cf[8] __attribute__((aligned(16))) = { 0.0f, 0.0f, 0.0f, 0.0f, 255.0f, 255.0f, 255.0f, 255.0f };
		register const void *pw __asm__("$8") = wv;
		register const void *pb __asm__("$9") = bv;
		register const void *pr __asm__("$10") = rv;
		register const void *pc __asm__("$11") = cf;
		register const void *ps __asm__("$12") = add_sel;
		register const void *pn __asm__("$13") = rq_sel;

		__asm__ volatile(
			LU1Q(20, 0, GP0) LU1Q(21, 0, GP1) LU1Q(22, 0, GP2)
			LU1Q(23, 0, GP3) LU1Q(24, 16, GP3)
			LU1Q(25, 0, GP4) LU1Q(26, 16, GP4) LU1Q(27, 32, GP4) LU1Q(28, 48, GP4)
			LU1Q(29, 0, GP5) LU1Q(30, 16, GP5)
			: : "r"(pw), "r"(pb), "r"(pr), "r"(pc), "r"(ps), "r"(pn), "m"(wv), "m"(bv), "m"(rv) : "memory");
		for (; i + 16 <= n; i += 16) {
			register const uint8_t *pa __asm__("$8") = a + i;
			register const uint8_t *pbb __asm__("$9") = b + i;
			register uint8_t *po __asm__("$10") = out + i;

			__asm__ volatile(
				LU1Q(0, 0, GP0) LU1Q(1, 0, GP1)
				SHUFV(4, 1, 0, 25) SHUFV(5, 1, 0, 26) SHUFV(6, 1, 0, 27) SHUFV(7, 1, 0, 28)
				DOTPS(4, 4, 20, DF_W) DOTPS(5, 5, 20, DF_W) DOTPS(6, 6, 20, DF_W) DOTPS(7, 7, 20, DF_W)
				ADD(4, 4, 21, DF_W) ADD(5, 5, 21, DF_W) ADD(6, 6, 21, DF_W) ADD(7, 7, 21, DF_W)
				V_CVTS(4, 4) V_CVTS(5, 5) V_CVTS(6, 6) V_CVTS(7, 7)
				V_FMUL(4, 4, 22) V_FMUL(5, 5, 22) V_FMUL(6, 6, 22) V_FMUL(7, 7, 22)
				V_FMAX(4, 4, 23) V_FMAX(5, 5, 23) V_FMAX(6, 6, 23) V_FMAX(7, 7, 23)
				V_FMIN(4, 4, 24) V_FMIN(5, 5, 24) V_FMIN(6, 6, 24) V_FMIN(7, 7, 24)
				V_TRUNC(4, 4) V_TRUNC(5, 5) V_TRUNC(6, 6) V_TRUNC(7, 7)
				SHUFV(8, 5, 4, 29) SHUFV(9, 7, 6, 29) SHUFV(10, 9, 8, 30) SU1Q(10, 0, GP2)
				: : "r"(pa), "r"(pbb), "r"(po) : "memory");
		}
	}
#endif
	for (; i < n; i++) {
		if (ad->mode == 1) {
			out[i] = (uint8_t)(((int)a[i] + (int)b[i] + 1) >> 1);
		} else if (ad->mode == 2) {
			out[i] = (uint8_t)(((int)a[i] + (int)b[i]) >> 1);
		} else {
			float f = (float)(ad->w[0] * (int)a[i] + ad->w[1] * (int)b[i] + ad->b2) * ad->rcp;

			f = f < 0.0f ? 0.0f : f > 255.0f ? 255.0f : f;
			out[i] = (uint8_t)(int32_t)f;
		}
	}
}

/* ------------------------------------------------------------------------------------------------
 * Slice / Concat fast strided row copy and A_HEAD float requant */
void mx2_copy_rows(uint8_t *dst, int dst_stride, const uint8_t *src, int src_stride, int row_bytes, long nrows)
{
#if CONV_HAVE_MXU2
	ojzdl_copy_rows_mxu2(dst, (size_t)dst_stride, src, (size_t)src_stride, (size_t)row_bytes, (size_t)nrows);
#else
	for (long p = 0; p < nrows; p++)
		memcpy(dst + p * dst_stride, src + p * src_stride, (size_t)row_bytes);
#endif
}

void mx2_head(const int32_t *S, int npx, int noc, const int32_t *B, const float *Fl, float *out)
{
#if CONV_HAVE_MXU2
	ojzdl_head_scale_mxu2(S, (size_t)npx, noc, B, Fl, out);
#else
	for (long p = 0; p < npx; p++, S += noc, out += noc)
		for (int c = 0; c < noc; c++)
			out[c] = (float)(S[c] + B[c]) * Fl[c];
#endif
}
