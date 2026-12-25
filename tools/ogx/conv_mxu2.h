/*
 * conv_mxu2: exact T31 MXU2 kernels for ogx.c (dense/depthwise convs, fused requant & 32-segment SiLU,
 * elementwise Add, AvgPool) — or, built without MXU2, portable C equivalents to host-test everything
 * except the SIMD inner loops.
 *
 * Dense convs return what conv_cpu returns: S[oy][ox][oc] = sum w(int8) * x(u8 code), padding = padval.
 * Recipe: x is held as xs = x ^ 0x80 = x - 128 (int8) so every DOTPS.h pair sum is at most
 * 2 * 127 * 128 = 32512 (weights are |w| <= 127; a layer with a -128 weight is refused) and
 * fits int16 for ANY data; the sums are exact int32 (DADDS.w); then S = sum w * xs + 128 * sum(w)
 * (the fold, per output channel, over all taps: a padding pixel is padval - 128 in xs).
 *
 * Copyright (C) 2026 Thingino Project
 * SPDX-License-Identifier: MIT
 */
#ifndef CONV_MXU2_H
#define CONV_MXU2_H
#include <stdint.h>
#include <stddef.h>

#if defined(__mips__) && defined(OGX_MXU2)
#define CONV_HAVE_MXU2 1
#else
#define CONV_HAVE_MXU2 0
#endif

/* one conv's prepared data: w [ocp][kp] int8 (ocp = oc rounded up to 4, kp = taps*ic up to 16, zero
 * filled), fold [oc] = 128 * sum(w), optional wi16 for small-ic 1x1 outputs-in-lanes kernel */
struct mx2conv {
	int8_t *w;
	int16_t *wi16;
	int32_t *fold;
	int kp, ocp;
};

/* dense conv (groups == 1): w = the OGX layout [ky][kx][oc][ic]. 0, or -1 (out of memory, or a -128 weight) */
int mx2_prepare(struct mx2conv *c, const int8_t *w, int kh, int kw, int oc, int ic);
void mx2_free(struct mx2conv *c);

/* depthwise (w [ky][kx][oc], one input channel per output channel, ps >= oc): the same sums, a tight scalar loop */
void mx2_dw(const int8_t *w, int kh, int kw, int stride, int pad, int pad_x, int padval, int oc, const uint8_t *x, int H, int W, int ps,
	    int32_t *S);

/* the SiLU table requant through a LUT (nna_silu_lut): q = lut[clamp(rint(f32(S + B) * Fl), -1, 32767) + 1],
 * the same bytes as nna_requant_lut, but the clamp is done in float (before the rint: t < 0 <=> v < -0.5, t > 32767
 * <=> v >= 32767.5) and the rint is one cvt.w.s on MIPS, 4 channels interleaved: the T31's FPU is slow */
void mx2_requant_lut(const int32_t *S, int npx, int noc, const int32_t *B, const float *Fl, const uint8_t *lut, uint8_t *q);


/* 32-segment piecewise SiLU table packed into 8 MXU2 byte planes (even indices 0..30 in [0..15], odd 1..31 in [16..31]) */
struct mx2silu {
	uint8_t ylo[32], yhi[32], dlo[32], dhi[32];
};
void mx2_silu_prepare(struct mx2silu *s, const int16_t y[32], const int16_t dy[32]);

/* exact T31 vector QSUM parameters: floor((4 * S + B + 128 * T) / T) clamped to [lo, hi] */
struct mx2qs {
	float *rcp;		/* [oc] verified zero-correction reciprocal when fit == 1 */
	int32_t *b128;		/* [oc] B + 128 * T (for raw-u8 kernels like mx2_pw_i16_qs) */
	int lo, hi;		/* post clamp bounds [lo, hi] (0..255) */
	int fit;		/* 1: every channel has exact zero-correction rcp */
	int clamp_only;		/* 1: post is clamp(lo, hi) (NULL -> [0, 255]) */
	int8_t *wp16;		/* ojzdl-blocked 1x1 / dense 3x3 weights when modular DADDS.h qualifies */
	int16_t *mid16;		/* [nseg][oc] (smin + smax + 1) >> 1 midpoint offset per channel (and segment) */
	int32_t *bfp_mid;	/* [oc] permuted B + 128 * T + 4 * mid */
	float *rcpp;		/* [oc] permuted exact zero-correction rcp */
	int dadds_ok, x_lo, x_hi;
	int taps;		/* wp16 holds 1x1 (1) or dense 3x3 (9, K = 9 ic) weights */
	int nseg;		/* 16-bit segments of K: 1, or 3 (one per kernel row of a dense 3x3; mid16 is [3][oc]) */
};
int mx2_qsum_prepare(struct mx2qs *qs, const int8_t *w, int taps, int oc, int ic, const int32_t *B, const int32_t *T, const uint8_t *post,
		     int x_lo, int x_hi);
void mx2_qsum_free(struct mx2qs *qs);

/* the fused requant description (the conv's own B, Fl and 32 KB LUT, as mx2_requant_lut takes them) */
struct mx2rq {
	const int32_t *B;
	const float *Fl;
	const uint8_t *lut;
	/* qsum != 0: the NNA's integer requant (act 6) instead: u = clamp(floor((4 S + B) / T) + 128, 0, 255), q = post ? post[u] : u. Fl / lut unused */
	int qsum;
	const int32_t *T;
	const uint8_t *post;
	/* amul != 0 (fitted, mx2_fit_requant): stage 2 of the table requant on the vector path, q = clamp(rint(f32(t) * amul), 0, 255) in place of lut[t + 1] */
	float amul;
	int anc;	/* the fit also proves every clamp of the vector stages redundant (mx2_fit_requant): the shorter instruction sequence */
	const struct mx2silu *silu;	/* exact vector 32-segment nna_silu (used when amul == 0 and oc % 8 == 0) */
	const struct mx2qs *qs;		/* exact vector QSUM parameters (made by mx2_qsum_prepare) */
	int head;			/* act 4: the fused kernel writes (acc + B) * Fl as f32 to q */
};

/* amul such that clamp(rint(f32(t) * amul), 0, 255) == lut[t + 1] for every t in -1 .. 32767 (checked exhaustively), or 0 if there is none.
 * dy: the table's constant slope (dy[sc] of nna_silu); the search starts at dy / 131072 and steps a few dozen ulps either way */
float mx2_fit_requant(const uint8_t *lut, int dy, int *noclamp);

/* mx2_requant_lut with the fitted stage 2 where it applies (amul != 0, noc % 16 == 0, q 16-byte aligned), else through lut */
void mx2_requant_fit(const int32_t *S, int npx, int noc, const int32_t *B, const float *Fl, const uint8_t *lut, float amul, int anc, uint8_t *q);

/* 1 when act 6 can run on the vector path for these weights: 4 S + B cannot leave 32 bits (|S| <= 255 sum|w|), 0 < T < 2^26. w = [ky][kx][oc][ic]
 * (dense) or [ky][kx][oc] (ic = 1, depthwise) */
int mx2_qsum_safe(const int8_t *w, int taps, int oc, int ic, const int32_t *B, const int32_t *T);

/* average pool, no padding: y = (sum + n / 2) >> log2(n) for a power-of-two n = kh * kw <= 16, 16 | C, x and y 16-byte aligned.
 * Returns 0 when done, -1 when the shapes do not qualify (the caller runs its scalar loop). Byte-equal to that loop (mx2test). */
int mx2_avgpool(const uint8_t *x, int H, int W, int C, int kh, int kw, int stride, uint8_t *y);
/* 5x5 stride 1 pad 2 max pool, byte-equal to nna_maxpool5; tmp = H * W * C scratch bytes (caller-owned, reused across calls).
 * Returns 0 when done, -1 when the shapes do not qualify (16 | C, x and y 16-byte aligned) or without MXU2. */
int mx2_maxpool5(const uint8_t *x, int H, int W, int C, uint8_t *tmp, uint8_t *y);
void mx2_copy_rows(uint8_t *dst, int dst_stride, const uint8_t *src, int src_stride, int row_bytes, long nrows);
void mx2_head(const int32_t *S, int npx, int noc, const int32_t *B, const float *Fl, float *out);

/* elementwise QSUM add: clamp(floor((64 * (wa * a + wb * b) + B) / T) + 128, 0, 255).
 * mx2_add_fit checks exhaustively over all 65,536 (a, b) pairs for an exact MXU2 vector form (AVERU / AVEU / DOTPS.w + V_TRUNC);
 * returns 1 if fitted (no 64 KB addlut needed), 0 otherwise (caller falls back to addlut). */
struct mx2add {
	int mode;	/* 0: LUT fallback, 1: AVERU (a + b + 1) >> 1, 2: AVEU (a + b) >> 1, 3: DOTPS.w + V_TRUNC */
	int16_t w[2];	/* mode 3: { 64 * wa, 64 * wb } */
	int32_t b2;	/* mode 3: B + 128 * T + db */
	float rcp;	/* mode 3: 1.0f / (float)T */
};
int mx2_add_fit(struct mx2add *ad, int wa, int wb, int32_t B, int32_t T);
void mx2_add_apply(const struct mx2add *ad, const uint8_t *a, const uint8_t *b, int n, uint8_t *out);

/* depthwise conv + table requant, fused (oc % 16 == 0, no -128 weight): w = [ky][kx][oc]. The prepared data owns copies of w, B, Fl. */
struct mx2dw {
	int8_t *w, *wi;
	int32_t *bfp, *bf, *b0, *tp, *t0, *qbfp, *qbfp_mid;
	int16_t *mid16;
	float *flp, *fl0, *qflp;
	int kh, kw, oc, ng, np, qsum;
	int anc;
	float amul;	/* set by the caller before mx2_dw_lut: the fitted stage 2 of the table requant (mx2_fit_requant), 0 = through the LUT */
	int qs_fit, qs_lo, qs_hi;
	int dadds_ok, x_lo, x_hi;
};
int mx2_dw_prepare(struct mx2dw *d, const int8_t *w, int kh, int kw, int oc, const int32_t *B, const float *Fl);
/* the same for the act 6 requant (B, T, optional post table; mx2_dw_lut's `lut` argument is then the post table or NULL) */
int mx2_dw_prepare_qsum(struct mx2dw *d, const int8_t *w, int kh, int kw, int oc, const int32_t *B, const int32_t *T, const uint8_t *post,
			int x_lo, int x_hi);
void mx2_dw_free(struct mx2dw *d);
/* q [OH x OW x oc] = the table requant of the depthwise sums, byte-equal to mx2_dw + mx2_requant_lut */
void mx2_dw_lut(const struct mx2dw *d, int stride, int pad, int pad_x, int padval, const uint8_t *x, int H, int W, int ps, const uint8_t *lut,
		uint8_t *q, int qps);

/* x: HWC u8 codes (ps bytes per pixel, ps >= ic), H x W; S: OH x OW x oc int32. scratch is
 * mx2_scratch_bytes(...) bytes, any alignment. */
size_t mx2_scratch_bytes(const struct mx2conv *c, int oc);
void mx2_conv(const struct mx2conv *c, int kh, int kw, int stride, int pad, int pad_x, int padval, int oc, int ic,
	      const uint8_t *x, int H, int W, int ps, int32_t *S, void *scratch);
/* the same conv with the requant fused per 32-pixel strip: q [OH x OW x qstride] equals mx2_requant_lut applied to mx2_conv's S */
void mx2_conv_lut(const struct mx2conv *c, int kh, int kw, int stride, int pad, int pad_x, int padval, int oc, int ic,
		  const uint8_t *x, int H, int W, int ps, const struct mx2rq *rq, uint8_t *q, int qps, void *scratch);

#endif
