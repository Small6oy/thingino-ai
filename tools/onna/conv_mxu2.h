/*
 * conv_mxu2: exact int32 conv sums for ogx.c on the T31's MXU2 (or, built without it, the same
 * algorithm in portable C, to test everything but the SIMD kernel on the host).
 *
 * Returns what conv_cpu returns: S[oy][ox][oc] = sum w(int8) * x(u8 code), padding = padval.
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
 * filled), fold [oc] = 128 * sum(w) */
struct mx2conv {
	int8_t *w;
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


/* x: HWC u8 codes (ps bytes per pixel, ps >= ic), H x W; S: OH x OW x oc int32. scratch is
 * mx2_scratch_bytes(...) bytes, any alignment. */
size_t mx2_scratch_bytes(const struct mx2conv *c, int oc);
void mx2_conv(const struct mx2conv *c, int kh, int kw, int stride, int pad, int pad_x, int padval, int oc, int ic,
	      const uint8_t *x, int H, int W, int ps, int32_t *S, void *scratch);

#endif
