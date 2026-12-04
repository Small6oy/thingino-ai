/*
 * ogx executor, M1 slice (see ogx.h, docs/ogx-format.md).
 *
 * Copyright (C) 2026 Thingino Project
 * SPDX-License-Identifier: MIT
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ogx.h"

#define TENSOR_SZ 96
#define OP_SZ 128
#define A_SILU 3
#define A_HEAD 4

struct otensor {
	char name[32];
	uint32_t rank, dims[6];
	uint8_t dtype, flags;
	float scale;
	int32_t zp;
	int32_t view_parent;
	uint32_t view_ch_off, view_ps;
	uint8_t *data;
	long bytes;
};

struct oop {
	uint32_t type, act, nin, nout;
	int32_t in[4], out[2];
	uint32_t kh, kw, stride, pad;
	int32_t padval;
	uint32_t groups, oc, ic;
	const int8_t *w;
	const int32_t *B;
	const float *Fl;
	struct nna_silu tb;
	struct nna_node nd;
	int32_t *S;
};

struct ogx {
	uint8_t *buf;
	int nt, no;
	struct otensor *t;
	struct oop *op;
};

static int next_rec;			/* nnaeng's W cache is keyed by rec: unique over all models */

#define ERR(...) do { fprintf(stderr, "ogx: " __VA_ARGS__); fputc('\n', stderr); goto fail; } while (0)

static uint32_t rd32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static uint64_t rd64(const uint8_t *p) { uint64_t v; memcpy(&v, p, 8); return v; }
static float rdf(const uint8_t *p) { float v; memcpy(&v, p, 4); return v; }

void ogx_free(struct ogx *m)
{
	if (!m)
		return;
	for (int i = 0; i < m->nt; i++)
		free(m->t[i].data);
	for (int i = 0; i < m->no; i++)
		free(m->op[i].S);
	free(m->t), free(m->op), free(m->buf);
	free(m);
}

struct ogx *ogx_load(const uint8_t *f, long size)
{
	struct ogx *m = calloc(1, sizeof(*m));
	uint64_t ot, oo, ob;
	uint32_t nb;

	if (!m)
		return NULL;
	if (size < 64 || memcmp(f, "OGX1", 4) || rd32(f + 4) != 1)
		ERR("not an OGX version 1 file");
	m->nt = (int)rd32(f + 8), m->no = (int)rd32(f + 12), nb = rd32(f + 16);
	ot = rd64(f + 24), oo = rd64(f + 32), ob = rd64(f + 40);
	if (posix_memalign((void **)&m->buf, 64, (size_t)size))
		ERR("out of memory");
	memcpy(m->buf, f, (size_t)size);
	f = m->buf;
	if (ot + (uint64_t)m->nt * TENSOR_SZ > (uint64_t)size || oo + (uint64_t)m->no * OP_SZ > (uint64_t)size ||
	    ob + 16ull * nb > (uint64_t)size)
		ERR("tables out of range");
	m->t = calloc((size_t)m->nt, sizeof(*m->t));
	m->op = calloc((size_t)m->no, sizeof(*m->op));
	if (!m->t || !m->op)
		ERR("out of memory");
	for (int i = 0; i < m->nt; i++) {
		const uint8_t *p = f + ot + (uint64_t)i * TENSOR_SZ;
		struct otensor *t = &m->t[i];

		memcpy(t->name, p, 32), t->name[31] = 0;
		t->rank = rd32(p + 32);
		for (int k = 0; k < 6; k++)
			t->dims[k] = rd32(p + 36 + 4 * k);
		t->dtype = p[60], t->flags = p[61];
		t->scale = rdf(p + 64), t->zp = (int32_t)rd32(p + 68);
		t->view_parent = (int32_t)rd32(p + 72);
		if (t->rank < 3 || t->rank > 4 || t->dtype != 0)
			ERR("tensor %d: rank %u dtype %u (M1: u8 HWC/NHWC)", i, t->rank, t->dtype);
		if (t->view_parent >= 0)
			ERR("tensor %d: views are not supported yet", i);
		t->bytes = 1;
		for (uint32_t k = 0; k < t->rank; k++)
			t->bytes *= t->dims[k];
		if (posix_memalign((void **)&t->data, 64, (size_t)t->bytes))
			ERR("out of memory");
		memset(t->data, 0, (size_t)t->bytes);
	}
	for (int i = 0; i < m->no; i++) {
		const uint8_t *p = f + oo + (uint64_t)i * OP_SZ;
		struct oop *o = &m->op[i];
		int32_t bi[4];
		const void *bp[4];

		o->type = rd32(p), o->act = rd32(p + 4), o->nin = rd32(p + 8);
		for (int k = 0; k < 4; k++)
			o->in[k] = (int32_t)rd32(p + 12 + 4 * k);
		o->nout = rd32(p + 28);
		for (int k = 0; k < 2; k++)
			o->out[k] = (int32_t)rd32(p + 32 + 4 * k);
		o->kh = rd32(p + 40), o->kw = rd32(p + 44), o->stride = rd32(p + 48), o->pad = rd32(p + 52);
		o->padval = (int32_t)rd32(p + 56), o->groups = rd32(p + 60), o->oc = rd32(p + 64), o->ic = rd32(p + 68);
		for (int k = 0; k < 4; k++) {
			bi[k] = (int32_t)rd32(p + 72 + 4 * k);
			bp[k] = NULL;
			if (bi[k] >= 0) {
				uint64_t off, sz;

				if ((uint32_t)bi[k] >= nb)
					ERR("op %d: blob %d", i, bi[k]);
				off = rd64(f + ob + 16ull * (uint32_t)bi[k]), sz = rd64(f + ob + 16ull * (uint32_t)bi[k] + 8);
				if (off + sz > (uint64_t)size || (off & 63))
					ERR("op %d: blob %d range/alignment", i, bi[k]);
				bp[k] = f + off;
			}
		}
		if (o->type != 1 || o->nin != 1 || o->nout != 1 || (o->act != A_SILU && o->act != A_HEAD))
			ERR("op %d: type %u act %u (M1: Conv + SiLU/head)", i, o->type, o->act);
		if (o->in[0] < 0 || o->in[0] >= m->nt || o->out[0] < 0 || o->out[0] >= m->nt)
			ERR("op %d: tensor index", i);
		if (o->groups != 1 || !bp[0] || !bp[1] || !bp[2] || (o->act == A_SILU && !bp[3]))
			ERR("op %d: groups %u or missing blobs (M1: dense)", i, o->groups);
		o->w = bp[0], o->B = bp[1], o->Fl = bp[2];
		if (o->act == A_SILU)
			nna_silu_load(&o->tb, bp[3]);
		if (next_rec >= NNA_MAXREC)
			ERR("more than %d convs in the process (nnaeng's W cache)", NNA_MAXREC);
		o->nd = (struct nna_node){ .rec = next_rec++, .oc = (int)o->oc, .ic = (int)o->ic, .kh = (int)o->kh,
					   .kw = (int)o->kw, .stride = (int)o->stride, .pad = (int)o->pad,
					   .padval = o->padval, .dw = 0, .wq = (int8_t *)(uintptr_t)o->w };
	}
	return m;
fail:
	ogx_free(m);
	return NULL;
}

int ogx_ntensors(const struct ogx *m) { return m->nt; }
long ogx_tensor_bytes(const struct ogx *m, int t) { return m->t[t].bytes; }
const uint8_t *ogx_tensor(const struct ogx *m, int t) { return m->t[t].data; }

/* the CPU reference: sums of int8 w * uint8 raw code, padding = padval, S[oy][ox][oc] */
static void conv_cpu(const struct oop *o, const uint8_t *in, int H, int W, int ps, int32_t *S)
{
	int OH = (H + 2 * (int)o->pad - (int)o->kh) / (int)o->stride + 1;
	int OW = (W + 2 * (int)o->pad - (int)o->kw) / (int)o->stride + 1;

	for (int oy = 0; oy < OH; oy++)
		for (int ox = 0; ox < OW; ox++) {
			int32_t *acc = &S[((long)oy * OW + ox) * (int)o->oc];

			memset(acc, 0, sizeof(int32_t) * o->oc);
			for (uint32_t ky = 0; ky < o->kh; ky++)
				for (uint32_t kx = 0; kx < o->kw; kx++) {
					int iy = oy * (int)o->stride + (int)ky - (int)o->pad;
					int ix = ox * (int)o->stride + (int)kx - (int)o->pad;
					const int8_t *wr = (const int8_t *)o->w + ((long)ky * o->kw + kx) * o->oc * o->ic;

					for (uint32_t c = 0; c < o->oc; c++) {
						int32_t s = 0;

						for (uint32_t k = 0; k < o->ic; k++) {
							int px = iy < 0 || iy >= H || ix < 0 || ix >= W ?
								 o->padval : in[((long)iy * W + ix) * ps + (int)k];

							s += wr[(long)c * o->ic + k] * px;
						}
						acc[c] += s;
					}
				}
		}
}

int ogx_run(struct ogx *m, const uint8_t *in, const struct nna_be *be, int check)
{
	int first = 1;

	for (int i = 0; i < m->no; i++) {
		struct oop *o = &m->op[i];
		struct otensor *x = &m->t[o->in[0]], *y = &m->t[o->out[0]];
		int H = (int)x->dims[x->rank - 3], W = (int)x->dims[x->rank - 2], C = (int)x->dims[x->rank - 1];
		int OH = (H + 2 * (int)o->pad - (int)o->kh) / (int)o->stride + 1;
		int OW = (W + 2 * (int)o->pad - (int)o->kw) / (int)o->stride + 1;
		long npx = (long)OH * OW;
		int oh, ow;

		long want = npx * (long)o->oc * (o->act == A_HEAD ? 4 : 1);

		if (C != (int)o->ic || want != y->bytes) {
			fprintf(stderr, "ogx: op %d: shape mismatch (C %d vs ic %u, out %ld vs %ld bytes)\n", i, C, o->ic,
				want, y->bytes);
			return -1;
		}
		if (first && (x->flags & 1))
			memcpy(x->data, in, (size_t)x->bytes);
		first = 0;
		if (!o->S && !(o->S = malloc(sizeof(int32_t) * (size_t)(npx * o->oc))))
			return -1;
		if (be) {
			if (nna_conv(be, x->data, H, W, C, C, &o->nd, o->S, NULL, &oh, &ow) || oh != OH || ow != OW) {
				fprintf(stderr, "ogx: op %d: nna_conv failed\n", i);
				return -1;
			}
			if (check) {
				int32_t *ref = malloc(sizeof(int32_t) * (size_t)(npx * o->oc));
				long bad = 0;

				if (!ref)
					return -1;
				conv_cpu(o, x->data, H, W, C, ref);
				for (long k = 0; k < npx * (long)o->oc; k++)
					bad += ref[k] != o->S[k];
				free(ref);
				fprintf(stderr, "ogx: op %d: engine sums vs CPU: %ld of %ld differ\n", i, bad, npx * (long)o->oc);
				if (bad)
					return -1;
			}
		} else {
			conv_cpu(o, x->data, H, W, C, o->S);
		}
		if (o->act == A_SILU)
			nna_requant_silu(o->S, (int)npx, (int)o->oc, o->B, o->Fl, &o->tb, y->data);
		else
			nna_head(o->S, (int)npx, (int)o->oc, o->B, o->Fl, (float *)(void *)y->data);
	}
	return 0;
}
