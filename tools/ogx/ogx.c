/*
 * ogx executor (see ogx.h, docs/ogx-format.md).
 *
 * Copyright (C) 2026 Thingino Project
 * SPDX-License-Identifier: MIT
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE		/* MAP_ANONYMOUS (the model blob is an anonymous mapping: see ogx_alloc_blob) */
#endif
#define _DARWIN_C_SOURCE	/* the same on a macOS host build */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <sys/mman.h>
#include "ogx.h"
#include "conv_mxu2.h"

#define TENSOR_SZ 96
#define OP_SZ 128
#define T_CONV 1
#define T_SLICE 2
#define T_CONCAT 3
#define T_AVGPOOL 4
#define T_ADD 5
#define T_MAXPOOL 6
#define T_RESIZE 7
/* load-time limits: a file from flash or an OTA package is not trusted */
#define OGX_MAXOBJ 65536u
#define OGX_MAXDIM 65536
#define OGX_MAXTENSOR (256ull << 20)
#define A_SILU 3
#define A_HEAD 4
#define A_SILU_LUT 5
#define A_QSUM 6		/* the NNA's integer requant: floor((4 S + B) / T) + 128, then an optional 256-byte table */

struct otensor {
	char name[32];
	uint32_t rank, dims[6];
	uint8_t dtype, flags;	/* dtype 0 u8 codes, 3 f32 (a head's float output) */
	float scale;
	int32_t zp;
	int32_t view_parent;
	uint32_t view_ch_off, view_ps;
	uint8_t vmin, vmax;	/* worst-case [vmin, vmax] value bounds inferred at load time */
	uint32_t ps;		/* bytes per pixel when not dense (32 for a 16-channel tensor: see pix32_select) */
	uint8_t *data;		/* inside the arena */
	long bytes, off;
	int def, last;		/* liveness: the op that writes it (-1: the input) and the last op that reads it */
};

struct oop {
	uint32_t type, act, nin, nout;
	int32_t in[4], out[2];
	uint32_t kh, kw, stride, pad;
	int32_t padval;
	uint32_t groups, oc, ic;
	int32_t attr[4];
	const int8_t *w;
	const int32_t *B;
	const float *Fl;
	struct nna_silu tb;
	const uint8_t *lut;	/* A_SILU_LUT: NNA_SILU_LUT bytes, shared between ops by the file */
	const int32_t *T;	/* A_QSUM: per-channel divisor (the Fl blob); post: its 256-byte table or NULL; bt: the engine's BT rows (B[32], T[32] per block) */
	const uint8_t *post;
	int32_t *bt;
	struct nna_node nd;
	int lutc_ok;
	uint8_t *lutc;		/* mxu2 engine: fallback 32 KB SiLU LUT (nna_requant_silu), allocated at load only if vector SiLU/requant cannot handle the op */
	int lutc_anc;		/* mx2_fit_requant: every clamp of the vector stages is redundant for this table */
	float lutc_amul;	/* mx2_fit_requant of lutc: the vector stage 2 (0: none fits, use the LUT or vector SiLU) */
	int lutc_own;		/* lutc is this op's to free; else it is shared with the earlier op with the same table (one LUT per distinct table) */
	struct mx2silu silu_v;	/* mxu2 engine: exact 32-segment nna_silu byte planes (zero malloc) */
	int silu_v_ok;
	int addlut_ok;
	uint8_t *addlut;	/* mxu2 engine: fallback 64 KB Add LUT (nna_add_lut), allocated at load only if vector mx2_add_fit declines */
	struct mx2add add;	/* mxu2 engine: exact vector add (AVERU / AVEU / DOTPS.w + V_TRUNC) */
	int add_state;		/* 0 not checked, 1 fitted vector add, -1 LUT fallback */
	struct mx2conv mx;	/* conv_mxu2: prepared weights (made on first use) */
	struct mx2dw dw;	/* the fused depthwise conv + table requant (made on first use) */
	int dw_state;		/* 0 not tried, 1 ready, -1 not possible */
	int qs_state;		/* A_QSUM on the MXU2 vector path: 0 not checked, 1 safe, -1 not */
	struct mx2qs qs_v;	/* mxu2 engine: precomputed fitted QSUM parameters */
	int qs_v_ok;
	int mx_state;		/* 0 not tried, 1 ready, -1 this conv stays on conv_cpu */
	int8_t *w2;		/* im2col weights (oc x kh*kw*ic) when the engine runs this conv as a 1x1 over im2col pixels */
	int has_rec;		/* holds an nnaeng W-cache record (nd.wq may be NULL after drop_op) */
	int im2col;		/* runs as a 1x1 over im2col pixels (w2 may be freed after drop_op) */
	long wbytes;		/* size of the raw weight blob at w */
	int wblob;		/* its blob index (the writer shares identical blobs between ops) */
	int wdone;		/* this conv's W is cached by nnaeng and its blob reference dropped */
#ifdef ONNA_MXU3
	struct nna_vrq *vrq;	/* per 32-oc block, for the MXU3 requant (made on first use) */
#endif
};

struct ogx {
	double rq_ms;		/* -T: time in the requant stage (all runs) */
	uint8_t *buf;
	void *mx_scratch;	/* conv_mxu2 strip buffers */
	size_t mx_bytes;
	int nt, no;
	struct otensor *t;
	struct oop *op;
	uint8_t *lut;		/* scratch NNA_SILU_LUT for a fused A_SILU conv on an engine without the MXU3 requant */
	uint8_t *arena;		/* every tensor, placed at load by liveness (plan_arena) */
	long arena_bytes, sum_bytes;
	double *ms;		/* per op, summed over the runs, when timing is on */
	int runs;
	int32_t *S;		/* one sums buffer for every conv, sized to the largest */
	long smax;
	uint8_t *cols;		/* im2col scratch (pixel stride 32) for the stem-like convs */
	long cols_max;
	int wdropped;		/* some raw conv weights released (drop_op, from the first NNA run) */
	long bufsize;		/* the blob mapping (ogx_alloc_blob) */
	int *wref;		/* per blob: convs whose W is not cached yet (drop_op unmaps a weight blob at 0) */
	long wfreed;		/* bytes released so far */
	int wreported;
};

static double now_ms(void);
static int g_pix32;
static int g_mxu2;
static void mx_eager(struct ogx *m);

static long tpx(const struct otensor *t) { return (long)t->dims[t->rank - 3] * (long)t->dims[t->rank - 2]; }
/* bytes per pixel of a u8 tensor: its channels, or 32 in the padded 16-channel layout */
static int tps(const struct otensor *t) { return t->ps ? (int)t->ps : (int)t->dims[t->rank - 1]; }

/* nnaeng's W cache is keyed by rec: unique over the models alive in the process; ogx_free gives them back */
static uint8_t rec_used[NNA_MAXREC];

static int rec_alloc(void)
{
	for (int r = 0; r < NNA_MAXREC; r++)
		if (!rec_used[r])
			return rec_used[r] = 1, r;
	return -1;
}

#define ERR(...) do { fprintf(stderr, "ogx: " __VA_ARGS__); fputc('\n', stderr); goto fail; } while (0)

static uint32_t rd32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static uint64_t rd64(const uint8_t *p) { uint64_t v; memcpy(&v, p, 8); return v; }
static float rdf(const uint8_t *p) { float v; memcpy(&v, p, 4); return v; }

#define RND64(b) (((b) + 63) & ~63L)

/* Place every tensor in one arena: two tensors may share bytes when their lifetimes [def, last] (op
 * indices, inclusive: an op's input and output overlap, so they never alias) are disjoint. Model outputs
 * live to the end of the run. Largest first, each at the lowest 64-aligned offset that clears every
 * already placed tensor it overlaps in time. */
static int plan_arena(struct ogx *m)
{
	int *ord = malloc(sizeof(int) * (size_t)m->nt);
	long top = 0;

	if (!ord)
		return -1;
	for (int i = 0; i < m->nt; i++) {
		struct otensor *t = &m->t[i];

		t->def = (t->flags & 1) ? -1 : m->no, t->last = (t->flags & 2) ? m->no : -1;
		ord[i] = i;
	}
	for (int i = 0; i < m->no; i++) {
		const struct oop *o = &m->op[i];
		struct otensor *y = &m->t[o->out[0]];

		if (y->def == m->no || y->def > i)
			y->def = i;
		for (uint32_t k = 0; k < o->nin; k++)
			if (m->t[o->in[k]].last < i)
				m->t[o->in[k]].last = i;
	}
	for (int i = 0; i < m->nt; i++) {
		struct otensor *t = &m->t[i];

		if (t->def == m->no)		/* never written (unused): a slot at op 0 */
			t->def = 0;
		if (t->last < t->def)
			t->last = t->def;	/* written, never read */
	}
	for (int i = 0; i < m->nt; i++) {
		struct otensor *t = &m->t[i];

		if (t->view_parent >= 0 && t->def < m->t[t->view_parent].def)
			m->t[t->view_parent].def = t->def;
		if (t->view_parent < 0)
			m->sum_bytes += RND64(t->bytes);
	}
	for (int a = 1; a < m->nt; a++) {	/* insertion sort, bytes descending (stable) */
		int v = ord[a], b = a;

		while (b > 0 && m->t[ord[b - 1]].bytes < m->t[v].bytes)
			ord[b] = ord[b - 1], b--;
		ord[b] = v;
	}
	for (int a = 0; a < m->nt; a++) {
		struct otensor *t = &m->t[ord[a]];
		long off = 0;
		int again = 1;

		if (t->view_parent >= 0)
			continue;
		while (again) {		/* bump past every time-overlapping placed tensor that collides in space */
			again = 0;
			for (int b = 0; b < a; b++) {
				const struct otensor *u = &m->t[ord[b]];

				if (u->view_parent >= 0 || u->def > t->last || t->def > u->last)
					continue;
				if (off < u->off + RND64(u->bytes) && u->off < off + RND64(t->bytes))
					off = u->off + RND64(u->bytes), again = 1;
			}
		}
		t->off = off;
		if (off + RND64(t->bytes) > top)
			top = off + RND64(t->bytes);
	}
	free(ord);
	m->arena_bytes = top;
	if (posix_memalign((void **)&m->arena, 64, (size_t)(top ? top : 64)))
		return -1;
	memset(m->arena, 0, (size_t)top);
	for (int i = 0; i < m->nt; i++)
		if (m->t[i].view_parent < 0)
			m->t[i].data = m->arena + m->t[i].off;
	for (int i = 0; i < m->nt; i++)
		if (m->t[i].view_parent >= 0)
			m->t[i].data = m->t[m->t[i].view_parent].data + m->t[i].view_ch_off;
	return 0;
}

void ogx_free(struct ogx *m)
{
	if (!m)
		return;
	for (int i = 0; m->op && i < m->no; i++)
		if (m->op[i].type == T_CONV && m->op[i].has_rec) {
			nna_rec_free(m->op[i].nd.rec);
			rec_used[m->op[i].nd.rec] = 0;
		}
	free(m->arena), free(m->ms);
	free(m->S), free(m->lut), free(m->cols);
	free(m->mx_scratch);
	for (int i = 0; m->op && i < m->no; i++)
		free(m->op[i].w2), free(m->op[i].bt), m->op[i].lutc_own ? free(m->op[i].lutc) : (void)0, free(m->op[i].addlut), mx2_free(&m->op[i].mx), mx2_dw_free(&m->op[i].dw), mx2_qsum_free(&m->op[i].qs_v);
#ifdef ONNA_MXU3
	for (int i = 0; m->op && i < m->no; i++)
		free(m->op[i].vrq);
#endif
	free(m->t), free(m->op), free(m->wref);
	ogx_free_blob(m->buf, m->bufsize);	/* also fine over the holes drop_op left */
	free(m);
}

/* 16-channel u8 tensors in 32-byte pixels (channels 16..31 are padding), so the NNA's F writes read them in place
 * (nnaeng's direct path wants a pixel stride that is a multiple of 32; with 16 it copies every pixel pair).
 * Only on an engine (the layout is nnaeng's; the CPU engine stays dense). A tensor qualifies when it is not a model
 * input/output, comes from a fused 16-channel conv or an Add, and every reader is a conv (not im2col), an Add or a
 * Concat/Slice (those read through the stride). The inputs and the output of one Add must agree, so the choice
 * is settled to a fixed point. The padding bytes are never read as data: the weights for channels 16..31 are 0 */
static void pix32_select(struct ogx *m)
{
	int ch, *ok = calloc((size_t)m->nt, sizeof(int));

	if (!ok || !g_pix32) {
		free(ok);
		return;
	}
	for (int t = 0; t < m->nt; t++) {
		const struct otensor *x = &m->t[t];

		ok[t] = x->dtype == 0 && !(x->flags & 3) && x->dims[x->rank - 1] == 16;
	}
	do {
		ch = 0;
		for (int i = 0; i < m->no; i++) {
			const struct oop *o = &m->op[i];

			if (o->type == T_CONV) {
				int y = o->out[0], x = o->in[0];

				if (ok[y] && (o->oc != 16 || o->act == A_HEAD))
					ok[y] = 0, ch = 1;
				if (ok[x] && o->im2col)
					ok[x] = 0, ch = 1;
			} else if (o->type == T_ADD) {
				int all = ok[o->out[0]];

				for (uint32_t k = 0; k < o->nin; k++)
					all = all && ok[o->in[k]];
				if (!all) {
					for (uint32_t k = 0; k < o->nin; k++)
						ch |= ok[o->in[k]], ok[o->in[k]] = 0;
					ch |= ok[o->out[0]], ok[o->out[0]] = 0;
				}
			} else if (o->type == T_CONCAT || o->type == T_SLICE) {
				if (ok[o->out[0]])
					ok[o->out[0]] = 0, ch = 1;	/* its output stays dense */
			} else {
				for (uint32_t k = 0; k < o->nin; k++)
					if (ok[o->in[k]])
						ok[o->in[k]] = 0, ch = 1;
				if (ok[o->out[0]])
					ok[o->out[0]] = 0, ch = 1;
			}
		}
	} while (ch);
	for (int t = 0; t < m->nt; t++)
		if (ok[t]) {
			m->t[t].ps = 32;
			m->t[t].bytes *= 2;
		}
	free(ok);
}

void ogx_use_pix32(int on) { g_pix32 = on; }

/* The blob lives in an anonymous mapping, not the heap, so that drop_op can hand whole pages back with munmap:
 * uClibc's madvise is a stub (ENOSYS on the T41 build), and heap pages cannot be returned piecewise anyway. */
uint8_t *ogx_alloc_blob(long size)
{
	void *p;

	if (size <= 0)
		return NULL;
	p = mmap(NULL, (size_t)size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	return p == MAP_FAILED ? NULL : p;
}

void ogx_free_blob(uint8_t *b, long size)
{
	if (b && size > 0)
		munmap(b, (size_t)size);
}

struct ogx *ogx_load(const uint8_t *f, long size)
{
	uint8_t *b;

	if (size < 64 || !(b = ogx_alloc_blob(size))) {
		fprintf(stderr, "ogx: not an OGX version 1 file\n");
		return NULL;
	}
	memcpy(b, f, (size_t)size);
	return ogx_load_owned(b, size);
}

/* The shape rules of the ops that are not convs, at load: a file that breaks one is refused here instead of failing (or reading out of
 * bounds) at the first run. NULL when they hold, else what is wrong. */
static const char *copy_op_error(const struct ogx *m, const struct oop *o)
{
	const struct otensor *y = &m->t[o->out[0]], *x = &m->t[o->in[0]];
	int YC = (int)y->dims[y->rank - 1], XC = (int)x->dims[x->rank - 1];
	int YH = (int)y->dims[y->rank - 3], YW = (int)y->dims[y->rank - 2], XH = (int)x->dims[x->rank - 3], XW = (int)x->dims[x->rank - 2];
	long sum = 0;

	if (y->dtype != 0)
		return "output is not u8";
	for (uint32_t k = 0; k < o->nin; k++) {
		if (m->t[o->in[k]].dtype != 0)
			return "input is not u8";
		if (o->in[k] == o->out[0])
			return "input is its own output";
	}
	switch (o->type) {
	case T_CONCAT:
		for (uint32_t k = 0; k < o->nin; k++) {
			const struct otensor *a = &m->t[o->in[k]];

			if (tpx(a) != tpx(y))
				return "concat of different sizes";
			sum += (long)a->dims[a->rank - 1];
		}
		return sum == YC ? NULL : "concat channels";
	case T_ADD:
		return o->nin == 2 && x->bytes == y->bytes && m->t[o->in[1]].bytes == y->bytes && o->attr[3] > 0 ? NULL : "add";
	default:
		break;
	}
	if (o->nin != 1)
		return "one input expected";
	switch (o->type) {
	case T_SLICE:
		return tpx(x) == tpx(y) && o->attr[1] == YC && YC <= XC && o->attr[0] >= 0 && o->attr[0] <= XC - YC ? NULL : "slice range";
	case T_MAXPOOL:
		return o->kh == 5 && o->kw == 5 && o->stride == 1 && o->pad == 2 && XH == YH && XW == YW && XC == YC ? NULL : "maxpool (only 5x5/1 pad 2)";
	case T_RESIZE:
		return o->attr[0] == 2 && XC == YC && YH == 2 * XH && YW == 2 * XW ? NULL : "resize (only x2)";
	default:	/* T_AVGPOOL */
		return o->kh >= 1 && o->kh <= 15 && o->kw >= 1 && o->kw <= 15 && o->stride >= 1 && o->stride <= 8 && !o->pad && XC == YC &&
			       XH >= (int)o->kh && XW >= (int)o->kw && (XH - (int)o->kh) / (int)o->stride + 1 == YH &&
			       (XW - (int)o->kw) / (int)o->stride + 1 == YW ? NULL : "avgpool";
	}
}

/* the same for a conv whose own fields are in range already: run_conv's shape rule, and the fields only the file limits */
static const char *conv_error(const struct ogx *m, const struct oop *o)
{
	const struct otensor *y = &m->t[o->out[0]], *x = &m->t[o->in[0]];
	long XH = (long)x->dims[x->rank - 3], XW = (long)x->dims[x->rank - 2], add = 2 * (long)o->pad + o->attr[0], OH, OW;

	if (o->attr[0] < 0 || o->attr[0] > 15 || o->padval < 0 || o->padval > 255)
		return "conv padding";
	if (x->dtype != 0 || y->dtype != (o->act == A_HEAD ? 3 : 0) || o->in[0] == o->out[0])
		return "conv tensor types";
	if (XH + add < (long)o->kh || XW + add < (long)o->kw)
		return "conv kernel larger than its input";
	OH = (XH + add - (long)o->kh) / (long)o->stride + 1, OW = (XW + add - (long)o->kw) / (long)o->stride + 1;
	if (x->dims[x->rank - 1] != (o->groups > 1 ? o->oc : o->ic) || y->dims[y->rank - 1] != o->oc || (long)y->dims[y->rank - 3] != OH ||
	    (long)y->dims[y->rank - 2] != OW || y->bytes != OH * OW * (long)o->oc * (o->act == A_HEAD ? 4 : 1))
		return "conv shape";
	return NULL;
}

static int add_bound(int32_t wa, int32_t wb, int32_t B, int32_t T, int a, int b)
{
	int64_t num = 64LL * ((int64_t)wa * a + (int64_t)wb * b) + B;
	int64_t q = num / T - (num < 0 && num % T != 0);
	int64_t r = q + 128;

	return r < 0 ? 0 : r > 255 ? 255 : (int)r;
}

static void compute_tensor_ranges(struct ogx *m)
{
	for (int t = 0; t < m->nt; t++)
		m->t[t].vmin = 0, m->t[t].vmax = 255;
	for (int i = 0; i < m->no; i++) {
		const struct oop *o = &m->op[i];
		struct otensor *y = &m->t[o->out[0]];

		if (o->type == T_CONV) {
			if (o->act == A_QSUM && o->post) {
				uint8_t vlo = 255, vhi = 0;

				for (int u = 0; u < 256; u++) {
					if (o->post[u] < vlo)
						vlo = o->post[u];
					if (o->post[u] > vhi)
						vhi = o->post[u];
				}
				y->vmin = vlo, y->vmax = vhi;
			}
		} else if (o->type == T_ADD) {
			if (o->attr[0] >= 0 && o->attr[1] >= 0 && o->attr[3] > 0) {
				const struct otensor *a = &m->t[o->in[0]], *b = &m->t[o->in[1]];

				y->vmin = (uint8_t)add_bound(o->attr[0], o->attr[1], o->attr[2], o->attr[3], a->vmin, b->vmin);
				y->vmax = (uint8_t)add_bound(o->attr[0], o->attr[1], o->attr[2], o->attr[3], a->vmax, b->vmax);
			}
		} else if (o->type == T_SLICE || o->type == T_MAXPOOL || o->type == T_AVGPOOL || o->type == T_RESIZE) {
			const struct otensor *x = &m->t[o->in[0]];

			y->vmin = x->vmin, y->vmax = x->vmax;
		} else if (o->type == T_CONCAT) {
			uint8_t vlo = 255, vhi = 0;

			for (uint32_t k = 0; k < o->nin; k++) {
				const struct otensor *x = &m->t[o->in[k]];

				if (x->vmin < vlo)
					vlo = x->vmin;
				if (x->vmax > vhi)
					vhi = x->vmax;
			}
			y->vmin = vlo, y->vmax = vhi;
		}
	}
}

static void conv_xrange(const struct ogx *m, const struct oop *o, int *xlo, int *xhi)
{
	const struct otensor *x = &m->t[o->in[0]];
	int vlo = x->vmin, vhi = x->vmax;

	if (o->pad > 0 || o->attr[0] > 0) {
		if (o->padval < vlo)
			vlo = o->padval;
		if (o->padval > vhi)
			vhi = o->padval;
	}
	*xlo = vlo, *xhi = vhi;
}

static void plan_concat_alias(struct ogx *m)
{
	if (!g_mxu2 || g_pix32 || getenv("OGX_NOCONCAT_ALIAS") || getenv("OGX_NOFUSE"))
		return;
	int *consumers = calloc((size_t)m->nt, sizeof(int));
	int *prod = malloc(sizeof(int) * (size_t)m->nt);

	if (!consumers || !prod) {
		free(consumers), free(prod);
		return;
	}
	for (int t = 0; t < m->nt; t++)
		prod[t] = -1;
	for (int i = 0; i < m->no; i++) {
		const struct oop *o = &m->op[i];

		for (uint32_t k = 0; k < o->nin; k++)
			consumers[o->in[k]]++;
		for (uint32_t k = 0; k < o->nout; k++)
			if (prod[o->out[k]] < 0)
				prod[o->out[k]] = i;
	}
	for (int i = 0; i < m->no; i++) {
		const struct oop *o = &m->op[i];

		if (o->type != T_CONCAT)
			continue;
		const struct otensor *y = &m->t[o->out[0]];

		if (y->view_parent >= 0 || y->ps || (y->flags & 1) || y->dtype != 0)
			continue;
		int yc = (int)y->dims[y->rank - 1];
		long ypx = tpx(y);
		uint32_t coff = 0;

		for (uint32_t k = 0; k < o->nin; k++) {
			int tid = o->in[k];
			struct otensor *x = &m->t[tid];
			int xc = (int)x->dims[x->rank - 1];
			int pid = prod[tid];

			if (consumers[tid] == 1 && !(x->flags & 3) && x->view_parent < 0 && x->ps == 0 && x->dtype == 0 &&
			    pid >= 0 && m->op[pid].type == T_CONV && m->op[pid].act != A_HEAD &&
			    tpx(x) == ypx && coff + (uint32_t)xc <= (uint32_t)yc) {
				x->view_parent = (int)o->out[0];
				x->view_ch_off = coff;
				x->view_ps = (uint32_t)yc;
			}
			coff += (uint32_t)xc;
		}
	}
	free(consumers), free(prod);
}

struct ogx *ogx_load_owned(uint8_t *f, long size)
{
	struct ogx *m = calloc(1, sizeof(*m));
	uint64_t ot, oo, ob;
	uint32_t nb;

	if (!m) {
		ogx_free_blob(f, size);
		return NULL;
	}
	m->buf = f, m->bufsize = size;	/* owned from here: ogx_free (also on the error path) unmaps it */
	if (((uintptr_t)f & 63) || size < 64 || memcmp(f, "OGX1", 4) || rd32(f + 4) != 1)
		ERR("not an OGX version 1 file");
	if (rd32(f + 8) > OGX_MAXOBJ || rd32(f + 12) > OGX_MAXOBJ || rd32(f + 16) > OGX_MAXOBJ)
		ERR("table sizes out of range");
	m->nt = (int)rd32(f + 8), m->no = (int)rd32(f + 12), nb = rd32(f + 16);
	ot = rd64(f + 24), oo = rd64(f + 32), ob = rd64(f + 40);
	if (ot > (uint64_t)size || oo > (uint64_t)size || ob > (uint64_t)size || (uint64_t)m->nt * TENSOR_SZ > (uint64_t)size - ot ||
	    (uint64_t)m->no * OP_SZ > (uint64_t)size - oo || 16ull * nb > (uint64_t)size - ob)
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
		if (t->rank < 3 || t->rank > 4 || (t->dtype != 0 && t->dtype != 3))
			ERR("tensor %d: rank %u dtype %u (u8 or f32, rank 3/4 HWC/NHWC)", i, t->rank, t->dtype);
		if (t->view_parent >= 0)
			ERR("tensor %d: views are not supported yet", i);
		t->bytes = t->dtype == 3 ? 4 : 1;	/* sized by dtype */
		for (uint32_t k = 0; k < t->rank; k++) {
			if (t->dims[k] < 1 || t->dims[k] > OGX_MAXDIM || (unsigned long long)t->bytes > OGX_MAXTENSOR / t->dims[k])
				ERR("tensor %d: dims out of range", i);
			t->bytes *= t->dims[k];
		}
	}
	for (int i = 0; i < m->no; i++) {
		const uint8_t *p = f + oo + (uint64_t)i * OP_SZ;
		struct oop *o = &m->op[i];
		int32_t bi[4];
		const void *bp[4];
		uint64_t bsz[4] = { 0, 0, 0, 0 };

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
				if (off > (uint64_t)size || sz > (uint64_t)size - off || (off & 63))
					ERR("op %d: blob %d range/alignment", i, bi[k]);
				bp[k] = f + off;
				bsz[k] = sz;
			}
		}
		for (int k = 0; k < 4; k++)
			o->attr[k] = (int32_t)rd32(p + 88 + 4 * k);
		if (o->nin < 1 || o->nin > 4 || o->nout != 1 || o->out[0] < 0 || o->out[0] >= m->nt)
			ERR("op %d: %u inputs, %u outputs", i, o->nin, o->nout);
		for (uint32_t k = 0; k < o->nin; k++)
			if (o->in[k] < 0 || o->in[k] >= m->nt)
				ERR("op %d: tensor index", i);
		if (o->type == T_CONV) {
			if (o->nin != 1 || (o->act != A_SILU && o->act != A_HEAD && o->act != A_SILU_LUT && o->act != A_QSUM))
				ERR("op %d: conv act %u (SiLU, SiLU LUT, head, QSUM)", i, o->act);
			if ((o->groups != 1 && !(o->groups == o->oc && o->ic == 1)) || !bp[0] || !bp[1] || !bp[2] || ((o->act == A_SILU || o->act == A_SILU_LUT) && !bp[3]))
				ERR("op %d: groups %u or missing blobs (dense or depthwise only)", i, o->groups);
			if (o->act == A_SILU_LUT && bsz[3] != NNA_SILU_LUT)
				ERR("op %d: SiLU LUT of %llu bytes, want %d", i, (unsigned long long)bsz[3], NNA_SILU_LUT);
			if (o->act == A_SILU && bsz[3] != 128)
				ERR("op %d: SiLU table of %llu bytes, want 128", i, (unsigned long long)bsz[3]);
			if (o->oc < 1 || o->oc > OGX_MAXDIM || o->ic < 1 || o->ic > OGX_MAXDIM || o->kh < 1 || o->kh > 15 || o->kw < 1 || o->kw > 15 ||
			    o->stride < 1 || o->stride > 8 || o->pad > 15 ||
			    bsz[0] != (uint64_t)o->oc * o->ic * o->kh * o->kw || bsz[1] < 4ull * o->oc || bsz[2] < 4ull * o->oc)
				ERR("op %d: conv %ux%u s%u oc %u ic %u with blobs of %llu/%llu/%llu bytes", i, o->kh, o->kw, o->stride, o->oc, o->ic,
				    (unsigned long long)bsz[0], (unsigned long long)bsz[1], (unsigned long long)bsz[2]);
			o->w = bp[0], o->B = bp[1], o->Fl = bp[2];
			if (o->act == A_QSUM) {		/* T > 0 and < 2^26 (the engine keeps 26 bits), post 0 or 256 bytes */
				if (bsz[2] != 4ull * o->oc || bsz[1] != 4ull * o->oc || (bp[3] && bsz[3] != 256))
					ERR("op %d: QSUM blobs of %llu/%llu/%llu bytes", i, (unsigned long long)bsz[1], (unsigned long long)bsz[2],
					    (unsigned long long)bsz[3]);
				o->T = (const int32_t *)(const void *)bp[2], o->post = bp[3];
				for (uint32_t c = 0; c < o->oc; c++)
					if (o->T[c] < 1 || o->T[c] >= (1 << 26))
						ERR("op %d: QSUM divisor %d out of range", i, (int)o->T[c]);
			}
			const char *e = conv_error(m, o);

			if (e)
				ERR("op %d: %s", i, e);
			if (o->act == A_SILU)
				nna_silu_load(&o->tb, bp[3]);
			else if (o->act == A_SILU_LUT)
				o->lut = bp[3];
			int rec = rec_alloc();

			if (rec < 0)
				ERR("more than %d convs alive in the process (nnaeng's W cache)", NNA_MAXREC);
			o->has_rec = 1, o->wbytes = (long)bsz[0], o->wblob = bi[0];
			o->nd = (struct nna_node){ .rec = rec, .oc = (int)o->oc, .ic = (int)o->ic, .kh = (int)o->kh,
						   .kw = (int)o->kw, .stride = (int)o->stride, .pad = (int)o->pad,
						   .padval = o->padval, .pad_x = o->attr[0], .dw = o->groups > 1, .wq = (int8_t *)(uintptr_t)o->w };
			long ns = tpx(&m->t[o->out[0]]) * (long)o->oc;

			/* a stem-like conv (few input channels, kh*kw*ic <= 32): the engine would use 3 of 32 lanes per
			 * tap; as one 1x1 tap over 32-byte im2col pixels it uses kh*kw*ic of them (same exact sums) */
			if (o->groups == 1 && o->kh * o->kw > 1 && o->kh * o->kw * o->ic <= 32) {
				int n = (int)(o->kh * o->kw * o->ic);

				o->w2 = malloc((size_t)o->oc * (size_t)n);
				if (!o->w2)
					ERR("out of memory");
				for (uint32_t t = 0; t < o->kh * o->kw; t++)
					for (uint32_t c = 0; c < o->oc; c++)
						for (uint32_t k = 0; k < o->ic; k++)
							o->w2[(long)c * n + t * o->ic + k] = ((const int8_t *)o->w)[((long)t * o->oc + c) * o->ic + k];
				o->nd.kh = o->nd.kw = 1, o->nd.stride = 1, o->nd.pad = 0, o->nd.pad_x = 0, o->nd.ic = n;
				o->nd.wq = o->w2, o->im2col = 1;
				if (tpx(&m->t[o->out[0]]) * 32 > m->cols_max)
					m->cols_max = tpx(&m->t[o->out[0]]) * 32;
			}

			if (ns > m->smax)
				m->smax = ns;
		} else if (o->type != T_SLICE && o->type != T_CONCAT && o->type != T_AVGPOOL && o->type != T_ADD &&
			   o->type != T_MAXPOOL && o->type != T_RESIZE) {
			ERR("op %d: type %u", i, o->type);
		} else {
			const char *e = copy_op_error(m, o);

			if (e)
				ERR("op %d: %s", i, e);
		}
	}
	if (!(m->lut = malloc(NNA_SILU_LUT)))
		ERR("out of memory");
	compute_tensor_ranges(m);
	mx_eager(m);
	pix32_select(m);
	plan_concat_alias(m);
	if (plan_arena(m))
		ERR("out of memory");
	if (m->cols_max && !(m->cols = calloc(1, (size_t)m->cols_max)))
		ERR("out of memory");
	if (m->smax && !(m->S = malloc(sizeof(int32_t) * (size_t)m->smax)))
		ERR("out of memory");
	if (!(m->wref = calloc((size_t)nb + 1, sizeof(int))))
		ERR("out of memory");
	for (int i = 0; i < m->no; i++)
		if (m->op[i].type == T_CONV && m->op[i].w)
			m->wref[m->op[i].wblob]++;
	return m;
fail:
	ogx_free(m);
	return NULL;
}

int ogx_ntensors(const struct ogx *m) { return m->nt; }
long ogx_tensor_bytes(const struct ogx *m, int t) { return m->t[t].bytes; }
const uint8_t *ogx_tensor(const struct ogx *m, int t) { return m->t[t].data; }

/* the CPU reference: sums of int8 w * uint8 raw code, padding = padval, S[oy][ox][oc] */

/* the mxu2 engine's tables, built at load so the first frame does not pay for them (no effect on any byte) */
static int mx_silu_tables(struct ogx *m, struct oop *o)
{
	int need_lut = !CONV_HAVE_MXU2 || (o->groups != 1 && o->lutc_amul == 0.0f) || (o->groups == 1 && (o->oc & 7) != 0);

	if (o->lutc_ok) {
		if (need_lut && !o->lutc) {
			if (!(o->lutc = malloc(NNA_SILU_LUT)))
				return -1;
			nna_silu_lut(&o->tb, o->lutc), o->lutc_own = 1;
		}
		return 0;
	}
	if (!o->silu_v_ok)
		mx2_silu_prepare(&o->silu_v, o->tb.y, o->tb.dy), o->silu_v_ok = 1;
	/* yoloxn: 111 SiLU-act convs, 13 distinct tables: an identical table shares fit / LUT of the first op that built it */
	for (struct oop *p = m->op; p < o; p++)
		if (p->type == T_CONV && p->act == A_SILU && p->lutc_ok && !memcmp(&p->tb, &o->tb, sizeof o->tb)) {
			o->lutc = p->lutc, o->lutc_amul = p->lutc_amul, o->lutc_anc = p->lutc_anc, o->lutc_ok = 1;
			need_lut = !CONV_HAVE_MXU2 || (o->groups != 1 && o->lutc_amul == 0.0f) || (o->groups == 1 && (o->oc & 7) != 0);
			if (need_lut && !o->lutc) {
				if (!(o->lutc = malloc(NNA_SILU_LUT)))
					return -1;
				nna_silu_lut(&o->tb, o->lutc), o->lutc_own = 1;
			}
			return 0;
		}
	uint8_t *tmp = m->lut;

	if (!tmp)
		return -1;
	nna_silu_lut(&o->tb, tmp), o->lutc_ok = 1;
	int same_dy = 1;

	for (int i = 1; i < 32; i++)	/* only a table of one slope (yoloxn ReLU / linear: 102 of 111 convs) can fit */
		if (o->tb.dy[i] != o->tb.dy[0]) {
			same_dy = 0;
			break;
		}
	if (same_dy)
		o->lutc_amul = mx2_fit_requant(tmp, o->tb.dy[0], &o->lutc_anc);
	need_lut = !CONV_HAVE_MXU2 || (o->groups != 1 && o->lutc_amul == 0.0f) || (o->groups == 1 && (o->oc & 7) != 0);
	if (need_lut) {
		if (!(o->lutc = malloc(NNA_SILU_LUT)))
			return -1;
		memcpy(o->lutc, tmp, NNA_SILU_LUT), o->lutc_own = 1;
	}
	return 0;
}

static void mx_eager(struct ogx *m)
{
	if (!g_mxu2)
		return;
	for (int i = 0; i < m->no; i++) {
		struct oop *o = &m->op[i];

		if (o->type == T_CONV && o->act == A_SILU)
			mx_silu_tables(m, o);
		if (o->type == T_CONV && o->act == A_QSUM && o->groups == 1 && !o->qs_v_ok) {
			int xlo, xhi;

			conv_xrange(m, o, &xlo, &xhi);
			if (!mx2_qsum_prepare(&o->qs_v, (const int8_t *)o->w, (int)(o->kh * o->kw), (int)o->oc, (int)o->ic, o->B, o->T, o->post, xlo, xhi))
				o->qs_v_ok = 1;
		}
		if (o->type == T_CONV && o->groups == 1 && !o->mx_state)
			o->mx_state = mx2_prepare(&o->mx, (const int8_t *)o->w, (int)o->kh, (int)o->kw, (int)o->oc, (int)o->ic) ? -1 : 1;
		else if (o->type == T_ADD && o->attr[3] > 0) {
			if (!o->add_state)
				o->add_state = mx2_add_fit(&o->add, o->attr[0], o->attr[1], o->attr[2], o->attr[3]) ? 1 : -1;
			if (o->add_state < 0 && !o->addlut && (o->addlut = malloc(65536)))
				nna_add_lut(o->attr[0], o->attr[1], o->attr[2], o->attr[3], o->addlut), o->addlut_ok = 1;
		}
	}
}	/* dense convs through conv_mxu2 (nn.c: the mxu2 engines) */

void ogx_use_mxu2(int on) { g_mxu2 = on; }

/* conv_mxu2 for a dense conv on the CPU engine: 0 done (sums in m->S), -1 not possible (use conv_cpu) */
static int conv_mx(struct ogx *m, struct oop *o, const uint8_t *in, int H, int W, int ps, uint8_t *fused_q, int yqps, const uint8_t *flut, int qsum)
{
	if (!g_mxu2)
		return -1;
	if (o->groups != 1 && fused_q && (flut || (o->act == A_SILU && o->lutc_amul != 0.0f) || qsum) && !o->dw_state) {
		int xlo = 0, xhi = 255;

		if (qsum)
			conv_xrange(m, o, &xlo, &xhi);
		o->dw_state = o->groups == o->oc && o->ic == 1 &&
			      !(qsum ? mx2_dw_prepare_qsum(&o->dw, (const int8_t *)o->w, (int)o->kh, (int)o->kw, (int)o->oc, o->B, o->T, o->post, xlo, xhi) :
				       mx2_dw_prepare(&o->dw, (const int8_t *)o->w, (int)o->kh, (int)o->kw, (int)o->oc, o->B, o->Fl)) ? 1 : -1;
	}
	if (o->groups != 1 && fused_q && (flut || (o->act == A_SILU && o->lutc_amul != 0.0f) || qsum) && o->dw_state > 0) {
		o->dw.amul = !qsum && o->act == A_SILU ? o->lutc_amul : 0.0f, o->dw.anc = o->lutc_anc;
		mx2_dw_lut(&o->dw, (int)o->stride, (int)o->pad, o->attr[0], o->padval, in, H, W, ps, qsum ? o->post : flut, fused_q, yqps);
		return 1;
	}
	if (o->groups != 1) {
		mx2_dw((const int8_t *)o->w, (int)o->kh, (int)o->kw, (int)o->stride, (int)o->pad, o->attr[0], o->padval, (int)o->oc, in, H, W, ps, m->S);
		return 0;
	}
	if (!o->mx_state)
		o->mx_state = mx2_prepare(&o->mx, (const int8_t *)o->w, (int)o->kh, (int)o->kw, (int)o->oc, (int)o->ic) ? -1 : 1;
	if (o->mx_state < 0)
		return -1;
	size_t need = mx2_scratch_bytes(&o->mx, (int)o->oc);

	if (need > m->mx_bytes) {
		void *p = realloc(m->mx_scratch, need);

		if (!p)
			return -1;
		m->mx_scratch = p, m->mx_bytes = need;
	}
	if (fused_q && o->act == A_HEAD && !o->mx.wi16)
		fused_q = NULL;		/* head fuse not executable: fall through to the sums + mx2_head path */
	if (fused_q) {		/* the table requant fused into the strip loop: no S through memory */
		if (qsum && !o->qs_v_ok) {
			int xlo, xhi;

			conv_xrange(m, o, &xlo, &xhi);
			if (!mx2_qsum_prepare(&o->qs_v, (const int8_t *)o->w, (int)(o->kh * o->kw), (int)o->oc, (int)o->ic, o->B, o->T, o->post, xlo, xhi))
				o->qs_v_ok = 1;
		}
		struct mx2rq rq = {
			o->B, o->Fl, flut, qsum, o->T, o->post,
			o->act == A_SILU ? o->lutc_amul : 0.0f, o->lutc_anc,
			(o->act == A_SILU && o->silu_v_ok) ? &o->silu_v : NULL,
			(qsum && o->qs_v_ok) ? &o->qs_v : NULL,
			o->act == A_HEAD,
		};

		mx2_conv_lut(&o->mx, (int)o->kh, (int)o->kw, (int)o->stride, (int)o->pad, o->attr[0], o->padval, (int)o->oc, (int)o->ic, in, H,
			     W, ps, &rq, fused_q, yqps, m->mx_scratch);
		return 1;
	}
	mx2_conv(&o->mx, (int)o->kh, (int)o->kw, (int)o->stride, (int)o->pad, o->attr[0], o->padval, (int)o->oc, (int)o->ic, in, H, W, ps,
		 m->S, m->mx_scratch);
	return 0;
}

static void conv_cpu(const struct oop *o, const uint8_t *in, int H, int W, int ps, int32_t *S)
{
	int OH = (H + 2 * (int)o->pad + o->attr[0] - (int)o->kh) / (int)o->stride + 1;
	int OW = (W + 2 * (int)o->pad + o->attr[0] - (int)o->kw) / (int)o->stride + 1;

	for (int oy = 0; oy < OH; oy++)
		for (int ox = 0; ox < OW; ox++) {
			int32_t *acc = &S[((long)oy * OW + ox) * (int)o->oc];

			memset(acc, 0, sizeof(int32_t) * o->oc);
			for (uint32_t ky = 0; ky < o->kh; ky++)
				for (uint32_t kx = 0; kx < o->kw; kx++) {
					int iy = oy * (int)o->stride + (int)ky - (int)o->pad;
					int ix = ox * (int)o->stride + (int)kx - (int)o->pad;
					const int8_t *wr = (const int8_t *)o->w + ((long)ky * o->kw + kx) * o->oc * o->ic;

					if (o->groups > 1) {	/* depthwise: w [ky][kx][oc] */
						for (uint32_t c = 0; c < o->oc; c++) {
							int px = iy < 0 || iy >= H || ix < 0 || ix >= W ?
								 o->padval : in[((long)iy * W + ix) * ps + (int)c];

							acc[c] += wr[c] * px;
						}
						continue;
					}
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

static int dimh(const struct otensor *t) { return (int)t->dims[t->rank - 3]; }
static int dimw(const struct otensor *t) { return (int)t->dims[t->rank - 2]; }
static int dimc(const struct otensor *t) { return (int)t->dims[t->rank - 1]; }

#define BAD(fmt, ...) do { fprintf(stderr, "ogx: op %d: " fmt "\n", i, __VA_ARGS__); return -1; } while (0)

/* the fused-requant description of a conv (0), or -1 when this conv/engine goes through the sums */
static int fused_rq(struct ogx *m, struct oop *o, const struct nna_be *be, struct otensor *y, struct nna_rq *rq)
{
	(void)be;
	memset(rq, 0, sizeof(*rq));
	rq->B = o->B, rq->Fl = o->Fl;
	if (o->act == A_QSUM) {		/* the NNA requantizes: BT rows B[32] | T[32] per 32-channel block, padding T = 1 */
		int nob = ((int)o->oc + 31) / 32;

		if (!o->bt) {
			if (!(o->bt = calloc((size_t)nob, 64 * sizeof(int32_t))))
				return -1;
			for (int b = 0; b < nob; b++)
				for (int c = 0; c < 32; c++) {
					int k = 32 * b + c;

					o->bt[64 * b + c] = k < (int)o->oc ? o->B[k] : 0;
					o->bt[64 * b + 32 + c] = k < (int)o->oc ? o->T[k] : 1;
				}
		}
		rq->q = y->data, rq->ps = (int)y->ps, rq->bt = o->bt, rq->post = o->post;
		return 0;
	}
	if (o->act == A_HEAD)
		rq->f = (float *)(void *)y->data;
	else
		rq->q = y->data, rq->ps = (int)y->ps;
#ifdef ONNA_MXU3
	if (o->act == A_SILU_LUT)
		goto lut;		/* an exact-LUT conv has no MXU3 requant */
	if (!o->vrq) {
		int nob = ((int)o->oc + 31) / 32;

		if (posix_memalign((void **)&o->vrq, 64, sizeof(struct nna_vrq) * (size_t)nob))
			return -1;
		for (int ob = 0; ob < nob; ob++) {
			struct nna_vrq *v = &o->vrq[ob];

			memset(v, 0, sizeof(*v));
			for (int h = 0; h < 2; h++)
				for (int c = 0; c < 16; c++)
					if (32 * ob + 16 * h + c < (int)o->oc) {
						v->B[h][c] = o->B[32 * ob + 16 * h + c];
						v->Fl[h][c] = o->Fl[32 * ob + 16 * h + c];
					}
			if ((int)o->oc - 32 * ob == 16)		/* paired pixels use half 0's numbers twice */
				for (int c = 0; c < 16; c++)
					v->B[1][c] = v->B[0][c], v->Fl[1][c] = v->Fl[0][c];
			if (o->act == A_SILU)
				v->tb = o->tb;
			v->wide = o->oc == 16 && y->ps == 32;	/* the padded 16-channel layout: half 1 packs at byte 32 */
		}
	}
	rq->vrq = o->vrq;
	if ((uintptr_t)y->data & 63)
		return -1;
	if (be->direct)
		return 0;
lut:
#endif
	if (o->act == A_SILU_LUT) {
		rq->lut = o->lut;
	} else if (o->act == A_SILU) {
		nna_silu_lut(&o->tb, m->lut);
		rq->lut = m->lut;
	}
	return 0;
}

/* -c after a fused conv: m->S holds the CPU sums; requantize them and compare with y */
static int requant_check(struct ogx *m, int i, const struct oop *o, long npx, const struct otensor *y)
{
	long bad = 0, n = npx * (long)o->oc;
	uint8_t *q = NULL;
	float *f = NULL;

	if (o->act == A_HEAD) {
		if (!(f = malloc(sizeof(float) * (size_t)n)))
			return -1;
		nna_head(m->S, (int)npx, (int)o->oc, o->B, o->Fl, f);
		bad = memcmp(f, y->data, sizeof(float) * (size_t)n) != 0;
	} else {
		if (!(q = malloc((size_t)n)))
			return -1;
		if (o->act == A_QSUM)
			nna_requant_qsum(m->S, (int)npx, (int)o->oc, o->B, o->T, o->post, q);
		else if (o->act == A_SILU_LUT)
			nna_requant_lut(m->S, (int)npx, (int)o->oc, o->B, o->Fl, o->lut, q);
		else
			nna_requant_silu(m->S, (int)npx, (int)o->oc, o->B, o->Fl, &o->tb, q);
		for (long k = 0; k < n; k++)
			bad += q[k] != y->data[(k / o->oc) * tps(y) + k % o->oc];
	}
	free(q), free(f);
	fprintf(stderr, "ogx: op %d: fused requant vs CPU: %ld %s\n", i, bad, o->act == A_HEAD ? "(1 = differs)" : "bytes differ");
	return bad ? -1 : 0;
}

static int run_conv(struct ogx *m, int i, const struct nna_be *be, int check)
{
	struct oop *o = &m->op[i];
	struct otensor *x = &m->t[o->in[0]], *y = &m->t[o->out[0]];
	int H = dimh(x), W = dimw(x), C = dimc(x);
	int OH = (H + 2 * (int)o->pad + o->attr[0] - (int)o->kh) / (int)o->stride + 1;
	int OW = (W + 2 * (int)o->pad + o->attr[0] - (int)o->kw) / (int)o->stride + 1;
	long npx = (long)OH * OW, want = npx * (long)(y->ps ? (int)y->ps : (int)o->oc) * (o->act == A_HEAD ? 4 : 1);
	int oh, ow;
	struct nna_rq rq;

	if (y->dtype != (o->act == A_HEAD ? 3 : 0))
		BAD("conv output dtype %d for act %u", y->dtype, o->act);

	if (C != (o->groups > 1 ? (int)o->oc : (int)o->ic) || want != y->bytes || OH != dimh(y) || OW != dimw(y))
		BAD("conv shape: C %d vs ic %u, out %dx%d vs %dx%d, %ld vs %ld bytes", C, o->ic, OH, OW, dimh(y), dimw(y),
		    want, y->bytes);
	const uint8_t *src = x->data;
	int xps = tps(x);
	int sH = H, sW = W, sC = C, sps = xps;

	if (be && o->im2col) {		/* im2col: pixel (oy, ox) = its window, taps (ky, kx) major, channel minor, padval outside */
		int n = (int)(o->kh * o->kw * o->ic);

		int kwc = (int)o->kw * C;

		for (int oy = 0; oy < OH; oy++) {
			int y0 = oy * (int)o->stride - (int)o->pad;
			int rows_in = y0 >= 0 && y0 + (int)o->kh <= H;

			for (int ox = 0; ox < OW; ox++) {
				uint8_t *d = m->cols + ((long)oy * OW + ox) * 32;
				int x0 = ox * (int)o->stride - (int)o->pad;

				if (rows_in && x0 >= 0 && x0 + (int)o->kw <= W) {	/* interior: one contiguous run of kw*C bytes per tap row */
					const uint8_t *sp = x->data + ((long)y0 * W + x0) * C;

					for (int ky = 0; ky < (int)o->kh; ky++, sp += (long)W * C, d += kwc) {
						if (kwc == 9) {
							d[0] = sp[0], d[1] = sp[1], d[2] = sp[2], d[3] = sp[3], d[4] = sp[4];
							d[5] = sp[5], d[6] = sp[6], d[7] = sp[7], d[8] = sp[8];
						} else {
							memcpy(d, sp, (size_t)kwc);
						}
					}
					d -= (long)kwc * (int)o->kh;
				} else {
					for (int ky = 0; ky < (int)o->kh; ky++)
						for (int kx = 0; kx < (int)o->kw; kx++) {
							int iy = y0 + ky, ix = x0 + kx;

							if (iy < 0 || iy >= H || ix < 0 || ix >= W)
								memset(d + (ky * (int)o->kw + kx) * C, o->padval, (size_t)C);
							else
								memcpy(d + (ky * (int)o->kw + kx) * C, x->data + ((long)iy * W + ix) * C, (size_t)C);
						}
				}
				memset(d + n, 0, (size_t)(32 - n));
			}
		}
		src = m->cols, sH = OH, sW = OW, sC = n, sps = 32;
	}
	int mxr;
	const uint8_t *flut = NULL;
	uint8_t *fq = NULL;
	int qsum = 0;
	int yqps = y->view_parent >= 0 ? (int)y->view_ps : 0;

	if (!be && g_mxu2 && !getenv("OGX_NOFUSE")) {	/* conv + table requant in one strip loop */
		int fuse_ok = 0;

		if (o->act == A_SILU_LUT) {
			flut = o->lut, fuse_ok = 1;
		} else if (o->act == A_SILU && !mx_silu_tables(m, o)) {
			flut = o->lutc;
			fuse_ok = flut != NULL || o->lutc_amul != 0.0f || (o->groups == 1 && o->silu_v_ok && (o->oc & 7) == 0);
		} else if (o->act == A_QSUM) {	/* the integer requant on the vector path, when 4 S + B provably fits 32 bits */
			if (!o->qs_state)
				o->qs_state = mx2_qsum_safe((const int8_t *)o->w, (int)(o->kh * o->kw), (int)o->oc, o->groups > 1 ? 1 : (int)o->ic, o->B, o->T) ? 1 : -1;
			qsum = o->qs_state > 0, fuse_ok = qsum;
		} else if (o->act == A_HEAD && o->groups == 1 && !yqps && (o->oc % 16) == 0 &&
			   o->kh == 1 && o->kw == 1 && o->stride == 1 && o->pad == 0 &&
			   xps == (int)o->ic && (o->ic % 16) == 0) {
			fuse_ok = 1;		/* the f32 head output straight from the registers: no sums through memory */
		}
		if (fuse_ok && !y->ps)
			fq = y->data;
		else
			flut = NULL, qsum = 0;
	}
	if (be && !fused_rq(m, o, be, y, &rq)) {
		/* fused: the engine requantizes as it reads the sums back (y is written by nna_conv) */
		if (nna_conv(be, src, sH, sW, sC, sps, &o->nd, NULL, &rq, &oh, &ow) || oh != OH || ow != OW)
			BAD("nna_conv (fused) failed (%dx%d in)", H, W);
		if (!check)
			return 0;
		conv_cpu(o, x->data, H, W, xps, m->S);
		return requant_check(m, i, o, npx, y);
	}
	if (y->ps)
		BAD("%s", "padded 16-channel output but the conv is not fused");
	if (be) {
		if (nna_conv(be, src, sH, sW, sC, sps, &o->nd, m->S, NULL, &oh, &ow) || oh != OH || ow != OW)
			BAD("nna_conv failed (%dx%d in)", H, W);
		if (check) {
			int32_t *ref = malloc(sizeof(int32_t) * (size_t)(npx * o->oc));
			long bad = 0;

			if (!ref)
				return -1;
			conv_cpu(o, x->data, H, W, xps, ref);
			for (long k = 0; k < npx * (long)o->oc; k++)
				bad += ref[k] != m->S[k];
			free(ref);
			fprintf(stderr, "ogx: op %d: conv %dx%d/%u %d->%u (%dx%d): engine sums vs CPU: %ld of %ld differ\n", i,
				o->kh, o->kw, o->stride, C, o->oc, H, W, bad, npx * (long)o->oc);
			if (bad)
				return -1;
		}
	} else if ((mxr = conv_mx(m, o, x->data, H, W, xps, fq, yqps, flut, qsum)) >= 0) {
		if (mxr == 1) {		/* fused: -c recomputes sums with conv_cpu, requantizes with the portable function and compares bytes */
			if (!check)
				return 0;
			int32_t *ref = malloc(sizeof(int32_t) * (size_t)(npx * o->oc));
			uint8_t *rq8 = malloc((size_t)(npx * o->oc));
			long bad = 0;
			int qs = yqps ? yqps : (int)o->oc;

			if (!ref || !rq8)
				return free(ref), free(rq8), -1;
			conv_cpu(o, x->data, H, W, xps, ref);
			if (o->act == A_HEAD) {	/* the f32 output: compare elementwise against the portable head */
				float *f = malloc(sizeof(float) * (size_t)(npx * o->oc));
				long badf = 0;

				if (!f)
					return free(ref), free(rq8), -1;
				nna_head(ref, (int)npx, (int)o->oc, o->B, o->Fl, f);
				for (long k = 0; k < npx * (long)o->oc; k++)
					badf += f[k] != ((float *)(void *)y->data)[k];
				free(f), bad += badf;
			} else {
				if (o->act == A_QSUM)
					nna_requant_qsum_ref(ref, (int)npx, (int)o->oc, o->B, o->T, o->post, rq8);
				else if (o->act == A_SILU_LUT)
					nna_requant_lut(ref, (int)npx, (int)o->oc, o->B, o->Fl, o->lut, rq8);
				else
					nna_requant_silu(ref, (int)npx, (int)o->oc, o->B, o->Fl, &o->tb, rq8);
				for (long p = 0; p < npx; p++)
					for (uint32_t c = 0; c < o->oc; c++)
						bad += rq8[p * (long)o->oc + c] != y->data[p * qs + c];
			}
			free(ref), free(rq8);
			fprintf(stderr, "ogx: op %d: conv %dx%d/%u %d->%u (%dx%d): mxu2 fused conv+requant vs CPU: %ld of %ld bytes differ\n", i,
				o->kh, o->kw, o->stride, C, o->oc, H, W, bad, npx * (long)o->oc);
			return bad ? -1 : 0;
		}
		if (check) {
			int32_t *ref = malloc(sizeof(int32_t) * (size_t)(npx * o->oc));
			long bad = 0;

			if (!ref)
				return -1;
			conv_cpu(o, x->data, H, W, xps, ref);
			for (long k = 0; k < npx * (long)o->oc; k++)
				bad += ref[k] != m->S[k];
			free(ref);
			fprintf(stderr, "ogx: op %d: conv %dx%d/%u %d->%u (%dx%d): mxu2 sums vs CPU: %ld of %ld differ\n", i,
				o->kh, o->kw, o->stride, C, o->oc, H, W, bad, npx * (long)o->oc);
			if (bad)
				return -1;
		}
	} else {
		conv_cpu(o, x->data, H, W, xps, m->S);
	}
	double tq = m->ms ? now_ms() : 0;
	uint8_t *dst = y->data;

	if (yqps > 0 && !(dst = malloc((size_t)(npx * o->oc))))
		return -1;
	if (o->act == A_QSUM)
		nna_requant_qsum(m->S, (int)npx, (int)o->oc, o->B, o->T, o->post, dst);
	else if (o->act == A_SILU_LUT && g_mxu2)
		mx2_requant_lut(m->S, (int)npx, (int)o->oc, o->B, o->Fl, o->lut, dst);
	else if (o->act == A_SILU_LUT)
		nna_requant_lut(m->S, (int)npx, (int)o->oc, o->B, o->Fl, o->lut, dst);
	else if (o->act == A_SILU && g_mxu2 && !mx_silu_tables(m, o) && o->lutc) {
		mx2_requant_fit(m->S, (int)npx, (int)o->oc, o->B, o->Fl, o->lutc, o->lutc_amul, o->lutc_anc, dst);
	} else if (o->act == A_SILU)
		nna_requant_silu(m->S, (int)npx, (int)o->oc, o->B, o->Fl, &o->tb, dst);
	else if (g_mxu2)
		mx2_head(m->S, (int)npx, (int)o->oc, o->B, o->Fl, (float *)(void *)dst);
	else
		nna_head(m->S, (int)npx, (int)o->oc, o->B, o->Fl, (float *)(void *)dst);
	if (yqps > 0) {
		mx2_copy_rows(y->data, yqps, dst, (int)o->oc, (int)o->oc, npx);
		free(dst);
	}
	if (m->ms)
		m->rq_ms += now_ms() - tq;
	return 0;
}

static int run_copy(struct ogx *m, int i, const struct nna_be *be, int check)
{
	struct oop *o = &m->op[i];
	struct otensor *y = &m->t[o->out[0]];
	long npx = tpx(y);

	(void)be, (void)check;
	int YC = dimc(y);

	if (o->type == T_SLICE) {
		const struct otensor *x = &m->t[o->in[0]];
		int XC = dimc(x);

		if (tpx(x) != npx || o->attr[0] < 0 || o->attr[1] != YC || o->attr[0] + o->attr[1] > XC)
			BAD("slice %d+%d of %d channels into %d", o->attr[0], o->attr[1], XC, YC);
		if (g_mxu2 && !be)
			mx2_copy_rows(y->data, YC, x->data + o->attr[0], tps(x), YC, npx);
		else
			for (long p = 0; p < npx; p++)
				memcpy(y->data + p * YC, x->data + p * tps(x) + o->attr[0], (size_t)YC);
	} else if (o->type == T_CONCAT) {
		int off = 0;

		for (uint32_t k = 0; k < o->nin; k++) {
			const struct otensor *x = &m->t[o->in[k]];
			int XC = dimc(x);

			if (tpx(x) != npx || off + XC > YC)
				BAD("concat input %u (%d channels at %d of %d)", k, XC, off, YC);
			if (x->view_parent == (int)o->out[0] && x->view_ch_off == (uint32_t)off) {
				off += XC;
				continue;
			}
			if (g_mxu2 && !be)
				mx2_copy_rows(y->data + off, YC, x->data, tps(x), XC, npx);
			else
				for (long p = 0; p < npx; p++)
					memcpy(y->data + p * YC + off, x->data + p * tps(x), (size_t)XC);
			off += XC;
		}
		if (off != YC)
			BAD("concat channels %d vs %d", off, YC);
	} else if (o->type == T_ADD) {		/* the NNA's QSUM add; attr = wA, wB, B, T */
		const struct otensor *a = &m->t[o->in[0]], *b = &m->t[o->in[1]];

		if (o->nin != 2 || a->bytes != y->bytes || b->bytes != y->bytes || o->attr[3] <= 0)
			BAD("add: %ld, %ld -> %ld bytes, T %d", a->bytes, b->bytes, y->bytes, o->attr[3]);
#ifdef ONNA_MXU3
		if (be && be->direct) {		/* the CPU's own MXU3: bit-identical to nna_add_ref (vaddtest) */
			nna_vadd(a->data, b->data, (int)y->bytes, o->attr[0], o->attr[1], o->attr[2], o->attr[3], y->data);
			if (check) {
				uint8_t *ref = malloc((size_t)y->bytes);
				long bad = 0;

				if (!ref)
					return -1;
				nna_add_ref(a->data, b->data, (int)y->bytes, o->attr[0], o->attr[1], o->attr[2], o->attr[3], ref);
				for (long k = 0; k < y->bytes; k++)
					bad += ref[k] != y->data[k];
				free(ref);
				fprintf(stderr, "ogx: op %d: vector add vs reference: %ld bytes differ\n", i, bad);
				if (bad)
					return -1;
			}
		} else
#endif
		if (g_mxu2 && !be) {
			if (!o->add_state)
				o->add_state = mx2_add_fit(&o->add, o->attr[0], o->attr[1], o->attr[2], o->attr[3]) ? 1 : -1;
			if (o->add_state > 0) {
				mx2_add_apply(&o->add, a->data, b->data, (int)y->bytes, y->data);
			} else if (o->addlut || (o->addlut = malloc(65536))) {
				if (!o->addlut_ok)
					nna_add_lut(o->attr[0], o->attr[1], o->attr[2], o->attr[3], o->addlut), o->addlut_ok = 1;
				nna_add_apply(a->data, b->data, (int)y->bytes, o->addlut, y->data);
			} else {
				nna_add_ref(a->data, b->data, (int)y->bytes, o->attr[0], o->attr[1], o->attr[2], o->attr[3], y->data);
			}
		} else
		nna_add_ref(a->data, b->data, (int)y->bytes, o->attr[0], o->attr[1], o->attr[2], o->attr[3], y->data);
	} else if (o->type == T_MAXPOOL) {	/* 5x5 stride 1 pad 2, padding never wins: nna_maxpool5 */
		const struct otensor *x = &m->t[o->in[0]];

		if (o->kh != 5 || o->kw != 5 || o->stride != 1 || o->pad != 2 || x->bytes != y->bytes)
			BAD("maxpool %ux%u s%u p%u (only 5x5/1 pad 2)", o->kh, o->kw, o->stride, o->pad);
		if (g_mxu2) {	/* the column pass goes through the model's conv scratch (no conv runs during a pool) */
			size_t need = x->bytes;

			if (need > m->mx_bytes) {
				void *p = realloc(m->mx_scratch, need);

				if (p)
					m->mx_scratch = p, m->mx_bytes = need;
			}
			if (need <= m->mx_bytes && !mx2_maxpool5(x->data, dimh(x), dimw(x), dimc(x), m->mx_scratch, y->data))
				return 0;
		}
		nna_maxpool5(x->data, dimh(x), dimw(x), dimc(x), y->data);
	} else if (o->type == T_RESIZE) {	/* nearest x2 (asymmetric, floor) */
		const struct otensor *x = &m->t[o->in[0]];

		if (o->attr[0] != 2 || dimc(x) != YC || 4 * x->bytes != y->bytes)
			BAD("resize x%d: %ld -> %ld bytes", o->attr[0], x->bytes, y->bytes);
		nna_upsample2(x->data, dimh(x), dimw(x), dimc(x), y->data);
	} else {			/* average pool, no padding: q = (sum + n/2) / n, integer */
		const struct otensor *x = &m->t[o->in[0]];
		int H = dimh(x), W = dimw(x), C = dimc(x), k = (int)o->kh, s = (int)o->stride;
		int OH = (H - k) / s + 1, OW = (W - (int)o->kw) / s + 1, n = k * (int)o->kw;

		if (o->pad || OH != dimh(y) || OW != dimw(y) || C != YC)
			BAD("avgpool %dx%d s%d: %dx%d -> %dx%d", k, o->kw, s, H, W, dimh(y), dimw(y));
		/* the sum is non-negative, so a power-of-two n is a shift (no integer divide per byte) */
		int sh = n == 1 ? 0 : n == 2 ? 1 : n == 4 ? 2 : n == 8 ? 3 : n == 16 ? 4 : -1;

		int acc[1024];

		if (g_mxu2 && !mx2_avgpool(x->data, H, W, C, k, (int)o->kw, s, y->data))
			return 0;
		if (C > 1024)
			BAD("avgpool with %d channels (max 1024)", C);
		for (int oy = 0; oy < OH; oy++)
			for (int ox = 0; ox < OW; ox++) {
				uint8_t *yo = y->data + ((long)oy * OW + ox) * C;

				for (int c = 0; c < C; c++)
					acc[c] = n / 2;
				for (int ky = 0; ky < k; ky++)
					for (int kx = 0; kx < (int)o->kw; kx++) {	/* channels innermost: contiguous reads */
						const uint8_t *xp = x->data + (((long)oy * s + ky) * W + ox * s + kx) * C;

						for (int c = 0; c < C; c++)
							acc[c] += xp[c];
					}
				for (int c = 0; c < C; c++)
					yo[c] = (uint8_t)(sh >= 0 ? acc[c] >> sh : acc[c] / n);
			}
	}
	return 0;
}

static double now_ms(void)
{
	struct timespec ts;

	clock_gettime(CLOCK_MONOTONIC, &ts);
	return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

int ogx_timing(struct ogx *m, int on)
{
	free(m->ms);
	m->rq_ms = 0;
	m->ms = on ? calloc((size_t)m->no, sizeof(double)) : NULL;
	m->runs = 0;
	return on && !m->ms ? -1 : 0;
}

int ogx_nops(const struct ogx *m) { return m->no; }

double ogx_op_info(const struct ogx *m, int i, int *type, int *act, int *oc)
{
	*type = (int)m->op[i].type, *act = (int)m->op[i].act, *oc = (int)m->op[i].oc;
	return m->ms && m->runs ? m->ms[i] / m->runs : 0;
}

void ogx_arena_info(const struct ogx *m, long *arena, long *sum) { *arena = m->arena_bytes, *sum = m->sum_bytes; }

/* Once a conv has run on the NNA its weights sit in nnaeng's W cache in the engine's own layout, and the NNA
 * path never reads its raw int8 blob again (the requant uses B/Fl/T/tables, which stay). During the first NNA
 * run (no -c) each conv's blob pages are unmapped right after the conv, once no later conv shares the blob, so
 * the raw weights and the cache never coexist in full (yoloxt: 4.4 of 4.9 MB); the im2col copies are freed too.
 * As onnaq does after its first frame (thingino-ai #77). A stray read afterwards faults instead of seeing zeros.
 * Afterwards only NNA runs without -c are allowed; OGX_KEEP_W=1 keeps the weights. */
static void drop_op(struct ogx *m, struct oop *o)
{
	long pg = sysconf(_SC_PAGESIZE);

	if (o->type != T_CONV || !o->w || o->wdone || pg <= 0)
		return;
	o->wdone = 1, m->wdropped = 1;
	if (o->w2)
		m->wfreed += (long)o->oc * o->nd.ic, free(o->w2), o->w2 = NULL;
	o->nd.wq = NULL;	/* nnaeng serves this rec from its cache (nnaeng.c: a caller may drop wq) */
	if (--m->wref[o->wblob] == 0) {		/* no conv left that still needs this blob uploaded */
		uintptr_t a = ((uintptr_t)o->w + (uintptr_t)pg - 1) & ~((uintptr_t)pg - 1);	/* whole pages inside it */
		uintptr_t e = ((uintptr_t)o->w + (uintptr_t)o->wbytes) & ~((uintptr_t)pg - 1);

		if (e > a && !munmap((void *)a, e - a))
			m->wfreed += (long)(e - a);
	}
}

int ogx_run(struct ogx *m, const uint8_t *in, const struct nna_be *be, int check)
{
	int keep_w = getenv("OGX_KEEP_W") != NULL;

	if (m->wdropped && (!be || check)) {
		fprintf(stderr, "ogx: the raw weights were released after the first NNA run: CPU / -c runs need OGX_KEEP_W=1\n");
		return -1;
	}
	for (int t = 0; t < m->nt; t++)
		if (m->t[t].flags & 1) {
			memcpy(m->t[t].data, in, (size_t)m->t[t].bytes);
			break;
		}
	for (int i = 0; i < m->no; i++) {
		double t0 = m->ms ? now_ms() : 0;

		if ((m->op[i].type == T_CONV ? run_conv(m, i, be, check) : run_copy(m, i, be, check)))
			return -1;
		if (be && !check && keep_w == 0 && m->op[i].type == T_CONV)
			drop_op(m, &m->op[i]);
		if (m->ms)
			m->ms[i] += now_ms() - t0;
	}
	m->runs += m->ms != NULL;
	if (m->wdropped && !m->wreported && getenv("OGX_VERBOSE"))
		m->wreported = 1, fprintf(stderr, "ogx: released %ld KB of raw weights during the first NNA run\n", m->wfreed >> 10);
	return 0;
}

int ogx_is_output(const struct ogx *m, int t) { return m->t[t].flags & 2; }
int ogx_is_input(const struct ogx *m, int t) { return m->t[t].flags & 1; }

void ogx_tensor_info(const struct ogx *m, int t, char name[32], int *rank, int dims[6], int *dtype, float *scale, int *zp)
{
	const struct otensor *x = &m->t[t];

	memcpy(name, x->name, 32);
	*rank = (int)x->rank, *dtype = x->dtype, *scale = x->scale, *zp = x->zp;
	for (int i = 0; i < 6; i++)
		dims[i] = (int)x->dims[i];
}

/* mean ms per timed run spent in the requant stage of the convs (the rest of a conv is its sums) */
double ogx_requant_ms(const struct ogx *m) { return m->runs ? m->rq_ms / m->runs : 0; }
