/*
 * nn: see nn.h. Engine selection (moved here from ogxmain.c) and a thin wrapper over ogx.h.
 *
 * Copyright (C) 2026 Thingino Project
 * SPDX-License-Identifier: MIT
 */
#define _GNU_SOURCE	/* sched_setaffinity for the nna engine */
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "nn.h"
#include "ogx.h"
#ifdef ONNA_MXU3
#include "be_mxu3.h"
#endif
#ifdef ONNA_ORACLE
#include "be_oracle.h"
#endif

struct nn {
	struct ogx *m;
	int in, nout;		/* the input tensor, number of outputs */
};

#if defined(ONNA_ORACLE) || defined(ONNA_MXU3)
static struct nna_be g_be;
#endif
static struct nna_be *g_bp;
static volatile char g_lock;

static void lock(void)
{
	while (__atomic_test_and_set(&g_lock, __ATOMIC_ACQUIRE))
		sched_yield();
}

static void unlock(void) { __atomic_clear(&g_lock, __ATOMIC_RELEASE); }

int nn_engine_open(const char *eng, struct nna_be **be_out)
{
	struct nna_be *bp = NULL;

	if (!eng)
		eng = "cpu";
	if (!strcmp(eng, "oracle")) {
#ifdef ONNA_ORACLE
		memset(&g_be, 0, sizeof(g_be));
		nna_be_oracle(&g_be);
		bp = &g_be;
#else
		fprintf(stderr, "built without the oracle (make ORACLE=1 ogx)\n");
		return 1;
#endif
	} else if (!strcmp(eng, "nna")) {
#ifdef ONNA_MXU3
		/* as onnaq: NN instructions are SIGILL off CPU0; the ISP firmware thread must stay on CPU0
		 * too (a dual-core deadlock otherwise). rvd must NOT be running: two NNA users wedge the chip */
		cpu_set_t cs;

		CPU_ZERO(&cs);
		CPU_SET(0, &cs);
		if (sched_setaffinity(0, sizeof(cs), &cs)) {
			fprintf(stderr, "cannot pin to CPU0\n");
			return 1;
		}
		memset(&g_be, 0, sizeof(g_be));
		nna_be_mxu3(&g_be);
		nna_pin_isp_cpu0();
		bp = &g_be;
#else
		fprintf(stderr, "not a T41 build (make ogx-nna.mips)\n");
		return 1;
#endif
	} else if (strcmp(eng, "cpu")) {
		fprintf(stderr, "nn: unknown engine %s\n", eng);
		return 2;
	}
	g_bp = bp;
	if (be_out)
		*be_out = bp;
	return 0;
}

struct nn *nn_load_mem(const void *blob, size_t size)
{
	struct nn *h;
	int nin = 0;

	if (!blob || !size)
		return NULL;
	lock();
	h = calloc(1, sizeof(*h));
	h->m = h ? ogx_load(blob, (long)size) : NULL;
	if (h && h->m) {
		h->in = -1;
		for (int t = 0; t < ogx_ntensors(h->m); t++) {
			if (ogx_is_input(h->m, t))
				h->in = t, nin++;
			h->nout += ogx_is_output(h->m, t) != 0;
		}
		if (nin != 1 || h->nout < 1) {
			fprintf(stderr, "nn: model has %d inputs and %d outputs (this version: exactly one input, at least one output)\n", nin, h->nout);
			ogx_free(h->m);
			h->m = NULL;
		}
	}
	if (h && !h->m)
		free(h), h = NULL;
	unlock();
	return h;
}

struct nn *nn_load(const char *path)
{
	FILE *f = fopen(path, "rb");
	long n;
	uint8_t *b;
	struct nn *h;

	if (!f) {
		fprintf(stderr, "nn: cannot open %s\n", path);
		return NULL;
	}
	if (fseek(f, 0, SEEK_END) || (n = ftell(f)) <= 0 || fseek(f, 0, SEEK_SET) || !(b = malloc((size_t)n))) {
		fclose(f);
		fprintf(stderr, "nn: cannot read %s\n", path);
		return NULL;
	}
	if (fread(b, 1, (size_t)n, f) != (size_t)n) {
		fprintf(stderr, "nn: short read of %s\n", path);
		free(b), fclose(f);
		return NULL;
	}
	fclose(f);
	h = nn_load_mem(b, (size_t)n);
	free(b);
	return h;
}

void nn_free(struct nn *h)
{
	if (!h)
		return;
	lock();
	ogx_free(h->m);
	unlock();
	free(h);
}

static void describe(const struct nn *h, int t, struct nn_tensor *o)
{
	ogx_tensor_info(h->m, t, o->name, &o->rank, o->dims, &o->dtype, &o->scale, &o->zp);
	o->name[31] = 0;
	o->bytes = (size_t)ogx_tensor_bytes(h->m, t);
}

int nn_inputs(const struct nn *h, struct nn_tensor *t, int max)
{
	if (t && max > 0)
		describe(h, h->in, &t[0]);
	return 1;
}

int nn_outputs(const struct nn *h, struct nn_tensor *t, int max)
{
	int k = 0;

	for (int i = 0; i < ogx_ntensors(h->m); i++)
		if (ogx_is_output(h->m, i)) {
			if (t && k < max)
				describe(h, i, &t[k]);
			k++;
		}
	return k;
}

int nn_run(struct nn *h, const void *const *in, void *const *out)
{
	int k = 0, rc;

	if (!h || !in || !in[0] || !out)
		return -1;
	for (int i = 0; i < h->nout; i++)
		if (!out[i])
			return -1;
	lock();
	rc = ogx_run(h->m, in[0], g_bp, 0);
	if (!rc)
		for (int t = 0; t < ogx_ntensors(h->m); t++)
			if (ogx_is_output(h->m, t))
				memcpy(out[k++], ogx_tensor(h->m, t), (size_t)ogx_tensor_bytes(h->m, t));
	unlock();
	return rc ? -1 : 0;
}
