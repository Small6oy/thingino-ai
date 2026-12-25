/*
 * nn: see nn.h. Engine selection (moved here from ogxmain.c) and a thin wrapper over ogx.h.
 *
 * Copyright (C) 2026 Thingino Project
 * SPDX-License-Identifier: MIT
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE	/* sched_setaffinity for the nna engine */
#endif
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "nn.h"
#include "ogx.h"
#include "conv_mxu2.h"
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
static const char *g_name;	/* the engine once opened */
static int g_nloaded;		/* models alive */
#ifdef ONNA_MXU3
static int g_pin_cpu0;		/* the nna engine: callers run on CPU0 */
#endif
static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;

static void lock(void) { pthread_mutex_lock(&g_mu); }
static void unlock(void) { pthread_mutex_unlock(&g_mu); }

const struct nna_be *nn_engine_backend(void) { return g_bp; }

int nn_engine_open(const char *eng)
{
	struct nna_be *bp = NULL;

	if (!eng)
		eng = "cpu";
	if (g_name)
		return strcmp(g_name, eng) ? (fprintf(stderr, "nn: engine is %s already, cannot switch to %s\n", g_name, eng), 1) : 0;
	if (g_nloaded) {
		fprintf(stderr, "nn: engine must be opened before the first model is loaded\n");
		return 1;
	}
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
		g_pin_cpu0 = 1;
#else
		fprintf(stderr, "not a T41 build (make ogx-nna.mips)\n");
		return 1;
#endif
	} else if (!strcmp(eng, "mxu2") || !strcmp(eng, "mxu2-ref")) {
		/* the T31: dense convs on the MXU2 (exact sums as conv_cpu); mxu2-ref = the same algorithm in
		 * portable C (host tests of everything but the SIMD kernel) */
		if (!strcmp(eng, "mxu2") && !CONV_HAVE_MXU2) {
			fprintf(stderr, "not a T31 build (make ogx-t31.mips)\n");
			return 1;
		}
		ogx_use_mxu2(1);
	} else if (strcmp(eng, "cpu")) {
		fprintf(stderr, "nn: unknown engine %s\n", eng);
		return 2;
	}
	g_bp = bp;
	if (bp) {
		const char *e = getenv("OGX_PIX32");

		ogx_use_pix32(!e || atoi(e));
	}
	g_name = !strcmp(eng, "oracle") ? "oracle" : !strcmp(eng, "nna") ? "nna" : !strcmp(eng, "mxu2") ? "mxu2" :
		 !strcmp(eng, "mxu2-ref") ? "mxu2-ref" : "cpu";
	return 0;
}

/* owned != NULL: the 64-byte aligned buffer becomes the model's (no copy; freed on failure too) */
static struct nn *load_impl(const void *blob, size_t size, uint8_t *owned)
{
	struct nn *h;
	int nin = 0;

	if (!blob || !size) {
		ogx_free_blob(owned, (long)size);
		return NULL;
	}
	lock();
	h = calloc(1, sizeof(*h));
	if (!h)
		ogx_free_blob(owned, (long)size);
	else
		h->m = owned ? ogx_load_owned(owned, (long)size) : ogx_load(blob, (long)size);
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
	g_nloaded += h != NULL;
	unlock();
	return h;
}

struct nn *nn_load_mem(const void *blob, size_t size)
{
	return load_impl(blob, size, NULL);
}

struct nn *nn_load(const char *path)
{
	FILE *f = fopen(path, "rb");
	long n;
	uint8_t *b;

	if (!f) {
		fprintf(stderr, "nn: cannot open %s\n", path);
		return NULL;
	}
	if (fseek(f, 0, SEEK_END) || (n = ftell(f)) <= 0 || fseek(f, 0, SEEK_SET) || !(b = ogx_alloc_blob(n))) {
		fclose(f);
		fprintf(stderr, "nn: cannot read %s\n", path);
		return NULL;
	}
	if (fread(b, 1, (size_t)n, f) != (size_t)n) {
		fprintf(stderr, "nn: short read of %s\n", path);
		ogx_free_blob(b, n), fclose(f);
		return NULL;
	}
	fclose(f);
	return load_impl(b, (size_t)n, b);	/* read straight into the model's buffer: the file is held once */
}

void nn_free(struct nn *h)
{
	if (!h)
		return;
	lock();
	ogx_free(h->m);
	g_nloaded--;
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
#ifdef ONNA_MXU3
	cpu_set_t was, c0;
	int pinned = 0;

	if (g_pin_cpu0 && !pthread_getaffinity_np(pthread_self(), sizeof(was), &was)) {
		CPU_ZERO(&c0);
		CPU_SET(0, &c0);
		if (pthread_setaffinity_np(pthread_self(), sizeof(c0), &c0)) {
			unlock();
			fprintf(stderr, "nn: cannot pin the calling thread to CPU0\n");
			return -1;
		}
		pinned = 1;
	}
#endif
	rc = ogx_run(h->m, in[0], g_bp, 0);
#ifdef ONNA_MXU3
	if (pinned)
		pthread_setaffinity_np(pthread_self(), sizeof(was), &was);
#endif
	if (!rc)
		for (int t = 0; t < ogx_ntensors(h->m); t++)
			if (ogx_is_output(h->m, t))
				memcpy(out[k++], ogx_tensor(h->m, t), (size_t)ogx_tensor_bytes(h->m, t));
	unlock();
	return rc ? -1 : 0;
}
