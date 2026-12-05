/*
 * ogx command line: ogx [-e cpu|oracle|nna] [-c] [-T|-TT] [-n N] model.ogx input.raw out
 * -T per-op-kind time (mean ms over runs 1..N-1 when N > 1: run 0 pays the weight
 * upload and is only printed alone; N from -n, default 1); -TT per op as well.
 * input.raw = the model's input tensor bytes (HWC); every output tensor t is written to out.<t>.
 *
 * Copyright (C) 2026 Thingino Project
 * SPDX-License-Identifier: MIT
 */
#define _GNU_SOURCE	/* sched_setaffinity for -e nna */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "ogx.h"
#ifdef ONNA_MXU3
#include <sched.h>
#include "be_mxu3.h"
#endif
#ifdef ONNA_ORACLE
#include "be_oracle.h"
#endif

static int timing_per_op;

static int engine_init(const char *eng, struct nna_be *be, struct nna_be **bp)
{
	(void)be, (void)bp;	/* unused in a build without the oracle or the MXU3 */
	if (!strcmp(eng, "oracle")) {
#ifdef ONNA_ORACLE
		memset(be, 0, sizeof(*be));
		nna_be_oracle(be);
		*bp = be;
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
		memset(be, 0, sizeof(*be));
		nna_be_mxu3(be);
		nna_pin_isp_cpu0();
		*bp = be;
#else
		fprintf(stderr, "not a T41 build (make ogx-nna.mips)\n");
		return 1;
#endif
	} else if (strcmp(eng, "cpu")) {
		fprintf(stderr, "engine %s\n", eng);
		return 2;
	}
	return 0;
}

static double now_ms(void)
{
	struct timespec ts;

	clock_gettime(CLOCK_MONOTONIC, &ts);
	return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

static const char *kind_name[] = { "?", "conv", "slice", "concat", "avgpool", "add", "maxpool", "resize" };

/* per op kind (conv split fused-rq-eligible by act), then with -TT every op */
static void report_timing(struct ogx *m)
{
	double tot = 0, kt[8][3] = { { 0 } };	/* [type][0 all, 1 oc%16 == 0, 2 other oc] */
	int kn[8][3] = { { 0 } };
	long arena, sum;

	for (int i = 0; i < ogx_nops(m); i++) {
		int ty, act, oc;
		double ms = ogx_op_info(m, i, &ty, &act, &oc);

		tot += ms, kt[ty][0] += ms, kn[ty][0]++;
		if (ty == 1)
			kt[ty][1 + !!(oc & 15)] += ms, kn[ty][1 + !!(oc & 15)]++;
		if (timing_per_op)
			fprintf(stderr, "ogx: op %3d %-7s act %d oc %3d  %8.3f ms\n", i, kind_name[ty], act, oc, ms);
	}
	for (int ty = 1; ty < 8; ty++)
		if (kn[ty][0])
			fprintf(stderr, "ogx: %-8s %3d ops  %8.2f ms  %5.1f%%\n", kind_name[ty], kn[ty][0], kt[ty][0],
				100 * kt[ty][0] / tot);
	if (kn[1][2])
		fprintf(stderr, "ogx:   conv oc%%16 == 0: %d, %.2f ms; other oc: %d, %.2f ms\n", kn[1][1], kt[1][1], kn[1][2], kt[1][2]);
	ogx_arena_info(m, &arena, &sum);
	fprintf(stderr, "ogx: total %.2f ms per run (mean); tensor arena %ld KB (one buffer per tensor: %ld KB)\n", tot,
		arena >> 10, sum >> 10);
}

static uint8_t *slurp(const char *p, long *n)
{
	FILE *f = fopen(p, "rb");
	uint8_t *b;

	if (!f || fseek(f, 0, SEEK_END) || (*n = ftell(f)) < 0 || fseek(f, 0, SEEK_SET))
		return NULL;
	b = malloc((size_t)*n + 1);
	if (!b || fread(b, 1, (size_t)*n, f) != (size_t)*n)
		return NULL;
	fclose(f);
	return b;
}

#ifndef OGX_NO_MAIN
int main(int argc, char **argv)
{
	const char *eng = "cpu";
	int ai = 1, check = 0, timing = 0, nrun = 1;
	struct nna_be be, *bp = NULL;
	long n, ni;

	for (; ai < argc && argv[ai][0] == '-'; ai++)
		if (!strcmp(argv[ai], "-e") && ai + 1 < argc)
			eng = argv[++ai];
		else if (!strcmp(argv[ai], "-c"))
			check = 1;
		else if (!strcmp(argv[ai], "-T") || !strcmp(argv[ai], "-TT"))
			timing = 1, timing_per_op = argv[ai][2] != 0;
		else if (!strcmp(argv[ai], "-n") && ai + 1 < argc)
			nrun = atoi(argv[++ai]);
		else
			break;
	if (argc - ai != 3) {
		fprintf(stderr, "usage: %s [-e cpu|oracle|nna] [-c] [-T|-TT] [-n N] model.ogx input.raw out\n", argv[0]);
		return 2;
	}
	if (engine_init(eng, &be, &bp))
		return 1;
	uint8_t *f = slurp(argv[ai], &n), *img = slurp(argv[ai + 1], &ni);
	struct ogx *m;

	if (!f || !img || !(m = ogx_load(f, n)))
		return 1;
	if (ni != ogx_tensor_bytes(m, 0)) {
		fprintf(stderr, "ogx: input is %ld bytes, the model wants %ld\n", ni, ogx_tensor_bytes(m, 0));
		return 1;
	}
	if (nrun < 1)
		nrun = 1;
	if (timing)
		ogx_timing(m, 1);
	for (int r = 0; r < nrun; r++) {
		double t0 = now_ms();

		if (ogx_run(m, img, bp, check))
			return 1;
		if (timing)
			fprintf(stderr, "ogx: run %d: %.1f ms\n", r, now_ms() - t0);
		if (timing && r == 0 && nrun > 1)
			ogx_timing(m, 1);	/* run 0 pays the weight upload: the per-op table is runs 1.. only */
	}
	if (timing)
		report_timing(m);
	for (int t = 0; t < ogx_ntensors(m); t++) {
		char name[1024];
		FILE *o;

		if (!ogx_is_output(m, t))
			continue;
		snprintf(name, sizeof(name), "%s.%d", argv[ai + 2], t);
		o = fopen(name, "wb");
		if (!o || fwrite(ogx_tensor(m, t), 1, (size_t)ogx_tensor_bytes(m, t), o) != (size_t)ogx_tensor_bytes(m, t))
			return 1;
		fclose(o);
	}
	return 0;
}
#endif
