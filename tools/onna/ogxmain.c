/*
 * ogx command line: ogx [-e cpu|oracle|nna] [-c] model.ogx input.raw out
 * input.raw = the model's input tensor bytes (HWC); every output tensor t is written to out.<t>.
 *
 * Copyright (C) 2026 Thingino Project
 * SPDX-License-Identifier: MIT
 */
#define _GNU_SOURCE	/* sched_setaffinity for -e nna */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ogx.h"
#ifdef ONNA_MXU3
#include <sched.h>
#include "be_mxu3.h"
#endif
#ifdef ONNA_ORACLE
#include "be_oracle.h"
#endif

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

int main(int argc, char **argv)
{
	const char *eng = "cpu";
	int ai = 1, check = 0;
	struct nna_be be, *bp = NULL;
	long n, ni;

	for (; ai < argc && argv[ai][0] == '-'; ai++)
		if (!strcmp(argv[ai], "-e") && ai + 1 < argc)
			eng = argv[++ai];
		else if (!strcmp(argv[ai], "-c"))
			check = 1;
		else
			break;
	if (argc - ai != 3) {
		fprintf(stderr, "usage: %s [-e cpu|oracle|nna] [-c] model.ogx input.raw out\n", argv[0]);
		return 2;
	}
	if (!strcmp(eng, "oracle")) {
#ifdef ONNA_ORACLE
		memset(&be, 0, sizeof(be));
		nna_be_oracle(&be);
		bp = &be;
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
		memset(&be, 0, sizeof(be));
		nna_be_mxu3(&be);
		nna_pin_isp_cpu0();
		bp = &be;
#else
		fprintf(stderr, "not a T41 build (make ogx-nna.mips)\n");
		return 1;
#endif
	} else if (strcmp(eng, "cpu")) {
		fprintf(stderr, "engine %s\n", eng);
		return 2;
	}
	(void)be;
	uint8_t *f = slurp(argv[ai], &n), *img = slurp(argv[ai + 1], &ni);
	struct ogx *m;

	if (!f || !img || !(m = ogx_load(f, n)))
		return 1;
	if (ni != ogx_tensor_bytes(m, 0)) {
		fprintf(stderr, "ogx: input is %ld bytes, the model wants %ld\n", ni, ogx_tensor_bytes(m, 0));
		return 1;
	}
	if (ogx_run(m, img, bp, check))
		return 1;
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
