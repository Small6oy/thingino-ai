/*
 * ogxmulti: the multi-model test. ogxmulti [-e cpu|oracle|nna] [-r N] input.rgb a.ogx b.ogx [...]
 * 1. each model alone (load, run, keep its outputs, free);
 * 2. all loaded together, runs interleaved A B A B ... (3 rounds, order reversed on odd rounds): every
 *    output must be byte-identical to that model's solo run;
 * 3. load/run/free of the first model N times (default 12; it needs the W-cache records back: 12 x 139
 *    convs is more than NNA_MAXREC without recycling), outputs again identical.
 * Models must share the input size (one image file feeds them all).
 *
 * Copyright (C) 2026 Thingino Project
 * SPDX-License-Identifier: MIT
 */
#define OGX_NO_MAIN
#include "ogxmain.c"

#define MAXM 8

static uint8_t *keep[MAXM][64];	/* solo outputs per model, by tensor index */

static int snap(struct ogx *m, uint8_t **dst, int store)
{
	int bad = 0;

	for (int t = 0; t < ogx_ntensors(m) && t < 64; t++) {
		if (!ogx_is_output(m, t))
			continue;
		if (store) {
			dst[t] = malloc((size_t)ogx_tensor_bytes(m, t));
			if (!dst[t])
				return -1;
			memcpy(dst[t], ogx_tensor(m, t), (size_t)ogx_tensor_bytes(m, t));
		} else {
			bad += memcmp(dst[t], ogx_tensor(m, t), (size_t)ogx_tensor_bytes(m, t)) != 0;
		}
	}
	return bad;
}

static struct ogx *load(const char *p)
{
	long n;
	uint8_t *f = slurp(p, &n);
	struct ogx *m = f ? ogx_load(f, n) : NULL;

	free(f);
	return m;
}

int main(int argc, char **argv)
{
	const char *eng = "cpu";
	int ai = 1, reps = 12, nm, bad = 0;
	struct nna_be be, *bp = NULL;
	struct ogx *m[MAXM];
	long ni;
	uint8_t *img;

	for (; ai < argc && argv[ai][0] == '-'; ai++)
		if (!strcmp(argv[ai], "-e") && ai + 1 < argc)
			eng = argv[++ai];
		else if (!strcmp(argv[ai], "-r") && ai + 1 < argc)
			reps = atoi(argv[++ai]);
		else
			break;
	nm = argc - ai - 1;
	if (nm < 1 || nm > MAXM) {
		fprintf(stderr, "usage: %s [-e cpu|oracle|nna] [-r N] input.rgb a.ogx [b.ogx ...]\n", argv[0]);
		return 2;
	}
	if (engine_init(eng, &be, &bp))
		return 1;
	if (!(img = slurp(argv[ai], &ni)))
		return 1;
	for (int k = 0; k < nm; k++) {	/* 1: solo */
		if (!(m[k] = load(argv[ai + 1 + k])) || ni != ogx_tensor_bytes(m[k], 0) || ogx_run(m[k], img, bp, 0) ||
		    snap(m[k], keep[k], 1))
			return 1;
		ogx_free(m[k]);
	}
	for (int k = 0; k < nm; k++)	/* 2: together, interleaved */
		if (!(m[k] = load(argv[ai + 1 + k])))
			return 1;
	for (int r = 0; r < 3; r++)
		for (int j = 0; j < nm; j++) {
			int k = r & 1 ? nm - 1 - j : j;

			if (ogx_run(m[k], img, bp, 0))
				return 1;
			bad += snap(m[k], keep[k], 0);
		}
	fprintf(stderr, "ogxmulti: %d models interleaved x3: %d outputs differ from solo\n", nm, bad);
	for (int k = 0; k < nm; k++)
		ogx_free(m[k]);
	for (int r = 0; r < reps; r++) {	/* 3: load/run/free */
		struct ogx *x = load(argv[ai + 1]);

		if (!x || ogx_run(x, img, bp, 0)) {
			fprintf(stderr, "ogxmulti: reload %d failed\n", r);
			return 1;
		}
		bad += snap(x, keep[0], 0);
		ogx_free(x);
	}
	fprintf(stderr, "ogxmulti: %d reloads of model 0: total differing outputs %d\n", reps, bad);
	return bad != 0;
}
