/*
 * nntest: conformance test of the nn_* API (nn.h) over the OGX executor.
 *   nntest [-e cpu|oracle|nna] input.raw model.ogx [model2.ogx]
 * Checks: tensor descriptions, outputs == driving ogx.h directly (order and bytes), bad arguments and a truncated blob fail
 * cleanly, two models interleaved, 12 load/run/free cycles. Exit 0 = all passed.
 *
 * Copyright (C) 2026 Thingino Project
 * SPDX-License-Identifier: MIT
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "nn.h"
#include "ogx.h"

static int fails;
#define CHECK(c, ...) do { if (!(c)) { fails++; printf("FAIL: " __VA_ARGS__); printf("\n"); } } while (0)

static uint8_t *slurp(const char *p, long *n)
{
	FILE *f = fopen(p, "rb");
	uint8_t *b;

	if (!f || fseek(f, 0, SEEK_END) || (*n = ftell(f)) < 0 || fseek(f, 0, SEEK_SET) || !(b = malloc((size_t)*n + 1)) ||
	    fread(b, 1, (size_t)*n, f) != (size_t)*n) {
		fprintf(stderr, "cannot read %s\n", p);
		exit(2);
	}
	fclose(f);
	return b;
}

/* run through nn_*; outs[k] = malloc'd output k */
static int run_nn(struct nn *h, const uint8_t *img, uint8_t **outs, int *no, size_t *sz)
{
	struct nn_tensor t[16];
	const void *in[1] = { img };
	void *o[16];
	int n = nn_outputs(h, t, 16);

	for (int k = 0; k < n; k++)
		o[k] = outs[k] = malloc(t[k].bytes), sz[k] = t[k].bytes;
	*no = n;
	return nn_run(h, in, o);
}

/* the same run through ogx.h directly: the order of outputs is the tensor order */
static int same_as_ogx(const uint8_t *blob, long bn, const uint8_t *img, struct nna_be *bp, uint8_t **outs, int no)
{
	struct ogx *m = ogx_load(blob, bn);
	int k = 0, bad = 0;

	if (!m || ogx_run(m, img, bp, 0))
		return -1;
	for (int t = 0; t < ogx_ntensors(m); t++)
		if (ogx_is_output(m, t)) {
			bad += k >= no || memcmp(outs[k], ogx_tensor(m, t), (size_t)ogx_tensor_bytes(m, t)) != 0;
			k++;
		}
	ogx_free(m);
	return bad + (k != no);
}

int main(int argc, char **argv)
{
	const char *eng = "cpu";
	int ai = 1;
	struct nna_be *bp = NULL;

	if (argc > 2 && !strcmp(argv[1], "-e"))
		eng = argv[2], ai = 3;
	if (argc - ai < 2 || argc - ai > 3 || nn_engine_open(eng, &bp)) {
		fprintf(stderr, "usage: nntest [-e engine] input.raw model.ogx [model2.ogx]\n");
		return 2;
	}
	long ni, bn[2];
	uint8_t *img = slurp(argv[ai], &ni), *blob[2];
	int nm = argc - ai - 1;
	struct nn *h[2];
	uint8_t *ref[2][16];
	int nref[2];
	size_t sz[16];

	for (int i = 0; i < nm; i++) {
		struct nn_tensor in, out[16];
		int no;

		blob[i] = slurp(argv[ai + 1 + i], &bn[i]);
		h[i] = nn_load(argv[ai + 1 + i]);
		CHECK(h[i], "nn_load %s", argv[ai + 1 + i]);
		if (!h[i])
			return 1;
		CHECK(nn_inputs(h[i], &in, 1) == 1 && in.bytes == (size_t)ni && in.dtype == NN_U8 && in.rank >= 3 && in.scale > 0,
		      "input description (bytes %zu vs file %ld)", in.bytes, ni);
		no = nn_outputs(h[i], out, 16);
		CHECK(no >= 1 && no <= 16, "outputs: %d", no);
		CHECK(nn_outputs(h[i], NULL, 0) == no, "nn_outputs(NULL, 0) counts");
		for (int k = 0; k < no; k++)
			CHECK(out[k].bytes > 0 && (out[k].dtype == NN_U8 || out[k].dtype == NN_F32) && out[k].name[0], "output %d description", k);
		CHECK(!run_nn(h[i], img, ref[i], &nref[i], sz), "nn_run");
		CHECK(same_as_ogx(blob[i], bn[i], img, bp, ref[i], nref[i]) == 0, "model %d: nn_run outputs differ from ogx_run", i);
		printf("model %d: %d output(s), input %zu bytes\n", i, nref[i], in.bytes);
	}
	/* bad arguments and bad blobs fail cleanly (a message on stderr, no crash) */
	{
		const void *in[1] = { img };
		void *o[16] = { 0 };
		uint8_t *t = malloc((size_t)bn[0] / 2);

		memcpy(t, blob[0], (size_t)bn[0] / 2);
		CHECK(!nn_load("/nonexistent/model.ogx"), "load of a missing file");
		CHECK(!nn_load_mem(t, (size_t)bn[0] / 2), "load of a truncated blob");
		CHECK(!nn_load_mem(NULL, 10) && !nn_load_mem(blob[0], 0), "load of nothing");
		CHECK(nn_run(h[0], NULL, o) == -1 && nn_run(h[0], in, NULL) == -1 && nn_run(h[0], in, o) == -1, "run with missing buffers");
		nn_free(NULL);
		free(t);
	}
	/* interleaved A B A B, outputs must equal the solo run each time */
	for (int round = 0; round < 3; round++)
		for (int i = 0; i < nm; i++) {
			uint8_t *o[16];
			int no;

			CHECK(!run_nn(h[i], img, o, &no, sz) && no == nref[i], "interleaved run");
			for (int k = 0; k < no; k++) {
				CHECK(!memcmp(o[k], ref[i][k], sz[k]), "interleaved round %d model %d output %d differs", round, i, k);
				free(o[k]);
			}
		}
	/* 12 load/run/free cycles of model 0 (NNA weight records are recycled) */
	for (int r = 0; r < 12; r++) {
		struct nn *x = nn_load_mem(blob[0], (size_t)bn[0]);
		uint8_t *o[16];
		int no;

		CHECK(x && !run_nn(x, img, o, &no, sz) && no == nref[0], "reload %d", r);
		for (int k = 0; x && k < no; k++) {
			CHECK(!memcmp(o[k], ref[0][k], sz[k]), "reload %d output %d differs", r, k);
			free(o[k]);
		}
		nn_free(x);
	}
	for (int i = 0; i < nm; i++)
		nn_free(h[i]);
	printf(fails ? "nntest FAILED (%d)\n" : "nntest ok\n", fails);
	return fails != 0;
}
