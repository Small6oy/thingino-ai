/*
 * nntest: conformance test of the nn_* API (nn.h) over the OGX executor.
 *   nntest [-e cpu|oracle|nna] [-F] [-G golden_prefix] input.raw model.ogx [model2.ogx]
 * Checks: tensor descriptions, outputs == driving ogx.h directly (order and bytes), bad arguments and a truncated blob fail
 * cleanly, two models interleaved, 12 load/run/free cycles. Exit 0 = all passed.
 *
 * Copyright (C) 2026 Thingino Project
 * SPDX-License-Identifier: MIT
 */
#define _GNU_SOURCE
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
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

struct targ {
	struct nn *h;
	const uint8_t *img;
	uint8_t **ref;
	int nref, reps, pin_other, moved;
	int bad, on1;
};

static void *worker(void *p)
{
	struct targ *a = p;
	cpu_set_t one, now;

	if (a->pin_other) {		/* run on CPU1 (the nna engine pinned the process to CPU0, so a new thread starts there) */
		CPU_ZERO(&one);
		CPU_SET(1, &one);
		if (sysconf(_SC_NPROCESSORS_CONF) < 2 || pthread_setaffinity_np(pthread_self(), sizeof(one), &one)) {
			a->pin_other = -1;	/* skipped */
			return NULL;
		}
		sched_yield();
		a->on1 = sched_getcpu() == 1;
	}
	for (int r = 0; r < a->reps; r++) {
		uint8_t *o[16];
		size_t sz[16];
		int no;

		if (run_nn(a->h, a->img, o, &no, sz) || no != a->nref)
			a->bad++;
		for (int k = 0; k < no; k++) {
			a->bad += memcmp(o[k], a->ref[k], sz[k]) != 0;
			free(o[k]);
		}
	}
	if (a->pin_other) {
		pthread_getaffinity_np(pthread_self(), sizeof(now), &now);
		a->moved = !CPU_EQUAL(&now, &one);	/* the mask after the calls must be {1} again */
	}
	return NULL;
}

/* corrupted blobs: truncations, a bad magic, random byte flips. Each must be refused or load; one that loads is also run once
 * (the run must not crash either). Under -fsanitize=address,undefined any out-of-bounds access aborts the test. */
static void fuzz_blob(const uint8_t *blob, long n, const uint8_t *img)
{
	uint8_t *b = malloc((size_t)n);
	unsigned long long x = 88172645463325252ULL;
	int loaded = 0, ran = 0, tried = 0;
	/* the header, tensor, op and blob tables are at the front of the file; the weights follow */
	unsigned long long tab = (unsigned long long)n;
	{
		unsigned long long ob = 0, nb = (unsigned long long)blob[16] | (unsigned long long)blob[17] << 8;

		for (int k = 7; k >= 0; k--)
			ob = ob << 8 | blob[40 + k];
		if (ob + 16 * nb < tab)
			tab = ob + 16 * nb;
	}

	for (long len = 0; len < n; len += len < 4096 ? 97 : n / 150 + 1) {	/* byte-exact copies so ASan sees the end */
		uint8_t *t = malloc((size_t)len + 1);

		memcpy(t, blob, (size_t)len);
		struct nn *h = len ? nn_load_mem(t, (size_t)len) : NULL;

		tried++, loaded += h != NULL;
		nn_free(h);
		free(t);
	}
	memcpy(b, blob, (size_t)n);
	b[0] ^= 0xff;
	{
		struct nn *h = nn_load_mem(b, (size_t)n);

		CHECK(!h, "a blob with a bad magic loaded");
		nn_free(h);
	}
	for (int i = 0; i < 400; i++) {
		memcpy(b, blob, (size_t)n);
		for (int k = 0; k < 1 + i % 3; k++) {
			x ^= x << 13, x ^= x >> 7, x ^= x << 17;
			long off = i % 4 ? (long)(x % tab) : (long)(x % (unsigned long long)n);	/* 3 of 4 flips land in the tables */

			b[off] ^= (uint8_t)(1u << (x >> 40 & 7));
		}
		struct nn *h = nn_load_mem(b, (size_t)n);

		tried++;
		if (h) {
			loaded++;
			if (ran < 80) {
				uint8_t *o[16];
				size_t sz[16];
				int no;

				ran++;
				if (!run_nn(h, img, o, &no, sz))
					for (int k = 0; k < no; k++)
						free(o[k]);
				else
					for (int k = 0; k < no; k++)
						free(o[k]);
			}
		}
		nn_free(h);
	}
	free(b);
	printf("fuzz: %d corrupted blobs (flips in the first %llu bytes: the tables), %d loaded, %d of those also run: no crash\n", tried, tab, loaded, ran);
}

int main(int argc, char **argv)
{
	const char *eng = "cpu";
	int ai = 1;
	struct nna_be *bp = NULL;

	if (argc > 2 && !strcmp(argv[1], "-e"))
		eng = argv[2], ai = 3;
	int fuzz = 0;
	const char *gold = NULL;

	for (; ai < argc && argv[ai][0] == '-'; ai++)
		if (!strcmp(argv[ai], "-F"))
			fuzz = 1;
		else if (!strcmp(argv[ai], "-G") && ai + 1 < argc)
			gold = argv[++ai];
		else
			break;
	if (argc - ai < 2 || argc - ai > 3 || nn_engine_open(eng)) {
		fprintf(stderr, "usage: nntest [-e engine] [-F] [-G golden_prefix] input.raw model.ogx [model2.ogx]   (-F: corrupted-blob fuzz, use a sanitizer build; -G p: model 0\'s output k must equal the file p.k)\n");
		return 2;
	}
	bp = (struct nna_be *)nn_engine_backend();
	CHECK(nn_engine_open(eng) == 0 && nn_engine_open(!strcmp(eng, "cpu") ? "oracle" : "cpu") != 0, "engine: same name ok, switching refused");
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
	if (gold) {
		struct nn_tensor gt[16];

		nn_outputs(h[0], gt, 16);
		for (int k = 0; k < nref[0]; k++) {
			char f[1024];
			long gn;
			uint8_t *g;

			snprintf(f, sizeof(f), "%s.%d", gold, k);
			g = slurp(f, &gn);
			CHECK(gn == (long)gt[k].bytes && !memcmp(g, ref[0][k], (size_t)gn), "golden %s differs (%ld vs %zu bytes)", f, gn, gt[k].bytes);
			free(g);
		}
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
	/* threads: (a) two threads on two models at once (or one model twice), each output equal to the solo run; (b) a thread that
	 * pinned itself away from CPU0 (the nna engine must pin it for the call and restore its mask afterwards) */
	{
		struct targ ta[2] = { { h[0], img, ref[0], nref[0], 4, 0, 0, 0, 0 }, { h[nm - 1], img, ref[nm - 1], nref[nm - 1], 4, 0, 0, 0, 0 } };
		pthread_t th[3];
		struct targ tp = { h[0], img, ref[0], nref[0], 2, 1, 0, 0, 0 };

		for (int i = 0; i < 2; i++)
			pthread_create(&th[i], NULL, worker, &ta[i]);
		pthread_create(&th[2], NULL, worker, &tp);
		for (int i = 0; i < 3; i++)
			pthread_join(th[i], NULL);
		CHECK(!ta[0].bad && !ta[1].bad && !tp.bad, "threads: %d %d %d bad runs", ta[0].bad, ta[1].bad, tp.bad);
		if (tp.pin_other < 0)
			printf("pin test SKIPPED (fewer than 2 CPUs or CPU1 not allowed)\n");
		else {
			CHECK(tp.on1, "the test thread was not on CPU1 before the run");
			CHECK(!tp.moved, "the pinned thread's CPU mask was not restored to {1}");
			printf("pin test ran on CPU1 (engine %s): mask restored %s\n", eng, tp.moved ? "NO" : "yes");
		}
	}
	if (fuzz)
		fuzz_blob(blob[0], bn[0], img);
	for (int i = 0; i < nm; i++) {
		nn_free(h[i]);
		for (int k = 0; k < nref[i]; k++)
			free(ref[i][k]);
		free(blob[i]);
	}
	free(img);
	printf(fails ? "nntest FAILED (%d)\n" : "nntest ok\n", fails);
	return fails != 0;
}
