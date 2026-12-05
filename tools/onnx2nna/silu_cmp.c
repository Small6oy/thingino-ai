/* Host harness: nna_requant_silu and nna_silu_lut + nna_requant_lut from tools/onna/nnacpu.c.
 * stdin: int16 raw[64], int32 npx, int32 noc, int32 B[noc], float Fl[noc], int32 S[npx*noc]
 * stdout: npx*noc bytes (requant_silu), then npx*noc bytes (via the LUT)
 * Copyright (C) 2026 Thingino Project
 * SPDX-License-Identifier: MIT
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../onna/nnacpu.h"

int main(int argc, char **argv)
{
	int16_t raw[64];
	int32_t npx, noc;
	struct nna_silu tb;
	static uint8_t lut[NNA_SILU_LUT];
	if (argc > 1 && !strcmp(argv[1], "lut")) {		/* a given LUT through nna_requant_lut */
		int32_t n1, n2;

		if (fread(lut, 1, NNA_SILU_LUT, stdin) != NNA_SILU_LUT || fread(&n1, 4, 1, stdin) != 1 || fread(&n2, 4, 1, stdin) != 1)
			return 1;
		int32_t *B1 = malloc(4 * n2), *S1 = malloc(4L * n1 * n2);
		float *F1 = malloc(4 * n2);
		uint8_t *o1 = malloc((long)n1 * n2);

		if (fread(B1, 4, n2, stdin) != (size_t)n2 || fread(F1, 4, n2, stdin) != (size_t)n2 ||
		    fread(S1, 4, (long)n1 * n2, stdin) != (size_t)((long)n1 * n2))
			return 1;
		nna_requant_lut(S1, n1, n2, B1, F1, lut, o1);
		fwrite(o1, 1, (long)n1 * n2, stdout);
		return 0;
	}
	if (fread(raw, 2, 64, stdin) != 64 || fread(&npx, 4, 1, stdin) != 1 || fread(&noc, 4, 1, stdin) != 1)
		return 1;
	int32_t *B = malloc(4 * noc), *S = malloc(4L * npx * noc);
	float *Fl = malloc(4 * noc);
	uint8_t *q = malloc((long)npx * noc), *q2 = malloc((long)npx * noc);

	if (fread(B, 4, noc, stdin) != (size_t)noc || fread(Fl, 4, noc, stdin) != (size_t)noc ||
	    fread(S, 4, (long)npx * noc, stdin) != (size_t)((long)npx * noc))
		return 1;
	nna_silu_load(&tb, raw);
	nna_requant_silu(S, npx, noc, B, Fl, &tb, q);
	nna_silu_lut(&tb, lut);
	nna_requant_lut(S, npx, noc, B, Fl, lut, q2);
	fwrite(q, 1, (long)npx * noc, stdout);
	fwrite(q2, 1, (long)npx * noc, stdout);
	return 0;
}
