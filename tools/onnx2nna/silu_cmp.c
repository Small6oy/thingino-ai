/* Host harness: nna_requant_silu and nna_silu_lut + nna_requant_lut from tools/onna/nnacpu.c.
 * stdin: int16 raw[64], int32 npx, int32 noc, int32 B[noc], float Fl[noc], int32 S[npx*noc]
 * stdout: npx*noc bytes (requant_silu), then npx*noc bytes (via the LUT)
 * Copyright (C) 2026 Thingino Project
 * SPDX-License-Identifier: MIT
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include "../onna/nnacpu.h"

int main(void)
{
	int16_t raw[64];
	int32_t npx, noc;
	struct nna_silu tb;
	static uint8_t lut[NNA_SILU_LUT];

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
