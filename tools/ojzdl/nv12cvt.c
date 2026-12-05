/* nv12cvt: NV12 frame -> RGB (the preprocessing rvd's ojzdl path does: BT.601 full range, bilinear) for the host tests.
 *   nv12cvt W H DW DH in.nv12 out.rgb
 * Copyright (C) 2026 Thingino Project
 * SPDX-License-Identifier: MIT
 */
#include "ojzdl.h"

#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv)
{
	if (argc != 7)
		return fprintf(stderr, "usage: nv12cvt W H DW DH in.nv12 out.rgb\n"), 2;
	int w = atoi(argv[1]), h = atoi(argv[2]), dw = atoi(argv[3]), dh = atoi(argv[4]);
	size_t fsz = (size_t)w * h + (size_t)w * ((h + 1) / 2) + 2, osz = (size_t)dw * dh * 3;
	uint8_t *f = calloc(1, fsz), *o = malloc(osz);
	FILE *fi = fopen(argv[5], "rb"), *fo = fopen(argv[6], "wb");
	ojzdl_resize *r = ojzdl_resize_create(w, h, dw, dh);

	if (!f || !o || !fi || !fo || !r || fread(f, 1, fsz - 2, fi) != fsz - 2 || ojzdl_resize_nv12(r, f, o) || fwrite(o, 1, osz, fo) != osz)
		return fprintf(stderr, "nv12cvt: failed\n"), 1;
	fclose(fo);
	return 0;
}
