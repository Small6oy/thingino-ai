/*
 * nn: the generic tensor API of the OGX path (docs/ogx-nn-api.md); the shape libraptor_hal_nn (raptor-hal#30) wraps.
 * A thin layer over ogx.h: load a compiled model package blob (.ogx), describe its tensors, run it on input bytes,
 * get output bytes. It knows nothing about frames, cameras, post-processing (ogxdec/ogxdec5 sit on top) or streamers.
 *
 *   nn_engine_open("cpu"|"oracle"|"nna"|"mxu2"|"mxu2-ref");  once per process; NULL or "cpu" = the scalar reference
 *   struct nn *h = nn_load(path);                NULL on error (message on stderr)
 *   nn_inputs(h, t, max) / nn_outputs(h, t, max) tensor descriptions, returns how many (also when max is smaller)
 *   nn_run(h, in, out);                          in[i]/out[i]: caller buffers of nn_tensor.bytes
 *   nn_free(h);
 *
 * Tensors are NHWC, as stored: dtype NN_U8 = codes, real = scale * (code - zp); NN_F32 = float (a head's raw output;
 * scale 1, zp 0). The in-process library has N model contexts at once. Concurrency: nn_load, nn_run and nn_free are
 * serialized by an internal mutex (one NNA, one register state), so callers may use several threads, but inferences never
 * overlap: a daemon adds scheduling, rates and fairness on top. With the nna engine nn_run pins the CALLING thread to
 * CPU0 for the duration of the call (NN instructions fault elsewhere) and restores its mask afterwards.
 * One input tensor per model in this version (nn_load refuses others by message).
 *
 * Copyright (C) 2026 Thingino Project
 * SPDX-License-Identifier: MIT
 */
#ifndef NN_H
#define NN_H
#include <stddef.h>

enum nn_dtype { NN_U8 = 0, NN_F32 = 3 };	/* the OGX file's dtype codes */

struct nn_tensor {
	char name[32];
	int rank;		/* 3 or 4 */
	int dims[6];		/* NHWC (rank 4) or HWC (rank 3) */
	int dtype;		/* enum nn_dtype */
	float scale;
	int zp;
	size_t bytes;
};

struct nn;

/* Select the backend, once per process, before the first nn_load: "cpu" (NULL = cpu) the scalar reference, "nna" the T41 NNA
 * (MXU3 build only), "oracle" the host NNA model (ORACLE build). 0 on success; repeating the same name is fine, changing it,
 * or opening after a model is loaded, fails: the backend is process-wide (one NNA, one register state), not per model. */
int nn_engine_open(const char *name);

struct nn *nn_load(const char *path);
struct nn *nn_load_mem(const void *blob, size_t size);	/* the blob is copied */
void nn_free(struct nn *h);				/* NULL is fine */

int nn_inputs(const struct nn *h, struct nn_tensor *t, int max);
int nn_outputs(const struct nn *h, struct nn_tensor *t, int max);

/* in: one pointer per input (nn_inputs order), out: one buffer per output. 0 on success, -1 on error. */
int nn_run(struct nn *h, const void *const *in, void *const *out);
#endif
