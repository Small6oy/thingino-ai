/*
 * ogx: executor for the general OGX model format (docs/ogx-format.md), beside onnaq.
 * Conv (with its fused requant), Slice, Concat, Add, pools, Resize on HWC uint8 codes. Convs run through nnaeng (a backend
 * `be`, or the CPU reference when be == NULL); the requant is nnacpu's.
 *
 * Copyright (C) 2026 Thingino Project
 * SPDX-License-Identifier: MIT
 */
#ifndef OGX_H
#define OGX_H
#include <stdint.h>
#include "nnaeng.h"

struct ogx;

/* nn.c: the backend nn_engine_open() selected (NULL = the CPU reference), for tools that drive ogx_run directly */
const struct nna_be *nn_engine_backend(void);

/* Contexts: one ogx per model, any number alive at once (a YOLO and an audio model share one process and
 * one NNA). Concurrency rule: ONE ogx_run at a time across ALL contexts (the caller serializes): there is
 * one NNA, its register state, the nnaeng/MXU3 caches and the CPU0 pinning are process-wide. Loads and
 * frees are not safe against a running ogx_run either. Runs of different models may interleave freely
 * between calls (ogxmulti checks that each output stays byte-identical to the model's solo run).
 * ogx_free returns the model's NNA weight-cache records, so load/run/free can repeat indefinitely. */

/* load a model from memory (copied; 64-byte aligned inside). rec ids for nnaeng's W cache are
 * assigned here, unique over every model in the process. NULL + message on stderr on error. */
struct ogx *ogx_load(const uint8_t *file, long size);
/* the same without the copy: buf (from ogx_alloc_blob(size)) becomes the model's and is released by ogx_free,
 * also when the load fails. Read the file straight into it to avoid holding the model twice at load. */
struct ogx *ogx_load_owned(uint8_t *buf, long size);
uint8_t *ogx_alloc_blob(long size);		/* page-aligned anonymous mapping, NULL on failure */
void ogx_free_blob(uint8_t *buf, long size);	/* for a buffer that was not handed to ogx_load_owned */
void ogx_free(struct ogx *m);

int ogx_ntensors(const struct ogx *m);
/* tensor info: dims (rank 3/4 NHWC -> h, w, c) and size in bytes */
long ogx_tensor_bytes(const struct ogx *m, int t);
const uint8_t *ogx_tensor(const struct ogx *m, int t);
int ogx_is_input(const struct ogx *m, int t);	/* tensor flag bit 0 */
/* name, rank (3/4), dims (NHWC), dtype (0 u8 codes, 3 f32), scale, zero point of tensor t */
void ogx_tensor_info(const struct ogx *m, int t, char name[32], int *rank, int dims[6], int *dtype, float *scale, int *zp);
int ogx_is_output(const struct ogx *m, int t);	/* tensor flag bit 1: a model output */

/* After the first successful run with a backend and check == 0, the raw conv weights are released (the NNA
 * keeps its own copy): later runs must also use a backend without check (OGX_KEEP_W=1 disables the release).
 * run the model. in: the input tensor's bytes (HWC). be NULL: the CPU reference conv. check != 0:
 * with a backend, also run the CPU conv and compare the sums. 0 on success. */
/* dense convs on the CPU engine through conv_mxu2 (exact int32 sums; the SIMD kernel when built -DOGX_MXU2) */
void ogx_use_mxu2(int on);
/* 16-channel intermediates in 32-byte pixels so the NNA reads them in place (nn.c sets it for the oracle/nna engines; OGX_PIX32=0 turns it off) */
void ogx_use_pix32(int on);
int ogx_run(struct ogx *m, const uint8_t *in, const struct nna_be *be, int check);

/* per-op timing (ogx -T): ogx_timing(m, 1) starts it (and clears the sums); ogx_op_info gives op i's
 * type, act, oc and its mean ms over the timed runs. ogx_arena_info: the planned arena, and what one
 * buffer per tensor would have taken. */
int ogx_timing(struct ogx *m, int on);
int ogx_nops(const struct ogx *m);
double ogx_requant_ms(const struct ogx *m);	/* of the conv time, mean per timed run */
double ogx_op_info(const struct ogx *m, int i, int *type, int *act, int *oc);
void ogx_arena_info(const struct ogx *m, long *arena, long *sum);
#endif
