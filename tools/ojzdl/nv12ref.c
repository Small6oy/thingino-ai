/* nv12ref: ojzdl_resize.c's plain C path under other names (ref_*), linked into nv12test so
 * that the MXU2 / MXU3 build is checked against the C arithmetic in the same binary, on the camera too.
 * Copyright (C) 2026 Thingino Project
 * SPDX-License-Identifier: MIT
 */
#undef OJZDL_MXU2
#undef OJZDL_MXU3
#define ojzdl_resize_create ref_resize_create
#define ojzdl_resize_free ref_resize_free
#define ojzdl_resize_rgb ref_resize_rgb
#define ojzdl_resize_rows ref_resize_rows
#define ojzdl_resize_nv12 ref_resize_nv12
#define ojzdl_resize_nv12_yuv ref_resize_nv12_yuv
#include "ojzdl_resize.c"
