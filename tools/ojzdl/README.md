# ojzdl: open JZDL runtime (T31)

Runs JZDL v4 and v5 models (the format of Ingenic's libjzdl 5.4.0) in C99, with output **bit-identical to
libjzdl** and, on a Wyze Cam v3 (T31X), the same speed or slightly faster. MXU2 vector kernels for
every conv type; a plain C path for everything else. Notes, measurements and todo:
[docs/jzdl-runtime.md](../../docs/jzdl-runtime.md). Format: [docs/jzdl-format.md](../../docs/jzdl-format.md).

| File | What it does |
|---|---|
| `ojzdl.h`, `ojzdl.c` | The runtime: load and validate a `.bin`, plan memory (arena + scratch), forward, read the output or any blob, per-layer timing. C path for every layer. |
| `ojzdl_mxu2.c`, `ojzdl_mxu2.h` | Shared T31 MXU2 kernels used by `ojzdl` and `tools/ogx`: 1×1, 1×1 + pool, depthwise (row-buffered stride 1/2), first conv (row-buffered), modular `int16` `DADDS.h` PW/DW QSUM kernels (`ojzdl_pw_dadds_qs_mxu2`, `ojzdl_dw_row_dadds_qs_mxu2`), exact int32 4×4 dot (`ojzdl_head4x4_mxu2`), float head scale, strided row copy, pool, input, and the resize's NV12 → RGB, horizontal and vertical passes (`ojzdl_nv12_rgb_mxu2`, `ojzdl_hresize_mxu2`, `ojzdl_vresize_mxu2`). Built by `make mips`; a layer outside a kernel's limits uses the C path. |
| `mxu2.h` | All T31 MXU2 instruction encodings (integer, vector float, load/store, shuffle) as `.word` macros (the toolchain has no MXU2 support), with the semantics the kernels rely on. |
| `mxu2test.c` | Self-test of every MXU2 form used (integer and float), against C models. Must print PASS under QEMU and on the camera. |
| `nv12test.c`, `nv12ref.c` | `ojzdl_resize_nv12` against the per-pixel NV12 → RGB of raptor-hal's backends and against `ojzdl_resize.c`'s plain C path (`nv12ref.c`, renamed), 680 cases over every size in its table, then timings. `-v` prints a hash per case, to compare builds. Must print 680/680 under QEMU and on the camera. |
| `headtest.c` | The head kernels (`ojzdl_head4x4_mxu2` and the older two), `ojzdl_head_scale_mxu2`, and `ojzdl_copy_rows_mxu2` against C over every remainder path, then their timings. Must print PASS under QEMU and on the camera. |
| `pwtest.c` | `ojzdl_pw_mxu2` (1×1) against the C path's arithmetic over every path (32-output blocks, the 16-output tail, L1 pixel chunks, pixel counts not a multiple of 4, bits 2–8, the `MULQ.h` (−32768)² corner, output pixel stride `co` and wider), then its timing at each yoloxn3 1×1 shape. Must print PASS under QEMU and on the camera. |
| `dwtest.c` | `ojzdl_dw_row_mxu2` (3×3 depthwise) against the C path's arithmetic over every path (stride 1 and 2, the two-pixel blocks and the odd-pixel tail, c 16–512, bits 2–8, the `MULQ.h` (−32768)² corner, a guard byte after the row), then its timing at each yoloxn3 depthwise shape. Must print PASS under QEMU and on the camera. |
| `eltest.c` | The type 78 eltwise kernels `ojzdl_add_mxu2` and `ojzdl_add_rows_mxu2` (output pixels `dst_stride` apart, for a concat input written in place) against the C path's arithmetic: every input pair for bits_in 2–6 × bits_out 2–8, then strided rows with the bytes between pixels checked. Must print PASS under QEMU and on the camera. |
| `ojzdl_resize.c` | `ojzdl_resize_rgb` / `_rows` / `_nv12`: bilinear resize identical to libjzdl's `jzdl::resize` for the camera sizes (640×360 → 416×320 / 320×416). Whole on the MXU2 (T31, 3.5 ms) or the MXU3 (T41, 3.2 ms); the model input of both ojzdl and OGX. |
| `haltest.c` | Drives raptor-hal's `hal_jzdl_*` API on NV12 frames and prints every detection exactly, to compare the libjzdl and ojzdl backends (see docs/jzdl-runtime.md "Step 4"). |
| `ojzdlrun.c` | Same CLI and `.f32` output as [`../jzdl/jzdlrun.cpp`](../jzdl/jzdlrun.cpp), plus `-n RUNS` and `-t` (per-layer times). `OJZDL_SIMD=0` forces the C path. |
| `gate.sh` | The bit-exact gate: libjzdl (QEMU) vs ojzdl (QEMU and native) vs `jzdl_ref.py`, every model × frame. Paths via environment, see the script header. |
| `cmpf32.py` | Bitwise compare of two `.f32` dumps. |
| `mxu2dis.py` | Annotates `objdump -d` output with MXU2 mnemonics, using QEMU's `mxu2.decode`. |

```sh
make                     # host build (x86/arm), C path only
make mips                # T31 build with MXU2 + mxu2test.mips (XB=<Thingino T31 Buildroot output>)
./ojzdlrun -n 20 -t MODEL.bin FRAME_416x320.rgb out
./gate.sh OUTDIR MODEL.bin [MODEL.bin ...]
```

```c
const char *err;
ojzdl_net *n = ojzdl_load_file("model.bin", &err);
ojzdl_input_rgb(n, rgb);          /* in_h x in_w x 3 uint8, HWC */
ojzdl_forward(n);
size_t cnt;
const float *out = ojzdl_output(n, &cnt);   /* packed heads, as libjzdl's run(-999) */
ojzdl_free(n);
```

No Ingenic code or binaries are in here. The arithmetic was found by designed experiments
(docs/jzdl-format.md "Arithmetic"); the MXU2 kernels are written from the instruction semantics,
not from libjzdl. The libjzdl library and models are only needed to run the comparison gate.

Licence: MIT, as raptor-hal's own sources (SPDX header in each source file); Copyright (C) 2026 Thingino Project. ojzdl is for Thingino; raptor-hal carries a vendored copy (branch `ojzdl-backend` of Small6oy/raptor-hal).
