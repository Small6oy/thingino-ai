# OGX on the T31: plan (decided 2026-12-04: T31 gets ONNX through OGX)

## Why there are two runtimes today
`tools/onna` (T41, venus `.bin`) and `tools/ojzdl` (T31, jzdl `.bin`) are each a bit-exact open replacement of a
different closed Ingenic runtime, and each has its own graph executor (`onnaq.c` 2495 lines, `ojzdl.c` 1509); `ogx.c`
is a third. Shipping cameras depend on both (yoloxn is the default on v3 and v4 via raptor-hal `OJZDL=1` / `ONNA=1`),
so neither is deleted. Convergence = one format (OGX), one converter (`tools/onnx2nna`), one executor (`ogx.c`), later one
raptor-hal backend; onnaq and ojzdl are frozen (no new features) and each is retired per model once the OGX version
matches it.

## The T31 backend contract
`ogx.c` already runs with no NNA (`be == NULL`: `conv_cpu`, scalar; `ogx.mips -e cpu` runs correctly under
`qemu-mipsel`, heads byte-identical to the host). A T31 backend replaces `conv_cpu` with an MXU2 kernel that returns the
same **exact int32 sums** `S[oy][ox][oc] = sum w(int8) * x(u8 code)` with padding = padval. Everything above (requant,
SiLU table/LUT, heads, Add, pools, arena, multi-model) is shared.

## Can the ojzdl MXU2 kernels be reused? Checked in `ojzdl_mxu2.c/.h`: mostly not as they are
- They implement jzdl's arithmetic: low-bit activations (`bits`, add needs `bits_in <= 6`), int16 accumulators with
  caller-proved bounds (`|acc| <= 32767`, pair sums within int16), Q31 mult/shift requant. OGX needs full 8-bit codes
  and exact int32.
- Kernel coverage: 1x1, depthwise 3x3, the 3-channel first conv, head, pool, add, resize. **No dense 3x3**, which is most of
  yolov9-t and is the T31 slow path (tasks.md, mnv4n).
- The useful part is the instruction recipe: `DOTPS.h` pair sums + `DADDS.w` widening gives exact int32 sums
  (`ojzdl_head_mxu2` does exactly this). With activations as signed int8 `x - 128` the pair sum is at most
  2 * 128 * 127 = 32512, which fits int16 for any 8-bit data (weights are symmetric, |w| <= 127), so no data-dependent proof is
  needed. u8 codes then cost one fold at load: `B += 128 * sum(w)` per output channel, and `padval - 128` for padding.
  **Unverified**: it must be confirmed against `mxu2test` semantics and on a camera before relying on it.

## Steps
1. (done) `ogx.mips` runs under `qemu-mipsel`, bit-identical to the host.
2. Scalar baseline on a T31 board: `ogx.mips -e cpu -T -n 3 full.ogx` gives per-op times; this decides whether dense MXU2
   kernels are worth writing and whether yolov9-t is even in range (do not promise it; yolov9-s/m/c are not).
3. MXU2 int8 conv returning int32 sums: 1x1 and dense 3x3 first (the bulk of yolov9-t), then depthwise (audio and small
   CNNs), checked against `conv_cpu` by an `ogxmulti`-style test under QEMU (`-cpu XBurst2`/MXU2 as `ojzdl` uses) and on
   the board.
4. One model through both toolchains: yoloxn v1 (ships on both chips). Float ONNX -> OGX -> T41 (vs onnaq) and T31 (vs ojzdl):
   speed and detection agreement. Not bit-exact (the arithmetic differs); matching on both counts is what justifies retiring a
   legacy runtime for new models.
5. M3 as one raptor-hal OGX backend that builds for both chips.

## Decisions (user)
- OGX is the only path for **new** models; onnaq and ojzdl frozen. (pending confirmation)
- New models give up bit-exactness to Ingenic's runtimes; the OGX golden defines correctness. (pending confirmation)
- Which T31 board, and its rules (address, writable paths, whether daemons may be stopped). (pending)
