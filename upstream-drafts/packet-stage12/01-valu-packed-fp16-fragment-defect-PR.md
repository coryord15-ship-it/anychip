# 01 (PR variant) — Fix TensileLite VALU packed-FP16 fragment loads clobbering both halves into one register

**DRAFT — NOT SUBMITTED — Cory's explicit go required before any use.**
**Kind:** PR description variant for item 01 · **State:** patch exists locally; no PR opened.
**Source reports:** `stage12-valu-mac-accumulator-fix.md`, `stage11-instruction-trace.md`.

## Summary

`LocalReadVALU` emitted both elements of a packed FP16 fragment as plain `ds_load_u16` reads whose destination index advances by `blockWidth` = 0.5 and is rendered with `%u` — truncating back to the same register. Since `ds_load_u16` zero-extends, the second read clobbered the first and the register's high half was always zero, so VALU (non-matrix) FP16 GEMM kernels produced silently wrong results: per thread, only the (1,1) product accumulated; the other three products were zero.

This change pairs the reads on the non-dot2 packed-fragment path (`blockWidth == 0.5`): the even element loads into the low half with the plain load, the odd element loads into the high half with the existing rocisa hi-half instruction (`DSLoadD16HIU16` / `ds_load_u16_d16_hi`, via `MemoryInstruction.getInst(highBits=1)`), both addressed to the pair's register index.

## Change

- `projects/hipblaslt/tensilelite/tensilelite/Components/LocalRead.py`, `LocalReadVALU.__call__` only: **+14 / −2 lines**.
- No other file changed for this fix. Dot2, FP32/FP64, and MFMA paths execute byte-identical code paths (verified: production FP32/FP64 code objects are sha256-identical before and after a rebuild with the patched writer).

## Testing (RX 5700 XT, gfx1010, ROCm 7.2.4)

Exact-equality GEMM probe (FP16 in / FP32 accumulate, BIAS epilogue, CPU FP64 reference; 11 cases × 3 algorithms):

- Before: PROBE_FAILS=33 (all cases mismatch).
- After: **PROBE_FAILS=0** — every element exact.
- Production install rebuilt with the patched writer; FP32 re-verified to the pre-existing reference errors (1.188e-06 … 3.288e-06); FP16 seed set verified end-to-end against the rebuilt install (PROBE_FAILS=0).

Full local patch set for reference: `worktree-patch-set-through-stage12.patch` (93,937 B, sha256 `20d318918d7f49df193b948a77722bd1a6080faf0154f4eabaefacb47e430e3d`) — includes the project's other worktree changes; the diff for *this* fix is the `LocalRead.py` hunk only.
