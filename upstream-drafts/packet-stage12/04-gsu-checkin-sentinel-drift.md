# 04 — TensileLite: cleanupGlobalWrite passes the −1 not-allocated sentinel to rocisa RegisterPool.checkIn (unsigned size_t binding)

**DRAFT — NOT POSTED — Cory's explicit go required before any use.**
**Kind:** bug (API drift: pre-rocisa Python pool tolerated the sentinel; the nanobind `size_t` binding does not) · **State:** fixed locally (worktree); not submitted upstream.
**Source report:** `stage7-writer-fix.md` (diagnosis, patch, verification); origin in `stage5-fp16-port.md` §3.

## Environment

Same stack as item 01: ROCm 7.2.4, Ubuntu 24.04.5, rocm-libraries `a834f960`, gfx1010. File: `projects/hipblaslt/tensilelite/tensilelite/KernelWriterAssembly.py`, function `cleanupGlobalWrite`.

## Symptom

Emission of a GlobalSplitU (GSU) FP16 kernel dies in the global-write epilogue, verbatim:

```
    self.vgprPool.checkIn(self.vgprs.coord0)
TypeError: checkIn(): incompatible function arguments. The following argument types are supported:
    1. checkIn(self, start: int) -> None

Invoked with types: rocisa._rocisa.register.RegisterPool, int
```

Frame chain: `create_library/run.py` → `KernelWriterAssembly.py:342 getSourceFileString` → `KernelWriter.py:7331 kernelBody` → `PersistentLoop.py:604 compute` → `KernelWriter.py:6823 _persistentComputeSection` → `GSU.py:675 noLoadLoop` → `KernelWriter.py:4675 noLoadLoop` → `KernelWriterAssembly.py:14236 closeSumAtLeastUnroll` → `KernelWriterAssembly.py:19523 cleanupGlobalWrite`.

## Root cause

- rocisa's `RegisterPool.checkIn` is nanobind-bound (rocisa `src/register.cpp:86`) to the C++ method `void checkIn(size_t start)` (`rocisa/include/register.hpp:483`). `size_t` is **unsigned**; nanobind renders it as `int` in the signature line, but a negative Python int fails conversion and raises exactly this TypeError. Both types in the message were always right; the *value* was negative.
- The writer's register state (`StateVgprs`, KernelWriter.py ~line 641) defaults its fields to **−1, the not-allocated sentinel** (`coord0`, `coord1`, `cinRowPtr`, `coutRowPtrD`, `addrD`, `addrC`, `addrBias`, the `storeRemap*` set). In the GSU no-load path the global-write coordinate and row-pointer registers are never allocated, so they are still −1 when `cleanupGlobalWrite` releases them. Non-GSU paths hold real indices by cleanup time, which is why the FP32 fixture kernels never hit this.
- **Empirical proof (isolated probe, before any patch):** on a fresh `RegisterPool(256, Vgpr)` — `checkIn(valid int)`, `checkIn(0)`, `checkIn(300)`, cross-pool and unbound calls all OK; **`checkIn(-1)` FAILS with the byte-identical error text**, including `Invoked with types: rocisa._rocisa.register.RegisterPool, int`.
- The unguarded calls are the drift: `cleanupGlobalWrite` itself already guards every other −1-defaulted field with `if self.vgprs.X != -1:` (e.g. `coutRowPtrE`, `coutRowPtrBias`, `addrE`, the scale-vector addresses). The unguarded set was written for the pre-rocisa Python pool, which tolerated the sentinel.

## Local fix

Worktree patch to `cleanupGlobalWrite`: every unconditional `checkIn` of a −1-defaulted field received the function's own guard idiom (`if self.vgprs.X != -1:`) — `coord0`, `coord1`, the five `storeRemap*` scalars, `cinRowPtr` + `coutRowPtrD`, `addrD` + `addrC`, and the `addrBias` condition. (Scope was evidence-driven: after guarding only coord0/coord1, the first re-emission advanced and died at the next field, `cinRowPtr`, same function, same error.)

## Verification

Re-emission of the GSU FP16 seed runs **through** `cleanupGlobalWrite`: final emit log census shows **0 occurrences of `incompatible function arguments`** and no traceback through `cleanupGlobalWrite`. (Emission then reached a separate, deeper wall — the `v-1` operand defect that Stage 8 traced to item 02's missing component; proven independent of this patch: two patch variants produce the identical downstream failure, and no field this patch touches feeds that instruction.)

## Verdict

Real drift bug with a misleading error message (the signature line says `int`; the failing property is the sign of the value). The fix is the function's own existing idiom applied to the fields that were missed when the pool moved to the rocisa binding.
