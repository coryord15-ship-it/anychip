# 05 — TensileLite: GSU global-write batching refuses VALU FP16/BF16 kernels at ≤1 element per batch ("error 3")

**DRAFT — NOT POSTED — Cory's explicit go required before any use.**
**Kind:** bug / writer limitation · **State:** OPEN — not fixed locally; routed around in seed geometry. Labeled upstream-relevant behavior.
**Source report:** `stage9-valu-swap-component.md` ("Two further writer walls", wall 1); playbook signature `tensilelite-valu-half-gsu-batch-refusal`.

## Environment

Same stack as item 01: ROCm 7.2.4, Ubuntu 24.04.5, rocm-libraries `a834f960`, gfx1010. Sites: `projects/hipblaslt/tensilelite/tensilelite/Components/GSU.py:1006` and `KernelWriterAssembly.py:22589`; reported via `KernelWriter.py:11949`.

## Symptom

Kernel generation fails with the opaque message:

```
Generating kernel source resulted in error 3
```

"Error 3" is `states.overflowedResources` value 3 — **not** a register-budget overflow (the register-budget codes are {1,2,4,6}). Code 3 is set at the two sites above with the warning text: *"half requires at least two elements per batch"*.

## Triggering conditions

A non-matrix-instruction (VALU) kernel with DataType Half or BFloat16 reaches the GlobalSplitU global-write batching with `numElementsPerBatch ≤ 1`. In the characterized seed: solutions with MacroTile 8×8 over 64 threads = **1 element per thread** (attempt4 sol1/sol3) are refused; the 16×16 solution (4 elements/thread) generates. In this seed format MacroTile is *derived* (WorkGroup × ThreadTile) — halving the WorkGroup halves the derived MacroTile and changes nothing (verified empirically); the operative lever is ThreadTile (elements per thread).

## Expected vs actual

- **Expected:** a valid, small VALU FP16 kernel geometry either generates, or is rejected at validation with a message naming the constraint.
- **Actual:** generation aborts mid-writer with a numeric code that collides in readers' minds with the register-budget code family, and the explanatory warning does not surface in the failure the user sees.

## Local disposition

Not fixed. The project's seed geometry was routed around it (ThreadTile raised so elements-per-batch ≥ 2). A writer fix (a 1-element batch path in the GSU global-write batching) is upstream-scale work and was not attempted. This remains the reason the original attempt4 seed emits **1 of 3** solutions in the local build, and it still blocks attempt4 sol1/sol3 today — independent of, and untouched by, the item 01 fix.

## Verdict

Open writer limitation with a misleading failure surface. Reported here as found: reproducible, precisely located (two set sites), with the geometry condition that triggers it and the code-family disambiguation (3 ∉ {1,2,4,6}) that the error message itself does not provide.
