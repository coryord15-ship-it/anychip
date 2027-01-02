# gfx_target_check.py

**Is a gfx target actually ready — layer by layer?**

Point it at a target, a ROCm install, and a rocm-libraries tree. It checks the
five layers that each independently break AMD GPU enablement, and prints a
plain PASS/FAIL per layer with the evidence:

1. **compiler** — the ROCm clang accepts the target (assembler probe, the same
   test Tensile's capability probe performs)
2. **devlibs** — `oclc_isa_version_<isa>.bc` exists in the ROCm bitcode dirs
3. **rocblas** — the target appears in rocBLAS's `TARGET_LIST`s in the tree
4. **tensile** — Tensile's arch list, `SupportedISA`, and `AsmCaps` all know it
5. **installed** — an installed rocBLAS actually ships a library for the target

```
python3 gfx_target_check.py --target gfx1310 --rocm-path /opt/rocm \
    --tree ~/src/rocm-libraries [--install /opt/rocm]
```

Exit code 0 when every layer passes, 1 otherwise. Stdlib only.

## Why

Built during the gfx1310 (RDNA 5) reference-enablement work (Dec 2026,
ROCm/rocm-libraries PR #17721), where answering "what's missing for this
target?" took hours of archaeology across the compiler, device libraries,
rocBLAS CMake gates, and Tensile's Python tables. It also names, in one run,
the classic silent failures:

- **gfx1010 on stock ROCm 7.2.4**: compiler, device libs, and source gates all
  pass — but the *shipped* rocBLAS carries no gfx1010 library. Verdict:
  `NOT READY - failing: installed`. That single missing layer is why the card
  needed a from-source rocBLAS build.
- **gfx1036 (Ryzen iGPU)**: everything passes except the rocBLAS gate and the
  shipped library — matching the debugger finding that stock rocBLAS ships no
  Tensile library for gfx1036 at all.

## Test record

`TEST-RECORD.md` — the five-case verification matrix run on the machine that
did the gfx1310 build, against ground truth established independently
(a from-source build, a debugger session, and a shipped production target).
