# 08 — FINDING: stock ROCm 7.2.4 ships no hipBLASLt Tensile library for gfx1010 at all, and stock rocBLAS has no gfx1010 Tensile data (fallback only)

**DRAFT — NOT POSTED — Cory's explicit go required before any use.**
**Kind:** gap-finding (not a bug) · **State:** informational; locally remedied by from-source builds in side prefixes (stock install untouched).
**Source reports:** `stage1-survey.md` (§§1, 3), `checker-corpus-note.md` / `TEST-RECORD.md` (gfx_target_check verified cases), playbook gotcha `absence-is-not-a-bad-pick`.

## Environment

Stock ROCm 7.2.4, Ubuntu 24.04.5; rocm-libraries pristine `a834f960`. Target: gfx1010 (RX 5700 XT, `1002:731f`).

## Finding — hipBLASLt side

- Stock ROCm 7.2.4 ships **no TensileLite library for gfx1010**: no gfx1010 logic files exist in the shipped corpus (item 07), and no gfx1010 `.dat` library is installed. The architecture *is* known to the tooling — `Common/Architectures.py:60` maps `"gfx1010": "navi10"` and `SUPPORTED_ISA` includes IsaVersion(10, 1, 0) — so this is an absence of library data, not an unknown target.
- Layer-by-layer readiness check (independently grounded, Dec 11, 2026): gfx1010 stock = compiler PASS, devlibs PASS, rocblas-gate PASS, tensile-gates PASS, **installed FAIL** → verdict NOT READY (installed layer). The target passes every source gate and still ships no library.

## Finding — rocBLAS side

- The pristine rocBLAS Tensile logic tree (`projects/rocblas/library/src/blas3/Tensile/Logic/asm_full/`) contains aldebaran, arcturus, gfx1103, gfx1152/1153, gfx950, navi21/22/23/24, navi31/32/33, vega10/20, etc. — **no navi10, no gfx1010** (verified by directory census; matches the 5700 XT test record, tests 103–105, 268–269).
- What a from-source gfx1010 rocBLAS build produces is therefore classic Tensile's **fallback library** (`TensileCreateLibrary.py:996` `addFallback()`: *"if the corresponding architecture is unsupported, replace the library altogether with a fallback"*): every generated file is named `*_fallback` (e.g. `TensileLibrary_Type_HH_HPA_Contraction_l_Ailk_Bjlk_Cijk_Dijk_fallback_gfx1010.dat`); the local install holds only fallback `.dat`/`.hsaco` files plus the lazy loader. That fallback set is correctness-grade (SGEMM exact; FP16 plateau ~5.4–5.5 TF vs the card's 19.5 TF FP16 roof) — a floor, not a tuning result.
- TensileLite (hipBLASLt) has **no equivalent fallback mechanism** (item 07), which is why the same architecture is "fallback-supported" in rocBLAS and entirely absent in hipBLASLt.

## Why this is filed as a finding, not a bug

No shipped code misbehaves; the libraries are absent. The actionable content is the distinction our tooling now records as a rule (`absence-is-not-a-bad-pick`): a missing TensileLibrary for an arch means the library was never built for it — a different verdict from a slow kernel pick, and one that should be statable in one check instead of found by archaeology.

## Verdict

Informational. gfx1010 in stock ROCm 7.2.4: hipBLASLt — nothing shipped; rocBLAS — no arch-specific Tensile data, fallback library only when built from source. Both absences verified by census and by an independently grounded layer check (5/5 checker cases match ground truth, Dec 11, 2026).
