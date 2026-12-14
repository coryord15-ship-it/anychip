# 09 — FINDING: no shipped Tensile library for gfx1036 in stock rocBLAS (target gate + missing library, despite bitcode and Tensile entries existing)

**DRAFT — NOT POSTED — Cory's explicit go required before any use.**
**Kind:** gap-finding (not a bug) · **State:** informational; locally remedied by a from-source rocBLAS build in a side prefix.
**Source reports:** `TEST-RECORD.md` (gfx_target_check, Dec 11, 2026), `checker-corpus-note.md` (ships matrix), playbook gotcha `gfx1036-needs-override` and donor-pattern record (rocBLAS / gfx1036: PROVEN Dec 11, 2026).

## Environment

Stock ROCm 7.2.4, Ubuntu 24.04.5. Target: gfx1036 (Ryzen integrated GPU, RDNA 2, 2 CUs).

## Finding

- Ground truth was established independently of the checker (a debugger session, Dec 11, 2026): **stock rocBLAS ships no Tensile library for gfx1036.**
- Layer-by-layer readiness check reproduces that truth exactly: gfx1036 stock = compiler PASS, devlibs PASS, **rocblas-gate FAIL**, tensile PASS, **installed FAIL** → verdict NOT READY (rocblas, installed). (5/5 checker cases across all targets matched independently established ground truth.)
- Precision about what *does* exist, so the absence is not overstated: gfx1036's device bitcode (`oclc_isa_version_1036.bc`) and Tensile entries exist in stock 7.2.4. Its blockers are only the rocBLAS target gate and the missing shipped library.

## Local remedy (for the record)

A from-source rocBLAS for gfx1036 was built into a side prefix (stock untouched; navi21 logic adapted with the real device id): SGEMM verified exact (max error 0) — under `HSA_OVERRIDE_GFX_VERSION=10.3.0`, which this target requires (native launch segfaults; recorded as playbook gotcha `gfx1036-needs-override`). The combined gfx1010+gfx1036 library from that work was verified exact on both cards in its project record.

## Verdict

Informational — the same absence pattern as item 08 on a second target: source-side presence (bitcode, Tensile entries) without a shipped library or an open target gate. Filed so the pattern is on record as a pattern, not a one-off.
