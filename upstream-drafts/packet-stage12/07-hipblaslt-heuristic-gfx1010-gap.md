# 07 — hipBLASLt: no tuned (or any) solutions for gfx1010 in the shipped logic corpus — the heuristic has nothing to pick from

**DRAFT — NOT POSTED — Cory's explicit go required before any use.**
**Kind:** gap-finding · **State:** OPEN (upstream coverage gap); locally worked around with hand-seeded, correctness-grade logic.
**Source reports:** `stage1-survey.md` (§§1, 3–4), playbook donor-pattern record (`hipblaslt` / `gfx1010`: "NONE EXISTS — donor road proven closed"), `stage3-probe-and-tuning.md` (heuristic behavior in the seeded build).
**Consolidation note:** distinct from the existing draft `issue-16604-heuristic-bug-package.md`, which covers the **gfx1201** selection-table gap (small-M rows stop at N=1024). This item is the gfx1010 absence underneath it: for gfx1010 there is no table and no library at all (see also item 08). The two drafts overlap only in being heuristic-adjacent; neither duplicates the other.

## Environment

ROCm 7.2.4, Ubuntu 24.04.5, rocm-libraries `a834f960`. Subject: the TensileLite logic corpus shipped in `projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/` and the hipBLASLt heuristic that selects from it.

## Finding

- The shipped logic corpus contains **zero gfx1010-headed files**: the build's own logic step fails verbatim with `No files found in {logicPath} for architectures: gfx1010` (`tensilelite/tensilelite/logic/run.py:222,229` — the validator globs `**/*.yaml` and filters by the arch field in each file's header).
- A census of the shipped corpus (playbook record, Dec 12, 2026): **every shipped solution in all 3,442 logic YAMLs is matrix-instruction based.** There is no non-matrix (VALU) donor solution anywhere in the corpus to adapt for RDNA1 — the donor road that worked for rocBLAS targets is closed here by construction.
- Consequently there is no heuristic content for gfx1010: no tuned solutions, no untuned solutions, nothing for `hipblasLtMatmulAlgoGetHeuristic` to return. (In our locally seeded build, the heuristic faithfully reflects whatever logic exists — e.g. an NN query at 256×64×32 returned **NO_ALGO** because the seed logic contains only NT entries; that is our seed's scope, quoted here only to show the heuristic is a mirror of the corpus, not an independent source of picks.)

## Expected vs actual

- **Expected (by analogy with rocBLAS):** a generic fallback solution set for an architecture with no tuned logic — classic Tensile's `addFallback()` provides exactly this for rocBLAS (see item 08).
- **Actual:** no fallback mechanism was found anywhere in TensileLite's flow (grep for "fallback" finds only `lib_logic_to_yaml.py`'s conversion helpers and unrelated comments). gfx1010 logic must be supplied as files, or the architecture has no hipBLASLt library.

## Local disposition

Hand-seeded VALU logic (Equality + GridBased seeds derived from the smallest shipped HSS file, gfx1103's, re-parameterized to non-MI form) built a working local library: FP32 verified exact (Stage 3), FP16 verified after items 01–04 were fixed (Stage 12). The seeds are correctness-grade fixture geometry (MacroTile 8×8/16×16, DepthU 8/16) — **not tuned**, and not represented as tuned anywhere in this packet.

## Verdict

Coverage gap, stated as an absence rather than a defect in any shipped code: for gfx1010 the hipBLASLt heuristic package is empty because the corpus it selects from is empty. Any upstream remedy is a policy decision (ship VALU fallback logic, or document gfx1010 as unsupported by hipBLASLt); the finding is that today neither the logic nor the documentation exists.
