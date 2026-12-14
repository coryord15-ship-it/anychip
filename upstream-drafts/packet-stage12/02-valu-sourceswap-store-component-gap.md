# 02 — TensileLite: no ComputeStoreVgprs component matches (EnableMatrixInstruction: False, SourceSwap: True); writer silently no-ops the store-coordinate computation

**DRAFT — NOT POSTED — Cory's explicit go required before any use.**
**Kind:** bug (missing component; silent no-op) · **State:** fixed locally (component written in worktree); not submitted upstream.
**Source report:** `stage9-valu-swap-component.md` (derivation, component, selection matrix); origin in `stage8-gsu-register-trace.md`.

## Environment

Same stack as item 01: ROCm 7.2.4, Ubuntu 24.04.5, rocm-libraries `a834f960`, gfx1010 / RX 5700 XT. Component file: `projects/hipblaslt/tensilelite/tensilelite/Components/ComputeStoreVgprs.py`.

## Symptom

For a VALU (non-matrix-instruction) kernel with `SourceSwap: true`, `ComputeStoreVgprs.find(writer)` returns **None** — no registered component matches the combination `{EnableMatrixInstruction: False, SourceSwap: True}`. The kernel writer's call site guards the result with `if component:`, so generation proceeds with the store-coordinate computation silently skipped, surfacing later as an unrelated-looking assembly failure (the Stage 7/8 wall: an instruction emitted against a never-allocated register, `v_sub_nc_u32 v9, v-1, s8`, rejected by rocisa's graph pass with `negative regIdx`).

## Triggering conditions

Any VALU FP16 seed whose solutions carry `EnableMatrixInstruction: False` + `SourceSwap: true` (the Stage 3 attempt4 FP16 seed family, GlobalSplitU). Matrix-instruction kernels are unaffected: MFMA and MFMASwap components cover both swap states on the MI side.

## Expected vs actual

- **Expected:** every (EnableMatrixInstruction × SourceSwap) combination resolves to exactly one store component, or generation fails loudly at the lookup.
- **Actual:** the VALU class pins `"SourceSwap": False` in its match dict; no VALU swap variant exists. `find()` returns None and the guarded call site treats that as "nothing to do."

## Evidence (derivation, all in-tree)

1. `ValidParameters.py:954` defines SourceSwap as *"Optimizes MatrixInstruction store pattern by swapping mfma input order"* — an MFMA store-pattern feature.
2. `AsmStoreState.py:473-474, 503-504`: `getStoreElementsInfoForBatch` branches on SourceSwap **only** inside `if kernel["EnableMatrixInstruction"]:`; the VALU branch enumerates elements with no swap dependence, and the accumulator register-index formula is swap-free.
3. Of the VALU component family, `ComputeStoreVgprsVALU` is the **only** VALU component whose match dict mentions SourceSwap at all (it pins False). ShiftVectorComponentsVALU, LraTileAssignmentVALU, NotLocalFullTileElementsVALU, MAC_F16_HPA — none consume SourceSwap; all swap sites in those files are in MFMA-family classes.
4. Conclusion: for VALU, the store coordinates under SourceSwap are the VALU decomposition verbatim — there is no swap-specific geometry to implement (the MFMA/MFMASwap difference is MFMA hardware fragment geometry, which has no VALU analog).

## Local fix

New component `ComputeStoreVgprsVALUSwap` added to the worktree's `Components/ComputeStoreVgprs.py` (**+102 lines**): the VALU body verbatim with exactly five single-occurrence replacements (class name, match-dict `"SourceSwap": True`, module name, two register-pool tag strings) plus a provenance comment. Registration is automatic via ComponentMeta.

**Selection matrix — PASS:** registered implementations [MFMA, MFMASwap, VALU, VALUSwap] resolve exactly one per combination: (F,F)→VALU, (F,T)→VALUSwap, (T,F)→MFMA, (T,T)→MFMASwap. With the component in place, the Stage 7/8 graph-pass wall is gone from generation, and emitted sources contain zero `v-1`/`s-1` operands.

**Numeric-proof note (honest scope):** the component was verified at selection and emission level in Stage 9. The on-card addressing proof in that stage failed on a *different, swap-independent* defect (item 01), proven by a differential control: the no-swap library (original VALU class, SourceSwap: false) produced **bit-identical wrong values** (PROBE_FAILS=33 in both). After item 01's fix, the full gate passes (PROBE_FAILS=0) with this component in the writer.

## Verdict

Real gap in the component registry, compounded by a silent-no-op call-site guard. Either upstream resolution is defensible — register a VALU swap component (as done locally), or make `find()` failure loud for unmatched combinations — but the current silent skip turns a registry gap into a misleading downstream assembly error.
