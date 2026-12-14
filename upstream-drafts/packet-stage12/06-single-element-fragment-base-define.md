# 06 — TensileLite: local-read writer omits the `.set vgprValu{A,B}_X0_I0_BASE` definition for single-element fragments, but still emits uses of it

**DRAFT — NOT POSTED — Cory's explicit go required before any use.**
**Kind:** bug (writer emission omission) · **State:** OPEN — not fixed locally; routed around in seed geometry.
**Source report:** `stage9-valu-swap-component.md` ("Two further writer walls", wall 2); playbook signature `tensilelite-valu-single-element-fragment-base`.

## Environment

Same stack as item 01: ROCm 7.2.4, Ubuntu 24.04.5, rocm-libraries `a834f960`, gfx1010. Subsystem: TensileLite local-read writer emission for VALU FP16 kernels.

## Symptom

Generation completes, but the assembler (amdclang++) rejects the generated kernel with, verbatim:

```
error: expected absolute expression
```

at a `ds_read_u16` whose destination is `v[vgprValuA_X0_I0+0]` or `v[vgprValuB_X0_I0+0]`.

## Triggering conditions

When an operand's per-thread fragment has **exactly 1 element** along the tile dimension — ThreadTile entry 1 on that side — the local-read writer omits the `.set vgprValu{A,B}_X0_I0_BASE, …` definition but still emits uses of the symbol. Characterized geometry map:

- ThreadTile [2,1] → breaks the B side
- ThreadTile [1,2] → breaks the A side
- ThreadTile [1,1] → breaks both sides (in the original seed this was masked by item 05's error-3 refusal, which aborts generation before assembly)
- ThreadTile [2,2] → generates and assembles clean

## Expected vs actual

- **Expected:** if the writer emits a use of the `_BASE` symbol, it emits the `.set` definition; or single-element fragments take a path that needs no base symbol.
- **Actual:** uses without a definition; the failure surfaces one tool later, in the assembler, with a message that names neither the writer nor the missing definition.

## Local disposition

Not fixed. Seed geometries use ThreadTile ≥ 2 on both sides. Generated assembly was not hand-patched (per project discipline); the writer's BASE-define emission is the fix site.

## Verdict

Open writer bug, precisely characterized by geometry. Together with item 05 it fences VALU FP16 seed geometries from below: ≤1 element/thread is refused at batching, and a 1-element fragment dimension on either side breaks assembly — leaving [2,2] as the smallest clean ThreadTile in this family.
