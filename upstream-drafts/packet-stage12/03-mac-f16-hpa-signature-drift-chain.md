# 03 — TensileLite: FMA_F16_HPA_MAD_MIX never migrated to the tensilelite/rocisa contracts (signature drift, then pre-rocisa body)

**DRAFT — NOT POSTED — Cory's explicit go required before any use.**
**Kind:** bug (incomplete migration; two linked walls) · **State:** fixed locally (signature patch + body port, worktree); not submitted upstream.
**Source reports:** `stage4-diagnosis.md`, `stage4-fp16-patch.md`, `stage5-fp16-port.md`.

## Environment

Same stack as item 01: ROCm 7.2.4, Ubuntu 24.04.5, rocm-libraries `a834f960`, gfx1010. File: `projects/hipblaslt/tensilelite/tensilelite/Components/MAC_F16_HPA.py`, class `FMA_F16_HPA_MAD_MIX` (the non-dot2 FP16 high-precision-accumulate MAC used by VALU targets).

## Symptom — wall 1 (signature)

FP16 (HSS) kernel emission for gfx1010 dies with, verbatim:

```
TypeError: FMA_F16_HPA_MAD_MIX.__call__() takes 4 positional arguments but 6 were given
```

Caller: `KernelWriterAssembly.py:3032` — `innerModule = component(self, tPA, tPB, m, kernel["InnerUnroll"])`. Component: `MAC_F16_HPA.py:99` — `def __call__(self, writer, m, innerUnroll)`.

## Symptom — wall 2 (body), exposed by fixing wall 1

With the signature patched, emission advances into the component body and dies at `MAC_F16_HPA.py:139`, verbatim:

```
AttributeError: 'rocisa._rocisa.code.Module' object has no attribute 'addInst'
```

The body emits instructions through the pre-rocisa string API (`module.addInst(...)`, four call sites, old-style register strings). rocisa's `Module` exposes `add`/`addComment`/… — no `addInst`.

## Which side is wrong — the component (evidence)

1. **Every live call site uses the 6-argument form.** `KernelWriterAssembly.py` has exactly three `Component.MAC.find(self)` call sites (lines 3032, 3043, 12971); all call `component(self, tPA, tPB, m/bufferIdx, innerUnroll/tmpIU)`. The only 4-argument "caller" in the tree is `Component.py:59-61` — inside that module's **docstring** (the original design sketch, not live code).
2. **The conforming majority.** Of the 13 MAC components, six are on the current contract `(writer, tPA, tPB, m, innerUnroll)`: MAC_F32_Plain, MAC_F32C_Plain, FMA_F64_Plain, FMA_F64C_Plain, FMA_F16_HPA_DOT2, FMA_BF16_HPA_DOT2. The FP32/FP64 paths (verified working) run through conforming components. Seven still carry the old form: FMA_F16_HPA_MAD_MIX, FMA_BF16_HPA (base), MAC_F16_Plain, FMA_F16_NonPacked, FMA_F16_Packed, FMA_I8_HPA, MAC_I8X4_Plain. (Only MAD_MIX was patched locally — it is the one reachable on this project's path; the rest are the same latent class, listed here as found, unpatched and unverified.)
3. **The ancestor tree shows the migration.** In `shared/tensile` (pre-tensilelite), the writer called `component(self, m, innerUnroll)` and that era's FP16-HPA component defined the matching 4-arg `__call__`. In tensilelite the writer gained the tensor-parameter arguments, call sites were updated, and the F32/F64 and DOT2 components were migrated — in this very file, `FMA_F16_HPA_DOT2` (line 43) carries the new signature. MAD_MIX was ported from the old lineage; its signature and body were not migrated.

## Local fix

- **Wall 1:** one line — `def __call__(self, writer, m, innerUnroll):` → `def __call__(self, writer, tPA, tPB, m, innerUnroll):`. Behavior-neutral: the body never referenced bare `tPA`/`tPB`; it read `writer.tPA["tileIdx"]` / `writer.tPB["tileIdx"]`.
- **Wall 2:** port of the `__call__` body (lines 99–162) to the rocisa object API, using `FMA_F16_HPA_DOT2` (same file) and `MAC_F32_Plain` as reference implementations: `VFmaMixF32`/`VMadMixF32` instruction objects with `VOP3PModifiers(op_sel=…, op_sel_hi=[1,1,0])`, pool-style register references, and DOT2's direct `SSetPrior` pattern replacing `Component.Priority`.
- **Verification of the port:** the ported component was driven in a harness and its rendered instruction stream compared line-for-line against the old string-API body's expected output — **5/5 configurations exact** (34–194 lines each). The guard caught one real silent-wrong-register bug in the port's first cut (rocisa's register parser does not evaluate `*` terms in pool strings; corrected to the evaluated-integer convention `"ValuC+%u" % cidx`) before it could ship.

## Verdict

One incomplete migration, two walls: the component kept both the pre-tensilelite call signature and the pre-rocisa emission API while the writer and its sibling components moved on. Because the FP32/FP64 and DOT2 paths work, the breakage is invisible until a VALU FP16 (MAD_MIX) kernel is generated — which, per item 08, no shipped gfx1010 library ever required upstream.
