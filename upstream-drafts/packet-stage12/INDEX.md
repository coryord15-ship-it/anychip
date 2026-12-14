# Upstream Write-Up Packet — Stage 12 (assembled Dec 12, 2026)

**DRAFTS ONLY — nothing in this packet has been posted, sent, or submitted anywhere. Every item requires Cory's review and explicit go before any use.**

Assembled under Cory's ruling of Dec 12, 5:07 PM EST ("assemble the full packet once the tail lands"), after Stage 12 completed. Every write-up follows Cory's test-record standard: symptom, exact versions, triggering input/conditions, expected vs actual behavior, evidence, verdict; failures quoted verbatim. Common environment unless an item says otherwise: ROCm 7.2.4, Ubuntu 24.04.5, rocm-libraries pristine `a834f960`, RX 5700 XT (gfx1010, `1002:731f`), Ryzen 9 9900X3D host. All fixes exist only in a local worktree (`~/src/rocm-libraries-1010lt`); the pristine tree and stock `/opt/rocm` are untouched. Full local patch set: `worktree-patch-set-through-stage12.patch`, 93,937 B, sha256 `20d318918d7f49df193b948a77722bd1a6080faf0154f4eabaefacb47e430e3d` (local backup only).

## Index

| # | Item | Kind | State | File | Drawn from |
|---|---|---|---|---|---|
| 01 | TensileLite VALU packed-FP16-fragment defect (both fragment halves loaded into one register; FP16 GEMM silently wrong on VALU targets) | bug | **fixed-locally** (+14/−2, `LocalRead.py`); gate PROBE_FAILS=0; production install verified | [01-valu-packed-fp16-fragment-defect-ISSUE.md](01-valu-packed-fp16-fragment-defect-ISSUE.md) | stage12-valu-mac-accumulator-fix.md; stage11-instruction-trace.md; stage9/stage10 reports (superseded characterization) |
| 01-PR | PR-description variant of item 01 | bug (PR text) | patch exists locally; no PR opened | [01-valu-packed-fp16-fragment-defect-PR.md](01-valu-packed-fp16-fragment-defect-PR.md) | same as 01 |
| 02 | Missing VALU+SourceSwap store component (`ComputeStoreVgprs` find() → None; writer silently no-ops) | bug | **fixed-locally** (component `ComputeStoreVgprsVALUSwap`, +102 lines; selection matrix PASS) | [02-valu-sourceswap-store-component-gap.md](02-valu-sourceswap-store-component-gap.md) | stage9-valu-swap-component.md; stage8-gsu-register-trace.md |
| 03 | `FMA_F16_HPA_MAD_MIX` never migrated: signature drift, then pre-rocisa `addInst` body | bug (one write-up, drift chain) | **fixed-locally** (1-line signature patch + rocisa body port; port verified 5/5 configs line-exact) | [03-mac-f16-hpa-signature-drift-chain.md](03-mac-f16-hpa-signature-drift-chain.md) | stage4-diagnosis.md; stage4-fp16-patch.md; stage5-fp16-port.md |
| 04 | `cleanupGlobalWrite` passes −1 not-allocated sentinel to rocisa `checkIn` (unsigned `size_t`) | bug | **fixed-locally** (guard idiom applied in worktree; re-emission census 0 errors) | [04-gsu-checkin-sentinel-drift.md](04-gsu-checkin-sentinel-drift.md) | stage7-writer-fix.md; stage5-fp16-port.md §3 |
| 05 | GSU batch refusal for VALU FP16/BF16 kernels at ≤1 element/thread ("error 3") | bug / writer limitation | **open** — routed around in seed geometry; still blocks attempt4 sol1/sol3 | [05-gsu-half-batch-refusal.md](05-gsu-half-batch-refusal.md) | stage9-valu-swap-component.md; playbook `tensilelite-valu-half-gsu-batch-refusal` |
| 06 | Missing `.set vgprValu{A,B}_X0_I0_BASE` for single-element fragments | bug | **open** — routed around (ThreadTile ≥ 2 both sides) | [06-single-element-fragment-base-define.md](06-single-element-fragment-base-define.md) | stage9-valu-swap-component.md; playbook `tensilelite-valu-single-element-fragment-base` |
| 07 | hipBLASLt heuristic package gap for gfx1010 (zero gfx1010 logic in the shipped 3,442-YAML corpus; every shipped solution is MI-based) | gap-finding | **open** (upstream coverage gap); locally seeded correctness-grade logic | [07-hipblaslt-heuristic-gfx1010-gap.md](07-hipblaslt-heuristic-gfx1010-gap.md) | stage1-survey.md; stage3-probe-and-tuning.md; playbook donor-pattern record |
| 08 | FINDING: stock ROCm 7.2.4 ships no hipBLASLt Tensile library for gfx1010 at all; stock rocBLAS has no gfx1010 Tensile data (fallback only) | gap-finding | informational; locally remedied by from-source side-prefix builds | [08-finding-no-stock-gfx1010-libraries.md](08-finding-no-stock-gfx1010-libraries.md) | stage1-survey.md; TEST-RECORD.md; checker-corpus-note.md; playbook `absence-is-not-a-bad-pick` |
| 09 | FINDING: no shipped Tensile library for gfx1036 in stock rocBLAS | gap-finding | informational; locally remedied by from-source build (SGEMM exact, override noted) | [09-finding-no-gfx1036-rocblas-tensile-library.md](09-finding-no-gfx1036-rocblas-tensile-library.md) | TEST-RECORD.md; checker-corpus-note.md; playbook `gfx1036-needs-override` |
| 10 | APPENDIX: our own Stage 3 probe's RAND_BIAS reference term contradicted AMD's `fast_check_gtest.cpp` convention (bias is M-direction) | methods note (NOT an upstream bug report) | our harness corrected in Stage 12 on Cory's ruling; gate re-run PROBE_FAILS=0 | [10-appendix-harness-bias-reference-lesson.md](10-appendix-harness-bias-reference-lesson.md) | stage12-valu-mac-accumulator-fix.md §3; playbook `hipblaslt-bias-m-direction` |

## Consolidation notes (existing drafts — not duplicated, not modified)

- `../issue-16604-heuristic-bug-package.md` — the **gfx1201** hipBLASLt selection-table gap (issue #16604 comment draft). Item 07 is the separate **gfx1010** absence; the two are cross-referenced in item 07 and otherwise independent. No overlap in content.
- `../checker-corpus-note.md` — the gfx_target_check test-corpus offer. Items 08 and 09 cite its verified case table as evidence; the corpus offer itself remains that draft's own item and is not restated as a packet item.
- `../pr-17721-followup-note.md` — follow-up note for the already-open gfx1310 PR #17721. Unrelated to this packet's items (different target, already submitted); untouched.

## Honesty notes

- Items 05 and 06 are **open**: no local writer fix exists; both are characterized by geometry and error text only, and say so.
- Item 07's stock-side claim rests on corpus-absence evidence (zero gfx1010 logic across the shipped YAMLs; the build's own "No files found … for architectures: gfx1010"), not on a heuristic-API probe of a stock gfx1010 library — none exists to probe.
- Item 02's component is verified at selection/emission level and via the post-item-01 clean gate; its Stage 9 standalone numeric proof was blocked by item 01's defect (proven by bit-identical no-swap control), and the write-up states this rather than claiming a Stage 9 numeric pass.
