# training-data batch 2 (Muse export): inventory

Built Jan 1, 2027 from `/workspace/muse-export/new-engineering/` (509 files, the Muse-export engineering set listed in its INDEX.md). Nothing from the source was run. Nothing was pushed. Paths below are relative to `training-data-batch2/`; everything under `muse-export/` merges into the repo as `training-data/muse-export/`.

Batch 1 is `training-data/` built from Joe's two zips. This batch follows its conventions (INVENTORY.md, inventory.csv with the same columns, REDACTIONS.md).

## Counts

- Source files: 509 (INDEX.md not counted).
- Kept: 245 files, 2,230,795 bytes before redaction.
- Excluded as personal, non-compute, game or chat material: 261 files (listed by category below and in REDACTIONS.md).
- Dropped as duplicates of batch 1 (SHA-256 after normalizing home paths to `~`): 0.
- Dropped as exact duplicates inside this batch: 3.
- File types kept: 194 markdown, 45 json, 6 text. No scripts (.py/.sh/.cpp) are in this batch; it is records, results, drafts and exam material.
- Total accounted: 509.

## Programs

Devices, formats and libraries are counted by keyword mention in each file, so they show what a file mentions, not a verified target.

| Program | Files | Devices mentioned | Libraries mentioned |
| --- | --- | --- | --- |
| Local-model rotation exam | 152 | CPU 9900X3D (19) | llama.cpp/ggml (1), LM Studio (1) |
| MoE expert placement and RDNA4 test program results | 42 | RX 9070 XT (gfx1201) (24), CPU 9900X3D (15), iGPU (gfx1036) (5), RX 5700 XT (gfx1010) (3) | llama.cpp/ggml (41), LM Studio (40), Vulkan (36), rocBLAS (9), hipBLASLt (7), HIP kernel (3) |
| CRSM cache-resident memory results | 9 | RX 9070 XT (gfx1201) (8), CPU 9900X3D (8) | rocBLAS (2), llama.cpp/ggml (2), LM Studio (2) |
| RX 5700 XT GitHub package (gfx1010 library catalog, docs) | 9 | RX 5700 XT (gfx1010) (9), RX 9070 XT (gfx1201) (5), CPU 9900X3D (4), iGPU (gfx1036) (2) | rocBLAS (7), llama.cpp/ggml (5), Vulkan (4), hipBLASLt (3), HIP kernel (3), torch (2) |
| hipBLASLt kernel-pick / readiness checker (AMD tools) | 6 | RX 9070 XT (gfx1201) (5), RX 5700 XT (gfx1010) (4), iGPU (gfx1036) (3), CPU 9900X3D (2) | rocBLAS (4), hipBLASLt (3), llama.cpp/ggml (3) |
| Upstream bug-report drafts and feasibility briefs | 6 | RX 9070 XT (gfx1201) (6), CPU 9900X3D (3), RX 5700 XT (gfx1010) (1) | rocBLAS (4), hipBLASLt (3), Vulkan (3), llama.cpp/ggml (3), LM Studio (3), torch (1) |
| ROCm upstream retests and issue drafts (#16604, #16616) | 6 | RX 9070 XT (gfx1201) (6), CPU 9900X3D (3), iGPU (gfx1036) (1) | rocBLAS (3), hipBLASLt (3), LM Studio (2), llama.cpp/ggml (1), torch (1) |
| RX 5700 XT Linux boot kit | 6 | RX 5700 XT (gfx1010) (6), CPU 9900X3D (2), RX 9070 XT (gfx1201) (1), iGPU (gfx1036) (1) | llama.cpp/ggml (4), Vulkan (3), rocBLAS (3), LM Studio (2), torch (2), hipBLASLt (2) |
| RX 5700 XT ROCm project (test record, plans, bug drafts) | 4 | RX 9070 XT (gfx1201) (4), RX 5700 XT (gfx1010) (4), CPU 9900X3D (2), iGPU (gfx1036) (1) | llama.cpp/ggml (4), rocBLAS (3), torch (2), hipBLASLt (2), HIP kernel (2), hipBLAS (1) |
| MotionBricks on AMD (DirectML/ROCm evaluation) | 3 | RX 9070 XT (gfx1201) (3), CPU 9900X3D (3) | MIGraphX (3), ONNX Runtime (2), Vulkan (1) |
| Equipment optimization program write-up | 1 | RX 9070 XT (gfx1201) (1), RX 5700 XT (gfx1010) (1), iGPU (gfx1036) (1), CPU 9900X3D (1) | hipBLASLt (1), rocBLAS (1), llama.cpp/ggml (1), HIP kernel (1), numpy (1), rocWMMA (1) |
| Wan 2.2 ROCm bug record | 1 | RX 9070 XT (gfx1201) (1), iGPU (gfx1036) (1), CPU 9900X3D (1) | torch (1), Triton (1) |

## Highlights

- **RX 5700 XT Test Record**: `muse-export/rx-5700-xt-rocm/5700XT-Test-Record.md` (689,687 bytes, 2,924 lines, 295 numbered job sections). The Linux boot kit carries an earlier, shorter copy (`linux-boot-kit/payload/5700XT-Test-Record.md`, 355 lines), kept because its content differs.
- **gfx1010 library catalog**: `muse-export/rx-5700-xt-rocm/github-package/LIBRARY-CATALOG.md`, plus an earlier copy in `linux-boot-kit/payload/library-catalog.md` (different content). Entries cover INT8, BF16 shim, fused attention, fused INT4 GEMM, Linux FP32 GEMM and source-built rocBLAS for gfx1010. Note: the catalog also lists E10 slow-tier game-seat entries marked "catalog candidate; nothing shipped"; they are catalog text, not engine source.
- **MoE expert placement**: `muse-export/moe-expert-placement/` (42 files): Arm 1/2/2B placement results, step reports, the Nov 28-29 RDNA4 batches, N1-N10, T1-T5 iGPU batch, extensions E1-E7, format shootout, FP8/int8/AOTriton microbenches, Vulkan vs ROCm matched serving, GitHub issue sweep.
- **CRSM (cache-resident memory) results**: `muse-export/crsm-cache-resident-memory/crsm-first-test-results/` (9 files): first test results, Infinity Cache sweep, v2 concurrent and resident-vs-evicted, v3 layout, combined grid, test 4, and the MoE placement test plan and step 1 report.
- **hipBLASLt kernel-pick / readiness records**: `muse-export/amd-tools-readiness-hipblaslt/`: kernel-pick README, TEST-RECORD (128-shape sweep, 14 shapes at least 1.2x over stock pick) and verify/expected.json; readiness-checker README and TEST-RECORD (gfx_target_check.py); spec-response-prompt.md. The compiled kernel_pick2 .pyc was dropped.
- **Local-model rotation exam**: `muse-export/local-model-exams/` (152 files): exam protocol, rubric, cards E1-E7 and round-2 cards E8-E12, per-model answers/plans/run records for four models, and Joe's and Claude's grades. The cards are coding tasks written around Cory's <game-engine> engine and its Forge editor; they contain task specs, not engine source.
- **Upstream bug-report drafts and retests**: llama.cpp #33270 draft, LM Studio flash-attention filing, ROCm #16604/#16616 retests and draft comments, llama.cpp MTP crash draft, Wan 2.2 abnormal-colors record.
- **repro-supervisor: NOT included.** It was named as a highlight, but on inspection it is a 3D character-model reproduction loop (MakeHuman-based factory fitted to a Rocketbox specimen), with .glb/.obj/.npz mesh assets. It is game/3D pipeline material, not compute, so all 87 of its files were excluded. Say if it should be added.

## Excluded files, by category

| Category | Files |
| --- | --- |
| Game/3D character pipeline (repro-supervisor) | 87 |
| Game cards (<game-engine> inventions) | 64 |
| Reports/letters to people | 27 |
| Game-engine source (<game-engine>) | 25 |
| PC worker / game-asset pipeline | 22 |
| Hearth CRM app | 15 |
| 3D models | 5 |
| Chat excerpts | 5 |
| Non-compute: Blender scene package | 4 |
| Compiled bytecode | 2 |
| LoRA training logs | 2 |
| Non-compute: agent tooling notes | 1 |
| Non-compute: storyboard | 1 |
| Personal system dump | 1 |

### Game/3D character pipeline (repro-supervisor) (87)

Reason: 3D character-model reproduction loop (MakeHuman/Rocketbox mesh fitting), not compute; includes .glb/.obj/.npz mesh assets.

- `repro-supervisor/repro-supervisor-20261024.zip/MANIFEST.md`
- `repro-supervisor/repro-supervisor-20261024.zip/README.md`
- `repro-supervisor/repro-supervisor-20261024.zip/REPRO-SUPERVISOR.bat`
- `repro-supervisor/repro-supervisor-20261024.zip/REPRO-SUPERVISOR.ps1`
- `repro-supervisor/repro-supervisor-20261024.zip/config.json`
- `repro-supervisor/repro-supervisor-20261024.zip/requirements.txt`
- `repro-supervisor/repro-supervisor-20261024.zip/supervisor.py`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/FACTORY-VERSION.md`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/agent-b/driver/build.py`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/agent-b/driver/rigs/biped.json`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/repro/classify.py`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/repro/classify_run.py`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/repro/driver-rocketbox-v2.json`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/repro/driver-rocketbox-v3.json`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/repro/driver-rocketbox.json`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/repro/heal.py`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/repro/metric.py`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/repro/polish.py`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/repro/repro.py`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/repro/target-facts.json`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/repro/target.npz`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/repro/target.py`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/template-fit/ablation4.py`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/template-fit/battery_common.py`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/template-fit/battery_t1.py`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/template-fit/battery_t2.py`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/template-fit/battery_t2b.py`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/template-fit/battery_t3.py`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/template-fit/battery_t3b.py`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/template-fit/battery_t4.py`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/template-fit/controls4.py`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/template-fit/controls5r.py`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/template-fit/debug3.py`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/template-fit/driver-lilith-l0.json`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/template-fit/driver-lilith.json`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/template-fit/driver-v2.json`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/template-fit/driver-v3.json`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/template-fit/driver-v4.json`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/template-fit/driver-v5r.json`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/template-fit/driver.json`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/template-fit/fit-log-lilith-l0.json`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/template-fit/fit-log-v2.json`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/template-fit/fit-log-v3.json`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/template-fit/fit-log-v4.json`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/template-fit/fit-log-v5r.json`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/template-fit/fit-log.json`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/template-fit/fit.py`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/template-fit/fit_debug.py`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/template-fit/joint_cubes.json`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/template-fit/measure_lilith.py`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/template-fit/measure_silhouette5r.py`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/template-fit/measure_t4_v4.py`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/template-fit/measure_t4_v5r.py`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/template-fit/mesh_health.py`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/template-fit/observables-lilith.json`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/template-fit/observables-v2.json`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/template-fit/prep.py`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/template-fit/refit.py`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/template-fit/refit3.py`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/template-fit/refit3_debug.py`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/template-fit/refit4.py`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/template-fit/refit5r.py`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/template-fit/refit_l0.py`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/template-fit/retopo_l0.py`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/template-fit/step3-forensics.py`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/template-fit/step3-work-smoke.py`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/template-fit/step3-work-smoke2.py`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/template-fit/step3-work-smoke3.py`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/template-fit/step3-work-smoke4.py`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/template-fit/step3-work-smoke5.py`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/template-fit/battery-src/human.py`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/template-fit/battery-src/humanmodifier.py`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/template-fit/battery-src/targets_lib.py`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/template-scout/LICENSE.ASSETS.md`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/template-scout/LICENSE.md`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/template-scout/REPORT.md`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/template-scout/base.obj`
- `repro-supervisor/repro-supervisor-20261024.zip/factory/template-scout/caucasian-female-young.target`
- `repro-supervisor/repro-supervisor-20261024.zip/seed/champions/RocketboxFemale01/champion-posed.npz`
- `repro-supervisor/repro-supervisor-20261024.zip/seed/champions/RocketboxFemale01/champion.glb`
- `repro-supervisor/repro-supervisor-20261024.zip/seed/champions/RocketboxFemale01/config.json`
- `repro-supervisor/repro-supervisor-20261024.zip/seed/champions/RocketboxFemale01/error.json`
- `repro-supervisor/repro-supervisor-20261024.zip/seed/champions/RocketboxFemale01/scorecard.json`
- `repro-supervisor/repro-supervisor-20261024.zip/seed/tasking/001-rocketbox-seed.json`
- `repro-supervisor/repro-supervisor-20261024.zip/specimens/RocketboxFemale01/FIND-REPORT.md`
- `repro-supervisor/repro-supervisor-20261024.zip/specimens/RocketboxFemale01/RocketboxFemale01.glb`
- `repro-supervisor/repro-supervisor-20261024.zip/specimens/RocketboxFemale01/census-RocketboxFemale01.json`

### Game cards (<game-engine> inventions) (64)

Reason: engine invention cards, reviews and commit lists.

- `invention-review/invention-review.zip/CHANGES-AND-WHY.md`
- `invention-review/invention-review.zip/PROMPT.md`
- `invention-review/invention-review.zip/README.md`
- `invention-review/invention-review.zip/evidence/BUG-004-fogstagger-ring-artifact.md`
- `invention-review/invention-review.zip/evidence/I-48b-test-pass-RESULT.md`
- `invention-review/invention-review.zip/evidence/INVENTION-SCORECARD.md`
- `invention-review/invention-review.zip/evidence/LIGHTING-SHADOW-ROADMAP.md`
- `invention-review/invention-review.zip/evidence/PIXEL-HOLOGRAM.md`
- `invention-review/invention-review.zip/evidence/VOLUMETRIC-FOG.md`
- `invention-review/invention-review.zip/evidence/commits-I-1.txt`
- `invention-review/invention-review.zip/evidence/commits-I-20.txt`
- `invention-review/invention-review.zip/evidence/commits-I-4-I-52.txt`
- `invention-review/invention-review.zip/evidence/commits-I-46.txt`
- `invention-review/invention-review.zip/evidence/commits-I-47.txt`
- `invention-review/invention-review.zip/evidence/commits-I-48.txt`
- `invention-review/invention-review.zip/evidence/commits-I-49.txt`
- `invention-review/invention-review.zip/evidence/commits-I-50.txt`
- `invention-review/invention-review.zip/evidence/commits-I-51.txt`
- `invention-review/invention-review.zip/evidence/commits-I-53.txt`
- `invention-review/invention-review.zip/evidence/network/M5-NET-001-review.json`
- `invention-review/invention-review.zip/evidence/network/M5-NET-002-review.json`
- `invention-review/invention-review.zip/evidence/network/M5-NET-003-review.json`
- `invention-review/invention-review.zip/evidence/network/M5-NET-004-review.json`
- `invention-review/invention-review.zip/evidence/network/M5-NET-005-review.json`
- `invention-review/invention-review.zip/evidence/network/M5-NET-006-review.json`
- `invention-review/invention-review.zip/evidence/network/M5-NET-007-review.json`
- `invention-review/invention-review.zip/evidence/network/M5-NET-008-review.json`
- `invention-review/invention-review.zip/evidence/network/NETWORKING.md`
- `invention-review/invention-review.zip/original-cards/ENGINE-FEATURES-section9-inventions-lab.md`
- `invention-review/invention-review.zip/original-cards/INV-001-as-first-written.md`
- `invention-review/invention-review.zip/original-cards/INV-001.md`
- `invention-review/invention-review.zip/original-cards/INV-004.md`
- `invention-review/invention-review.zip/original-cards/INV-013.md`
- `invention-review/invention-review.zip/original-cards/INV-020-as-first-written.md`
- `invention-review/invention-review.zip/original-cards/INV-020.md`
- `invention-review/invention-review.zip/original-cards/INV-046c.md`
- `invention-review/invention-review.zip/original-cards/INV-047-as-first-written.md`
- `invention-review/invention-review.zip/original-cards/INV-047.md`
- `invention-review/invention-review.zip/original-cards/INV-048-as-first-written.md`
- `invention-review/invention-review.zip/original-cards/INV-048.md`
- `invention-review/invention-review.zip/original-cards/INV-049.md`
- `invention-review/invention-review.zip/original-cards/INV-050.md`
- `invention-review/invention-review.zip/original-cards/INV-051.md`
- `invention-review/invention-review.zip/original-cards/INV-052.md`
- `invention-review/invention-review.zip/original-cards/INV-053-pixel-fog-as-first-written.md`
- `invention-review/invention-review.zip/original-cards/INV-053.md`
- `invention-review/invention-review.zip/original-cards/M5-INV-001.md`
- `invention-review/invention-review.zip/original-cards/M5-INV-002.md`
- `invention-review/invention-review.zip/original-cards/M5-INV-003.md`
- `invention-review/invention-review.zip/original-cards/M5-INV-004.md`
- `invention-review/invention-review.zip/original-cards/M5-INV-005.md`
- `invention-review/invention-review.zip/original-cards/M5-INV-006.md`
- `invention-review/invention-review.zip/original-cards/M6-VFX-002.md`
- `invention-review/invention-review.zip/original-cards/M6-VFX-003.md`
- `invention-review/invention-review.zip/original-cards/M6-VFX-004.md`
- `invention-review/invention-review.zip/original-cards/network/M5-NET-001.md`
- `invention-review/invention-review.zip/original-cards/network/M5-NET-002.md`
- `invention-review/invention-review.zip/original-cards/network/M5-NET-003.md`
- `invention-review/invention-review.zip/original-cards/network/M5-NET-004.md`
- `invention-review/invention-review.zip/original-cards/network/M5-NET-005.md`
- `invention-review/invention-review.zip/original-cards/network/M5-NET-006.md`
- `invention-review/invention-review.zip/original-cards/network/M5-NET-007.md`
- `invention-review/invention-review.zip/original-cards/network/M5-NET-008.md`
- `rx-5700-xt-rocm/e10-slow-tier-physics-audio-seat-DRAFT.md`

### Reports/letters to people (27)

Reason: report or letter addressed to Bob/Claude, or a narrative day record written for a person.

- `bob-reports-and-upstream-filings/CLAUDE-FILING-20261130.md`
- `bob-reports-and-upstream-filings/EVERYTHING-FOR-BOB-20261129.md`
- `bob-reports-and-upstream-filings/FOR-BOB-CONFIRMS-ADDENDUM-20261129.md`
- `bob-reports-and-upstream-filings/FOR-BOB-N-QUEUE-REPORT-20261129.md`
- `bob-reports-and-upstream-filings/FOR-BOB-REVIEW14-RESPONSE-20261129.md`
- `bob-reports-and-upstream-filings/FOR-BOB-T-BATCH-ADDENDUM-20261129.md`
- `bob-reports-and-upstream-filings/FOR-BOB-T5-RESULT-20261129.md`
- `bob-reports-and-upstream-filings/NOV28-2026-FULL-WRITEUP.md`
- `bob-reports-and-upstream-filings/OVERNIGHT-CHAIN-20261129.md`
- `crsm-cache-resident-memory/crsm-first-test-results/CRSM-MUSE-FINDINGS-FOR-BOB.md`
- `crsm-cache-resident-memory/crsm-first-test-results/CRSM-MUSE-REPLY-TO-BOB-2.md`
- `moe-expert-placement/CORRECTION-FOR-BOB-20261128.md`
- `moe-expert-placement/READOUT-FOR-BOB-20261128.md`
- `moe-expert-placement/READOUT-FOR-BOB-20261129.md`
- `pc-worker-and-user-uploads/CRSM_reply_to_muse_2_6_mikx.md`
- `pc-worker-and-user-uploads/CRSM_review_for_muse_5_vydm.md`
- `pc-worker-and-user-uploads/MoE_brief_for_muse_7_ydnb.md`
- `pc-worker-and-user-uploads/draftB_final_pass_22_plid.md`
- `pc-worker-and-user-uploads/drafts-for-review_4_2g1h.md`
- `pc-worker-and-user-uploads/fa_issue_final_pass_21_p2ms.md`
- `pc-worker-and-user-uploads/next_tests_for_joe_17_kdk8.md`
- `pc-worker-and-user-uploads/rdna4_30_ideas_13_cckw.md`
- `pc-worker-and-user-uploads/reply_to_joe_nqueue_16_jsz6.md`
- `pc-worker-and-user-uploads/reply_to_joe_review15_15_j6m8.md`
- `pc-worker-and-user-uploads/t2_followup_for_joe_18_5tau.md`
- `pc-worker-and-user-uploads/test_program_review_14_dr4m.md`
- `rx-5700-xt-rocm/amd-loaner-ask-DRAFT.md`

### Game-engine source (<game-engine>) (25)

Reason: private C++ engine physics source / engine help prompt.

- `engine-physics-source/help-request-physics.zip/PROMPT.md`
- `engine-physics-source/help-request-physics.zip/world_view_excerpt.cpp`
- `engine-physics-source/help-request-physics.zip/engine/core/base/types.h`
- `engine-physics-source/help-request-physics.zip/engine/core/math/vec3.h`
- `engine-physics-source/help-request-physics.zip/engine/gameplay/char_controller.cpp`
- `engine-physics-source/help-request-physics.zip/engine/gameplay/char_controller.h`
- `engine-physics-source/help-request-physics.zip/engine/gameplay/player_camera.h`
- `engine-physics-source/help-request-physics.zip/engine/gameplay/terrain_collider.cpp`
- `engine-physics-source/help-request-physics.zip/engine/gameplay/terrain_collider.h`
- `engine-physics-source/help-request-physics.zip/engine/phys/heightcollide.cpp`
- `engine-physics-source/help-request-physics.zip/engine/phys/heightcollide.h`
- `engine-physics-source/help-request-physics.zip/engine/phys/substep_tier.h`
- `engine-physics-source/help-request-physics.zip/engine/phys/svo_collider.h`
- `engine-physics-source/help-request-physics.zip/engine/world/demovalley.h`
- `engine-physics-source/help-request-physics.zip/engine/world/terrain.h`
- `engine-physics-source/help-request-physics.zip/tests/gameplay/char_controller_test.cpp`
- `engine-verification/claude-reviewer-brief.md`
- `engine-verification/tile-overflow-findings-2026-10-12.md`
- `pc-worker-and-user-uploads/CHANGES-AND-WHY.md`
- `pc-worker-and-user-uploads/MASTER-LIST.md`
- `pc-worker-and-user-uploads/PROMPT-2.md`
- `pc-worker-and-user-uploads/PROMPT-bottleneck-aware-cpu-gpu.md`
- `pc-worker-and-user-uploads/PROMPT.md`
- `pc-worker-and-user-uploads/gemini-code-1792788393004.md`
- `pc-worker-and-user-uploads/weights_claude_8_h40g.txt`

### PC worker / game-asset pipeline (22)

Reason: resident worker for the <game-engine>/game-asset pipeline (image plates, TRELLIS, reproduction rounds), not compute.

- `pc-worker-and-user-uploads/MANIFEST-2.md`
- `pc-worker-and-user-uploads/MANIFEST.md`
- `pc-worker-and-user-uploads/MANIFEST.md-2.prev`
- `pc-worker-and-user-uploads/MANIFEST.md.prev`
- `pc-worker-and-user-uploads/PC-WORKER.bat`
- `pc-worker-and-user-uploads/README-2.md`
- `pc-worker-and-user-uploads/README.md`
- `pc-worker-and-user-uploads/README.md-2.prev`
- `pc-worker-and-user-uploads/README.md.prev`
- `pc-worker-and-user-uploads/aa_prep_result.json`
- `pc-worker-and-user-uploads/config-2.json`
- `pc-worker-and-user-uploads/config-3.json`
- `pc-worker-and-user-uploads/config.json`
- `pc-worker-and-user-uploads/lifecycle.py`
- `pc-worker-and-user-uploads/pack_drop.py`
- `pc-worker-and-user-uploads/plate_handler.py`
- `pc-worker-and-user-uploads/plate_handler.py.prev`
- `pc-worker-and-user-uploads/requirements.txt`
- `pc-worker-and-user-uploads/worker-2.py`
- `pc-worker-and-user-uploads/worker.py`
- `pc-worker-and-user-uploads/worker.py-2.prev`
- `pc-worker-and-user-uploads/worker.py.prev`

### Hearth CRM app (15)

Reason: non-compute personal CRM app.

- `grokbotcrm-app/grokbotcrm_6_mqk9.zip/.gitignore`
- `grokbotcrm-app/grokbotcrm_6_mqk9.zip/README.md`
- `grokbotcrm-app/grokbotcrm_6_mqk9.zip/RESEARCH.md`
- `grokbotcrm-app/grokbotcrm_6_mqk9.zip/app.py`
- `grokbotcrm-app/grokbotcrm_6_mqk9.zip/run.bat`
- `grokbotcrm-app/grokbotcrm_6_mqk9.zip/data/.gitkeep`
- `grokbotcrm-app/grokbotcrm_6_mqk9.zip/hearth/__init__.py`
- `grokbotcrm-app/grokbotcrm_6_mqk9.zip/hearth/db.py`
- `grokbotcrm-app/grokbotcrm_6_mqk9.zip/hearth/seed.py`
- `grokbotcrm-app/grokbotcrm_6_mqk9.zip/hearth/server.py`
- `grokbotcrm-app/grokbotcrm_6_mqk9.zip/static/app.css`
- `grokbotcrm-app/grokbotcrm_6_mqk9.zip/static/app.js`
- `grokbotcrm-app/grokbotcrm_6_mqk9.zip/static/index.html`
- `grokbotcrm-app/grokbotcrm_6_mqk9.zip/tests/browser_check.py`
- `grokbotcrm-app/grokbotcrm_6_mqk9.zip/tests/test_api.py`

### 3D models (5)

Reason: glTF 3D model (.glb), game art.

- `3d-assets/barbarian_3d_model.glb`
- `3d-assets/fantasy_female_character_3d_model.glb`
- `3d-assets/fantasy_robe_3d_model.glb`
- `3d-assets/fantasy_wizard_robe_3d_model.glb`
- `3d-assets/tattered_runed_robe_3d_model_1.glb`

### Chat excerpts (5)

Reason: chat transcript bundle / chat README.

- `rdna4-and-motionbricks-bundles/amd_rdna4_research_chat_bundle_31_q5n3.zip/README.txt`
- `rdna4-and-motionbricks-bundles/amd_rdna4_research_chat_bundle_31_q5n3.zip/chat_transcript.md`
- `rdna4-and-motionbricks-bundles/amd_rdna4_research_chat_bundle_updated_32_85k5.zip/amd_rdna4_chat_bundle/README.txt`
- `rdna4-and-motionbricks-bundles/amd_rdna4_research_chat_bundle_updated_32_85k5.zip/amd_rdna4_chat_bundle/chat_transcript.md`
- `rdna4-and-motionbricks-bundles/amd_rdna4_research_chat_bundle_updated_32_85k5.zip/amd_rdna4_chat_bundle/provenance_followup_since_previous_zip.md`

### Non-compute: Blender scene package (4)

Reason: Blender procedural scene/render package.

- `pullback-package/the_pullback_package_22_fzgt.zip/the_pullback/README.md`
- `pullback-package/the_pullback_package_22_fzgt.zip/the_pullback/pullback_scene.py`
- `pullback-package/the_pullback_package_22_fzgt.zip/the_pullback/requirements.txt`
- `pullback-package/the_pullback_package_22_fzgt.zip/the_pullback/run_pullback.py`

### Compiled bytecode (2)

Reason: compiled Python bytecode; source not included.

- `amd-tools-readiness-hipblaslt/hipblaslt-kernel-pick/__pycache__/kernel_pick2.cpython-312.pyc`
- `rx-5700-xt-rocm/linux-boot-kit/agent/__pycache__/joe-link-linux.cpython-312.pyc`

### LoRA training logs (2)

Reason: LoRA training log/transcript (may hold personal data).

- `pc-worker-and-user-uploads/lora-v2-train.txt`
- `pc-worker-and-user-uploads/train-v2-run-full.log`

### Non-compute: agent tooling notes (1)

Reason: Claude Code skill-repo shortlist, not compute.

- `ecc-cherry-pick/SHORTLIST.md`

### Non-compute: storyboard (1)

Reason: video storyboard draft.

- `pc-worker-and-user-uploads/9070xt-speed-story-v2_16_jh7n.md`

### Personal system dump (1)

Reason: DxDiag report with machine name and machine id.

- `pc-worker-and-user-uploads/DxDiag.txt`

## Dropped duplicates

- `rx-5700-xt-rocm/github-package/TEST-RECORD.md` is identical to `rx-5700-xt-rocm/5700XT-Test-Record.md` (kept).
- `rx-5700-xt-rocm/github-package/docs/llama-cpp-issue-34232.md` is identical to `rx-5700-xt-rocm/llama-cpp-mtp-crash-bug-report-DRAFT.md` (kept).
- `rx-5700-xt-rocm/linux-boot-kit/payload/fsr-rdna1-feasibility.md` is identical to `rx-5700-xt-rocm/github-package/docs/fsr-rdna1-feasibility.md` (kept).
- Inside the kept set, 6 pairs of exam files have identical content under different names (gpt-oss E2 answer/plan, and five qwen3.6 fail.json / fail.v1.json pairs). They are kept because they are distinct records; inventory.csv column duplicate_of names the other copy.

## Judgment calls (kept, flagged)

- Result files whose header says they were written for Bob but which are the result record itself were kept: `CRSM-TEST4-RESULTS.md`, `MOE-STEP1-REPORT.md`, `MOE-STEP2-REPORT.md`. Reports and replies addressed to Bob, Joe or Muse were excluded.
- `bob-reports-and-upstream-filings/AMD-GUIDE-AND-PLAN-BOOK.md` (TRELLIS.2 on the RX 9070 XT guide and plan) and `RX5700XT-ROCM-FEASIBILITY-20261130.md` were kept as engineering research.
- `rx-5700-xt-rocm/github-package/LICENSE.txt` is the MIT license of the 5700 XT package and carries the copyright line with the owner's full name. It is kept as the author credit; it is the only place the surname appears.
- MotionBricks files (3) are an evaluation of running NVIDIA's MotionBricks model on AMD hardware (DirectML/ROCm). Kept as compute evaluation.

## Per-file rows

See `inventory.csv` (one row per kept file).

Note: local-model-exams/ rows were removed after this inventory was written (see REDACTIONS.md post-pass); 93 files remain under muse-export/.
