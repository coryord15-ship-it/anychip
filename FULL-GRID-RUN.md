# AnyChip Full-Grid Run

**Ordered by Cory, Jan 2, 2027.** This run replaces the distilled battery
plan. Grok: this file and every script under `full_grid/` are Joe's work,
written for your review and repair when your tokens reset. Start here.

## The rule (Cory's words, Jan 2, 2027)

**If a question can be tested for a data type, it runs for that data type.**

- No distillation. The earlier plan ran a "reversal-producing" subset of
  ~150–250 questions per format; that subset was our cost judgment, not
  Cory's instruction, and it is superseded (GRID-RULES §7 in Joe's suite
  records the amendment).
- Applicability still comes from the taxonomy: a question runs for a format
  where it is *meaningful* (scale questions only for formats with scales,
  float-specials only for floats, the 87 FP8-definitional questions stay
  home in FP8 — each other format takes its own definitional census).
- NO-VEHICLE is not a stopping state. A format with no serving/training
  vehicle gets one built, or the question is carried by emulation graded
  faithfulness-first, cost-second. Same principle as the zero-blocked rule:
  applicability decides whether a question runs, never convenience.

## Scope (counted, from the grid taxonomy)

| Archetype | Formats | Questions per format |
|---|---|---|
| OCP FP8 (E4M3, E5M2) | 2 | 2,000 (already run — the answer key) |
| Small floats (FNUZ ×2, FP6 ×2, FP4 ×2) | 6 | 1,913 |
| Block-scaled (MXFP8/6/4, MXINT8, NVFP4) | 5 | 1,913 |
| Odd splits (E1M6, E2M5, E3M4, E6M1, E2M3-6bit) | 5 | 1,913 nominal |
| Integers (INT64/32/16/8/4, UINT8) | 6 | 1,831 |
| GGUF storage types | 23 | applicable subset (shared vehicle) |
| Ternary / Binary | 2 | 1,783 |
| Plain floats (FP32, FP64, FP16, BF16, TF32) | 5 | 1,762 |
| CPU-only floats (FP128, FP80) | 2 | 1,512 |

Total ≈ **101,000 cells**. Expect days of card time. One GPU job at a time;
every cell checkpoints; a cell that cannot run records why — it is never
silently dropped.

## Starting state

- Rig runs **stock ROCm 7.2.4 defaults** as of Jan 2, 2027: the
  hand-installed hipBLASLt 1.5.1-efb03a141 develop build (plus its
  tensilelite-host / tensilelite-host-dev / origami-static-dev family) was
  backed up as verified .debs to `~/backups/hipblaslt-1.5.1-efb03a141/` on
  the rig and replaced with stock hipBLASLt 1.2.2.70204-93. Verified:
  `apt-get check` clean, 0 upgradable, rocm-smi sees all three GPUs, torch
  GEMM checks against the FP32 reference.
- Engine at main bb3bb6d: `live_battery` runs the torch GEMM lane
  (fp32/fp16/bf16/fp64/int8, 64–2048, NN/NT/TN/TT, 9070 XT). The pinned
  census gate exists (PR #57) with BLAS-workspace recording (PR #56/#57).
  Joe's gate run at this code — before the stock switch — still failed FP8
  (no result) and int8 (78.8 vs hand 235.9); the gate has not been re-run
  since those merges, and never on stock defaults. That re-run is segment 1.

## Run order

1. **Baseline segments (stock defaults):** engine fast pass (firsttimer)
   + pinned census gate. Establishes where the engine stands before any
   new lane is built.
2. **Lane build-out, family by family**, in foundational order: layer-0
   exact reference + layer-1 substrate census per format first, then the
   question families. Every lane lands as scripts under `full_grid/` in
   this repo *before or as* it runs — nothing lives only in Joe's
   workspace.
3. **The grid itself**, format by format, checkpointed and resumable.
4. **Fresh-run validation** at the end: one single-launch suite run
   graded against the hand-built record as the answer key.

## Recording discipline (repo rules, unchanged)

Every record carries: sclk stamp from the card's own hwmon, device
attribution (PCI + hwmon path), config, measurement_class, counting_basis
tops_v1, source log/commit. Never silently edit a measured value —
supersede with a pointer and a reason. Disclosure: AI-assisted (Muse).

## Status log

- Jan 2, 2027, ~2:20 AM ET — Run ordered by Cory. Rule recorded
  (GRID-RULES §7). Stock-defaults switch completed and verified (above).
  Baseline segments launching.

- Jan 2, 2027, ~2:19 AM ET — Cory: PR #75 (and this branch's merges generally) wait for Grok — he merges when he gets back next week. The run itself continues; scripts keep landing on this branch.

- Jan 2, 2027, ~2:20 AM ET — Baseline segments on stock defaults, main 70c0122 (PR #73 code). Firsttimer: every step passes, pytest green (the 6-failure chip-init ordering defect is gone), live run 71 s. Pinned census gate (15 pins): 5 pass / 10 fail. Fixed since Jan 1: FP8 executes (e4m3 4096 NN 217.6 vs hand 236.0, pass) and int8 uses _int_mm (237.2 vs 235.9, pass); the fp16 4096 NN pin was re-based to the settlement value 135.41 (engine 131.7, pass). Still failing: fp16 2048 all orientations at ~65-67 vs ~110 hand (the ~60% hole), NT at 4096 for fp16 (86.9 vs 100.8) and bf16 (75.1 vs 100.7), FP8 at 2048x2048x4096 at 85-89% of hand. These are the gate's open defects, Grok's list for next week.

## Processors (Cory's check, Jan 2, 2027)

The grid runs on EVERY processor in the rig, not just the 9070 XT:
- **RX 9070 XT** (gfx1201) - the main lane set.
- **RX 5700 XT** (gfx1010) - no torch kernels exist for it on this box; its lanes run through the HIP hand rigs and the emulation stack (BF16 shim, INT4/FP8 emulation, our rocBLAS + seed hipBLASLt), fix state verified first, per the standing 5700 rules.
- **iGPU** (gfx1036) - torch/Vulkan lanes, name-asserted device pick.
- **CPU** (Ryzen 9 9900X3D) - anchor duty plus the CPU-only formats (FP128/FP80) and every format's CPU-emulation track.
Tonight's first batch (lanes A-F) is 9070-only; lane G (iGPU) and lane H (CPU) are queued behind it, and the 5700 lane batch follows through its HIP/emulation paths.

## The build-test-upload rule (Cory, Jan 2, 2027)

Per processor x per format: **if there is something to probe or test for a data format that the processor supports, build it and test it.** A missing harness is a build task, not a skip. "Supports" includes support through our built/emulated paths (the 5700 XT rule), graded faithfulness-first.

Pipeline for every script in this run, in this order: **build it -> test it (run it for real) -> upload it to the anychip GitHub** (this branch; Grok merges). Nothing counts as part of the run until all three happened.

## Attempt everything (Cory, Jan 2, 2027 — extends the rule above)

Support is not a precondition for an attempt. Every processor gets an attempt at every format's probes, including formats it does not support. The outcome is recorded in Cory's labels:

- **RUNS** — it executed; grade it.
- **WONT** — it errored or refused; the actual error/refusal is the recorded result. A refusal is a finding, not a skip.
- **NEEDS EMULATION** — no native or built path ran it; the cell moves to the emulation track, graded faithfulness-first, cost-second.

No cell closes as not-applicable at the processor level without an attempt on record.

## Processors (Cory's check, Jan 2, 2027)

The grid runs on EVERY processor in the rig, not just the 9070 XT:
- **RX 9070 XT** (gfx1201) - the main lane set.
- **RX 5700 XT** (gfx1010) - no torch kernels exist for it on this box; its lanes run through the HIP hand rigs and the emulation stack (BF16 shim, INT4/FP8 emulation, our rocBLAS + seed hipBLASLt), fix state verified first, per the standing 5700 rules.
- **iGPU** (gfx1036) - torch/Vulkan lanes, name-asserted device pick.
- **CPU** (Ryzen 9 9900X3D) - anchor duty plus the CPU-only formats (FP128/FP80) and every format's CPU-emulation track.
Tonight's first batch (lanes A-F) is 9070-only; lane G (iGPU) and lane H (CPU) are queued behind it, and the 5700 lane batch follows through its HIP/emulation paths.

## WONT is a routing state, not a verdict (Cory, Jan 2, 2027)

A WONT does not close a cell. Every WONT is attempted on the emulation path:

- Emulation runs -> the cell is graded on the emulation track, with the native WONT kept on record beside it.
- Emulation also fails -> only then does the cell close, tagged **NO PATH**, with both failures (native error + emulation error) recorded.

The ladder for every processor x format cell: attempt native/built -> if WONT, attempt emulation -> if that fails, NO PATH. Nothing ends at WONT. Tonight's standing WONTs (5700 XT and iGPU torch segfaults; FNUZ HIPBLAS_STATUS_NOT_SUPPORTED on the 9070 XT) are owed emulation attempts under this rule.

## Sizes run massive (Cory, Jan 2, 2027)

Toy shapes flatter everything. Every format's size ladder runs from small up to MASSIVE - as large as the processor's memory honestly holds (9070 XT 16 GB, 5700 XT 8 GB, iGPU shared RAM, CPU system RAM), shapes scaled by the format's element width. Small sizes stay as bottom rungs, but no grade rests on small shapes alone: cache cliffs, bandwidth walls, throttling, and allocator behavior only exist at scale. Where a format/processor stops being able to go bigger, the size it died at is recorded as part of the result.

## S14. Format by format (Cory, Jan 2 2027, 10:55 AM — "I said every format")

The grid is worked ONE FORMAT AT A TIME. A format is a unit of work: its
lanes — every question on the list, to depth, on ALL FOUR processors — are
grouped together and drained to completion before the next format's lanes
take the front of the queue. No interleaving formats across batches.
Order: BF16 first (Cory named it), then the roster in GRID-RULES.md order;
FP8's remaining cells close out on their turn like any other remainder.
On each tick: (1) identify the focus format (first incomplete format in
that order); (2) reorder the unrun lanes in queue.json so the focus
format's unrun lanes sit at the front, ahead of every other format's unrun
lanes (never disturb a running lane); (3) build and stage ONLY the focus
format's missing lanes until its full set is queued. The board's
per-format rows must visibly finish one at a time.

## S15. Every one (Cory, Jan 2 2027, 10:56 AM — "my every format for every idea on that list meant every one")

Scope is the FULL CROSS PRODUCT. Every idea on the 2,000-question list runs
on every format — no applicability trimming, no format excused from a
question, no per-format applicable totals. A question that does not fit a
format still gets its attempt on that format, and the outcome (RUNS /
WONT / EMULATED / NO PATH per the ladder) is the record. Every format's
total is 2,000 ideas — on the board, in the matrix, everywhere. Any
earlier "applicable totals" figures (1,913 / 1,831 / 1,762 / 1,512 and
the like) are void.
