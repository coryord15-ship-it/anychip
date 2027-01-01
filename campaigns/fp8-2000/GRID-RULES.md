# AnyChip Suite — Grid Rules: how the 2,000 questions generalize

**Built:** Jan 1, 2027, with FORMAT-ROSTER.md and QUEUE.md. Document only;
nothing runs until QUEUE.md's gate opens.

The battery is **one question set × every format it is meaningful for** — a
grid, not 56 separate campaigns. This file defines which questions run for
which formats, how the counts were derived (counted, not invented), and how
big the program honestly is.

---

## 1. The applicability taxonomy

Every one of the 2,000 catalog questions was machine-tagged (keyword rules
over the idea texts in `fp8-2000-run/ideas.json`, family-aware, spot-checked
against samples) into exactly one primary class:

| Class | Count | Meaning |
|---|---|---|
| **CORE** | 1,430 | Format-generic: error statistics, distribution behaviour, lane/layout/state/environment facts, conversion behaviour, determinism — meaningful for any format that can store values and run (or be carried through) a GEMM-shaped operation. |
| **ROLE** | 250 | Layer-5 legs (all of SERVE 90, TRAIN 110, MODEL 50): run per format only where a *vehicle* exists — a serving/training stack that can actually carry the format. A format with no vehicle gets these marked NO-VEHICLE, never silently skipped. |
| **SCALEQ** | 103 | Scale-mechanics questions (the SCALE family core): meaningful only for formats that *use* scales — quantized floats, block formats, scaled integers, GGUF types. Plain unscaled floats (FP32/FP64/FP16/BF16) do not take these; asking "what does its per-row scale do" of FP32 is a category error. |
| **HOME** | 87 | FP8-definitional: questions about the e4m3/e5m2 code space itself, split choice at 8 bits, FNUZ semantics, scales stored *in* FP8/E8M0. **These stay home.** They are not re-asked of other formats; each format instead gets its *own* definitional census at layer 0/2 (its code classes, its window, its specials) — the question *shape* generalizes, the FP8-specific content does not transfer. |
| **FLOATSPEC** | 82 | Float-specials semantics (NaN payloads, Inf, subnormals, flush behaviour): floats only. Integers and ternary/binary do not take these — they get the analogous boundary questions from CORE (zero, saturation-by-clamp, wrap) instead. |
| **BLOCK** | 48 | Block-scale mechanics (knee block size, block amax poisoning, shared-scale failure modes): native to block-scaled formats and GGUF types; asked of plain small floats only in their block-scaled *condition* (the splits-ladder precedent: unscaled / block-32 / block-128 as conditions of one question, not separate questions). |

Two standing rules ride on the taxonomy:

- **A question runs for a format only where it is meaningful.** The grid's
  cells are (format × question) pairs that survive the taxonomy — never a
  blind cross-product.
- **Layer 0 precedes everything, per format.** Before any question is graded
  for a format, that format gets an exact-math reference implementation
  (the fp8ref pattern: definition-exact, self-checked against known values),
  and its layer-1 substrate census runs before its layer-2+ questions
  (ANYCHIP-ORDER-AUDIT.md, recommendation 3 — the battery's first family is
  substrate census + memory placement, the family the FP8 sketch originally
  omitted).
- **The emulation rule (Cory, Jan 1, 2027).** No format on the roster is
  ever skipped for lacking a native path on the 9070 XT. The layer-1 census
  records the path honestly (native matrix / native shader / converted /
  emulated / CPU-only), and any format without a native path moves to the
  emulation track, where it is graded in this order: **(1) FAITHFULNESS** —
  does our emulation match the format's own definition (bit-exact, or
  measurably near with the gap stated)? **(2) COST** — what does the
  emulation cost in speed/bytes vs the nearest native format? "No native
  path" is a census finding, never a verdict of "can't." Precedent: the RX
  5700 XT emulation stack (BF16 shim, INT4/FP8 emulation, published in
  rx5700xt-rocm) and the FP8 campaign's EMUL family — including its standing
  hazard (EMUL #1884 / WHY item W36): an emulation lane's "clean" verdict
  never counts for NaN-carrying tensors, so faithfulness grading must
  include specials (NaN/Inf/subnormal) behaviour, not just in-range values.

## 2. Counted applicability, by roster archetype

Applying the taxonomy (counts from the tagging pass, Jan 1, 2027):

| Archetype | Formats | Questions per format | Basis |
|---|---|---|---|
| OCP FP8 (E4M3, E5M2) | 2 | **2,000 — already run** | The campaign itself. In the battery these are the *answer key*: the suite must reproduce them, not re-discover them. |
| Small floats (FP8 FNUZ ×2, FP6 ×2, FP4 E2M1, FP4 E1M2) | 6 | **1,913** | CORE+FLOATSPEC+SCALEQ+BLOCK+ROLE |
| Block-scaled (MXFP8/6/4, MXINT8, NVFP4) | 5 | **1,913** | Same classes; BLOCK is native here |
| Prior-run odd splits (E1M6, E2M5, E3M4, E6M1, E2M3-6bit) | 5 | **1,913 nominal** | Same classes; storage layer already graded by the splits ladder, so the *open* remainder is smaller |
| Plain floats via torch (FP32, FP64, FP16, BF16, TF32) | 5 | **1,762** | CORE+FLOATSPEC+ROLE (no SCALEQ/BLOCK — no native scales) |
| Integers (INT64/32/16/8/4, UINT8) | 6 | **1,831** | CORE+SCALEQ+ROLE+BLOCK (scaled-integer conditions) |
| Ternary / Binary | 2 | **1,783** | CORE+SCALEQ+ROLE |
| CPU-only floats (FP128, FP80) | 2 | **1,512** | CORE+FLOATSPEC (no ROLE vehicle; anchor duty) |
| GGUF storage types | 23 | **1,831 nominal — see §3** | Asked through the llama.cpp vehicle, mostly shared |

**Raw cross-product ceiling: ≈101,000 cells.** That number is stated only to
be rejected: nobody runs it, and presenting it as the program would be the
cells-vs-ideas error from Dec 31 in a new costume.

## 3. How GGUF types and methods are actually counted

- **GGUF (23 types):** the llama.cpp vehicle is shared, so vehicle-level
  questions (lane, layout, state, environment, determinism — the bulk of
  CORE) are asked **once for the vehicle**, and each type individually takes
  only its type-variable subset: storage census, scale/codebook structure,
  quality legs (perplexity/fixed-set/needle against the shared base models),
  and per-type serving speed. Realistic per-type cost ≈ the ROLE+SCALEQ
  classes plus a storage slice of CORE — a few hundred cells per type, not
  1,831.
- **Methods (7):** not gridded at all. Each method gets one fixed panel —
  produce an artifact at a set bit budget from the shared base model, grade
  quality + serving speed against the other methods' artifacts. Seven
  panels, not seven grids.

## 4. The distilled battery — the actual program size (ESTIMATE)

Per the Jan 1, 2027 approved sketch, the battery distills the catalog to the
**reversal-producing families** — the question shapes that actually changed
verdicts during the campaign (ranking flips under block scaling, floor/ceiling
censuses, scale statistics, accumulator autopsy, lane-schism sweep, pick
atlas, role grading) — at **~150–250 questions per format**, plus per-format
layer-0 reference validation and the layer-1 census (~20–30 cells).

**ESTIMATE, labeled as such:** 56 roster formats × ~200 distilled cells
≈ **11,000 cells**, plus GGUF shared-vehicle legs and the 7 method panels.
In card time: the FP8 catalog took **9 coordinator sessions for 2,000
questions** including building every harness from scratch. Battery cells are
cheaper per cell (harnesses exist; a format is a parameter, not a new
program), but there are roughly 5–6× as many cells and 56 layer-0/layer-1
front-ends to build and hand-verify. Honest planning figure: **30–50
session-equivalents of card time** — the biggest program AnyChip has
attempted, by a wide margin. It is NOT 50× the FP8 campaign (shared
harnesses, shared vehicles, distilled questions), and it is not small.

## 5. Suite discipline inherited from the campaign (non-negotiable)

- Per-cell checkpointing; heartbeat output ≤120 s; one GPU job at a time.
- Clamped error metrics with overflow shares reported (never finite-only).
- Fail-soft per cell: a cell that cannot run lands BLOCKED with the missing
  piece named — it never kills a run and never gets silently dropped.
- Substrate facts carry expiry: any census verdict naming an
  installed/absent component is re-censused when the stack version changes
  (audit recommendation 5; the #268 stale-premise lesson).
- Every family is **hand-verified as it is automated** — the suite is built
  during the battery's first pass, family by family, because nearly every
  FP8 tranche caught harness bugs on first contact. A blind suite would
  bake those bugs in.
- The battery's final act is the **fresh-run validation**: one single-launch
  suite run on the 9070 XT, graded against the hand-built record (FP8
  campaign + battery first pass) as the answer key. Misses are suite gaps;
  contradictions are investigated both ways. Only then is the suite trusted
  on an unmapped card.

## 6. Amendments — Grok additions (graded by Joe, approved Jan 1, 2027)

Grok's second pass over the program, with Joe's grading applied. These five
amendments bind the battery alongside §§1–5.

- **Rotation is a controlled variable.** A rotation / incoherence transform
  (QuaRot/SpinQuant-style Hadamard) flattens outliers before quantization
  and changes the outcome of every low-bit format. So at **4 bits and
  below**, each format is graded **with and without** rotation — never
  silently with. (Our Door recipe used Hadamard-256 as a hidden ingredient;
  this makes rotation a measured axis instead of a recipe secret.)
- **Layer 0 — measurement validity gate, before the substrate census.**
  Ahead of layer 1: pin clocks where the stack allows, log temperature /
  power / clocks with every run, and validate timer resolution. A consumer
  card that throttles partway through a long run can silently corrupt
  wave-over-wave comparisons — validity of the *measurement* precedes
  grading anything with it.
- **Accumulator format is its own axis, graded before compute.** FP16 vs
  FP32 accumulation and reduction order get their own grading pass ahead of
  the layer-4 pick atlas — generalizing the FP8 campaign's ACCUM family
  (which found, among other things, that the accumulation point is 3× more
  dangerous than storage for MoE routing) from an FP8 family into a
  per-format axis.
- **Version pinning + sentinel set.** Every verdict carries its stack
  version stamp (ROCm, library builds, driver). A small sentinel set
  re-runs on every ROCm/library upgrade so verdicts that went stale are
  detectable instead of silently wrong. This strengthens §5's
  substrate-expiry rule and the campaign-era sentinel (wave-4 #27, zero
  drift on one stack) into a standing drift detector; it is also the
  gap list's ROCm version-drift leg, adopted.
- **Subset-first phasing.** The full distilled cells run **first** for the
  ~12 formats real runtimes actually use, plus our anomaly formats (the
  prior-run odd splits and anything with a reversal on record). The layer-1
  census then decides which long-tail formats earn full cells; the rest get
  census + storage rows only until promoted. This is how the ~11,000-cell
  estimate fits a calendar without shrinking the roster.
