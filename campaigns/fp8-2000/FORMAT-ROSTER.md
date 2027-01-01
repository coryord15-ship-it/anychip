# AnyChip Suite — Format Roster

**Built:** Jan 1, 2027, on Cory's order (~10:36 AM ET): "Queue up those 2000 plus
any of the ones we ran before but didn't hit."
**Status:** document only. Nothing here has been run as part of the battery; the
battery is PARKED behind the WHY phase (see QUEUE.md).

**How to read the Path column.** Every path is the *expected* route on the
RX 9070 XT (gfx1201, ROCm 7.2.4) and is marked **KNOWN** only where the existing
record actually measured it. Everything else is **TO-MEASURE** — the battery's
layer-1 substrate census settles it, and no path is asserted as fact before
that census runs. This is the audit's core lesson: never grade a format before
you know what ground it stands on. A TO-MEASURE path that comes back
non-native does not remove the format from the battery — under the emulation
rule (GRID-RULES.md §1) it moves to the emulation track instead.

**Roster size: 56 format entries + 7 methods** — plus the Jan 1, 2027
additions below (Grok's second pass, graded by Joe, approved by Cory):
4 vector/lattice quantization entries (§6A), 2 more methods (§6:
SqueezeLLM, AutoRound — 9 total), and 1 KV-cache role entry (§6B).

---

## 1. Classic floats (Grok list)

| Format | What it is | Path on 9070 XT |
|---|---|---|
| FP128 (1/15/112) | IEEE quad precision; software-only everywhere | CPU-only (libquadmath/MPFR class) — KNOWN class, no GPU path exists to measure |
| FP80 (1/15/64) | x87 80-bit extended, CPU legacy | CPU-only — KNOWN class; anchor role only |
| FP64 (1/11/52) | IEEE double | Native shader (no matrix units on RDNA 4) — KNOWN: used as the campaign's both-sides correctness anchor; **rate ratio measured Jan 1, 2027 (battery session 1): 0.0511 of FP32 (0.650 vs 12.74 TF at 4096³, pinned high). Anchor itself graded sound against double-double arithmetic — see BATTERY-LOG.md Layer 0.** |
| FP32 (1/8/23) | IEEE single | Native shader + the default compute type — KNOWN |
| FP16 (1/5/10) | IEEE half | Native matrix (WMMA) + shader — KNOWN (waves 2–4, campaign) |

FP128 and FP80 are **anchors**, not contenders: their battery role is layer-0
reference duty and CPU-side truth checks, at a thin question count.

## 2. ML floats (Grok list)

| Format | What it is | Path on 9070 XT |
|---|---|---|
| TF32 (1/8/10) | 19-bit-effective float in a 32-bit container | **MEASURED Jan 1, 2027 (battery session 1): no TF32 path.** torch's allow_tf32 flag is accepted and ignored on gfx1201 — outputs bitwise identical on/off, error vs FP64 identical (8.11e-7), speed identical. Emulated class (plain FP32 route), as expected, now measured. |
| BF16 (1/8/7) | FP32's exponent, 7 mantissa bits | Native matrix + shader — KNOWN (baseline format of the whole record) |
| FP8 E4M3 (OCP) | 8-bit float, 4 exp / 3 mant | Native matrix — KNOWN (the FP8 campaign itself; 210 TF census cell) |
| FP8 E5M2 (OCP) | 8-bit float, 5 exp / 2 mant | Native matrix — KNOWN (203 TF census cell) |
| FP8 E4M3FNUZ | AMD CDNA variant: no Inf, single zero, NaN at the extreme pattern | **MEASURED Jan 1, 2027 (battery session 1): converted cast, NO matrix path.** torch dtypes exist; CPU and GPU cast lanes agree on all probe values and follow FNUZ semantics (300→NaN, max 240, 2^-11→0). `_scaled_mm` returns HIPBLAS_STATUS_NOT_SUPPORTED → compute runs the emulation track; the cast itself is faithful. |
| FP8 E5M2FNUZ | FNUZ variant of E5M2 | **MEASURED Jan 1, 2027: same class** — cast present and faithful (cast table in s1_census_torch.json), no native matrix path, emulation track for compute. |
| FP6 E3M2 | 6-bit float, 3 exp / 2 mant | **MEASURED Jan 1, 2027 (battery session 3, storage grade):** bare E3M2 rel-L2 0.6473/0.6628 on real Qwen4 tensors (blk.10/blk.24) — unscaled 6-bit storage is heavy loss; under MX block-32 scaling (MXFP6-E3M2) 0.0527/0.0527. Emulated class, as expected (packed storage + decode; no 6-bit matrix unit on RDNA 4). Record: s3_layer2.json. |
| FP6 E2M3 | 6-bit float, 2 exp / 3 mant | **MEASURED Jan 1, 2027 (battery session 3, storage grade):** bare E2M3 rel-L2 0.9447/0.9572 (T1 reproduces the §7 splits-ladder record exactly); under MX block-32 scaling (MXFP6-E2M3) 0.0397/0.0386. Emulated class, as expected. Record: s3_layer2.json. |
| FP4 E2M1 | 4-bit float, 2 exp / 1 mant (the MXFP4/NVFP4 element format) | **MEASURED Jan 1, 2027 (battery session 3, storage grade):** bare E2M1 rel-L2 0.9990/0.9999 — total loss unscaled; scaled forms graded below (MXFP4 0.1194/0.1175, NVFP4 0.0955/0.0959). Bare FP4 was also graded in the packed-dot work as a shader-packed format (173.9 Gelem/s via packed ops). Record: s3_layer2.json. |

## 3. Block-scaled formats (Grok list)

A small group of values shares one scale factor; the scale machinery is part of
the format, so these get the BLOCK question class natively (GRID-RULES.md).

| Format | What it is | Path on 9070 XT |
|---|---|---|
| MXFP8 | OCP microscaling: blocks of 32 FP8 elements, one E8M0 (power-of-two) scale per block | **MEASURED Jan 1, 2027 (battery session 3, storage grade):** MXFP8-E4M3 rel-L2 0.0265/0.0265, MXFP8-E5M2 0.0527/0.0527 on real Qwen4 tensors. Emulated on RDNA 4, as expected (hardware MX units are a CDNA feature). Record: s3_layer2.json. |
| MXFP6 | Same, FP6 elements | **MEASURED Jan 1, 2027 (session 3):** MXFP6-E3M2 0.0527/0.0527 · MXFP6-E2M3 0.0397/0.0386. Emulated. Record: s3_layer2.json. |
| MXFP4 | Same, FP4 E2M1 elements | **MEASURED Jan 1, 2027 (session 3):** rel-L2 0.1194/0.1175 — beaten by NVFP4's two-level scaling (0.0955/0.0959). Emulated. Record: s3_layer2.json. |
| MXINT8 | Same block/E8M0 scheme over INT8 elements | **MEASURED Jan 1, 2027 (session 3):** rel-L2 **0.0086/0.0083 — the best block format in the battery**, ahead of session 2's INT8 per-1024-block (0.0100/0.0088) at 32-value blocks. Emulated over the native INT8 path. Record: s3_layer2.json. |
| NVFP4 | NVIDIA's FP4: blocks of 16 E2M1 values, FP8 E4M3 scale per block, **plus a per-tensor FP32 global scale** (two-level scaling — Grok's one-line description omits the second level) | **MEASURED Jan 1, 2027 (battery session 3, storage grade):** rel-L2 0.0955/0.0959 — beats MXFP4 (0.1194/0.1175); the second scaling level is worth ~20% at 4 bits. Emulated class (Blackwell format; no AMD path), graded as a design point (DZ4's closest commercial relative). Bit-flip note: its FP32 global scale is the highest-blast-radius word in the battery (bit30 catastrophic for 93.2% of the tensor). Record: s3_layer2.json. |

## 4. Integers and sub-integer (Grok list)

| Format | What it is | Path on 9070 XT |
|---|---|---|
| INT64 | 64-bit signed integer | Native shader (slow lane) — KNOWN class; anchor/compute-type role |
| INT32 | 32-bit signed integer | Native shader — KNOWN |
| INT16 | 16-bit signed integer | Native shader (packed ops) — KNOWN class |
| INT8 | 8-bit signed integer | Native matrix + packed shader dot — KNOWN (sdot 182.7 Gelem/s, fastest packed path measured) |
| INT4 | 4-bit signed integer, packed two-per-byte | Packed shader dot — KNOWN as a shader path. **Native INT4 *matrix* path: KNOWN-native-matrix (confirmed Jan 1, 2027, WHY phase session 1)** — `v_wmma_i32_16x16x32_iu4` is real on gfx1201: the clang builtin compiles, the instruction is in the gfx1201 disassembly, constant-fill correctness is exact (incl. signed-flag arms), **CORRECTED Jan 1, 2027 (battery session 1 verification): the session's TOPS conversions carried a 2× MAC-count error — corrected session values IU4 185.2 / IU8 93.1 TOPS; re-measured under stamped clocks (sclk median 2,516 MHz from the 9070's own hwmon — session 1's "2,200 MHz" stamp was the iGPU's clock, corrected by the settlement): IU4 309.7–374.0 TOPS and IU8 153.6–186.1 TOPS across occupancy/ILP variants — all **rig-measured** (register-resident chain rig; not library figures and not a silicon ceiling — see the settlement follow-up in BATTERY-LOG.md). Full record: BATTERY-LOG.md verification §§A/3.**. **Library-exposure caveat: NOT exposed by rocBLAS/hipBLASLt, and rocWMMA (7.2.4 headers) has no iu4 instantiation — raw-builtin access only.** Full record: fp8-2000-run/WHY-PHASE-LOG.md, INT4 added-item entry. |
| UINT8 | 8-bit unsigned integer | Native shader — KNOWN class |
| Ternary (−1/0/+1) | ~1.58 bits of information per weight (log₂3); *stored* cost is implementation-defined (BitNet packs differ; GGUF TQ types pack to ≈1.58–2 bpw) | Emulated / storage via llama.cpp TQ types — KNOWN class (packed-dot ternary legs ran in AnyChip wave work) |
| Binary (1-bit) | Sign-only weights | Emulated / shader — KNOWN class |

**Substrate note — 2:4 sparse WMMA (SWMMAC), confirmed Jan 1, 2027, WHY phase session 2:** all 11 sparse builtins on Grok's list compile for gfx1201 under ROCm 7.2.4 with his exact spellings (no `_gfx12` suffix, trailing sparsity-index argument), each emitting a real `v_swmmac_*` instruction — f32/f16/bf16 accumulations over f16/bf16, i32 over iu8 and iu4 (K=32 and K=64), and the four fp8/bf8 pairings. Constant-fill correctness is exact on every variant (kept count = K/2 per row; signed int arms included) and the index argument demonstrably steers K-selection. Issue-rate bounds (register-resident, **rig-measured** — chain-rig figures, not library figures and not a silicon ceiling): f16 sparse 97.3 effective TOPS vs dense f16 49.9; iu4 K=64 sparse 416.1 effective TOPS — the fastest matrix rate measured on this card. **Library-exposure caveat, same as INT4 WMMA: rocWMMA 7.2.4 headers contain zero swmma mentions — raw-builtin access only, no hipBLASLt path.** Session 1's "not exposed" note was a probe artifact (its `__has_builtin` sweep read the host-pass side of the output) and is corrected in WHY-PHASE-LOG.md. Full record: fp8-2000-run/WHY-PHASE-LOG.md, SWMMAC added-item entry. **Caveat added Jan 1, 2027 (battery session 1 verification): the issue-rate figures in this note (97.3 / 49.9 / 416.1) are unstamped session readings; their conversions are correct but the readings themselves are superseded as substrate figures — every WHY substrate rig reads uniformly ~1.67× higher under stamped clocks (sclk median 2,516 MHz from the 9070's own hwmon — the "2,200 MHz" in session 1's text was the iGPU's clock, corrected by the settlement), e.g. fp8_fp8 sparse 327–340 eff TOPS (the logged "192.8" for that pairing is corrected), iu4 K=64 sparse ~442 eff TOPS. See BATTERY-LOG.md verification section.**

## 5. GGUF / llama.cpp storage formats (Grok list) — 23 types

These are **storage formats with their own llama.cpp kernels**, not GEMM
formats in the torch/hipBLASLt sense. Their battery path is uniform:
**storage-only-via-llama.cpp** (KNOWN class — Q-tip and Glimmer run on them
daily). Per type, the battery asks the storage/quality/serving subset
(GRID-RULES.md); the GEMM-pick and lane questions are asked *once for the
llama.cpp vehicle*, not 23 times.

- **Legacy:** Q8_0, Q5_0, Q5_1, Q4_0, Q4_1 — per-block FP16 scales (Q*_1 adds a
  per-block minimum).
- **K-quants:** Q6_K, Q5_K (S/M), Q4_K (S/M), Q3_K (S/M/L), Q2_K —
  superblock formats with quantized sub-scales; Q4_K_M is the record's
  baseline comparator everywhere.
- **I-quants:** IQ4_XS, IQ4_NL, IQ3_S, IQ3_M, IQ3_XXS, IQ2_M, IQ2_S, IQ2_XS,
  IQ2_XXS, IQ1_M, IQ1_S — codebook (LUT) formats, several imatrix-dependent.
- **Ternary:** TQ1_0, TQ2_0 — llama.cpp's packed ternary types. (TQ1_0 is
  Cory's own upstream PR #36011's subject.)

## 6. Methods — NOT formats (Grok list, reclassified)

GPTQ, AWQ, EXL2, EXL3, HQQ, SmoothQuant — and NF4 — are **quantization
methods/pipelines**: a procedure that produces weights in some storage format,
not a number format itself. Grading them as GEMM formats would be a category
error. The battery grades them **method-vs-method at equal bits**: same base
model, same bit budget, compare quality (perplexity / fixed-set / needle) and
serving speed of the artifact each method produces.

| Method | What it actually is | Artifact it produces |
|---|---|---|
| NF4 | bitsandbytes' 4-bit NormalFloat storage + its double-quant scheme (a storage format *and* a small pipeline — dual-listed deliberately) | NF4 blocks, dequant-on-load |
| GPTQ | One-shot Hessian-based weight quantization (calibration method) | Usually groupwise INT4 |
| AWQ | Activation-aware weight quantization (calibration + scaling method) | Usually groupwise INT4 |
| EXL2 | exllamav2's mixed-precision allocation format+method | EXL2 variable-bit tables |
| EXL3 | exllamav2's trellis-coded successor (the Door program's comparison class) | EXL3 trellis codebooks |
| HQQ | Half-Quadratic Quantization — calibration-free optimizer-based method | Groupwise low-bit integers |
| SmoothQuant | W8A8: migration of activation outliers into weights, then INT8 both sides | INT8 weights + INT8 activations |
| SqueezeLLM | Non-uniform (sensitivity-weighted) codebooks plus a sparse outlier store — DZ4's closest published relative | Low-bit codes + sparse outliers |
| AutoRound | Intel's round-to-nearest tuning pipeline: optimizes rounding + clipping per block by gradient descent on a calibration set | Usually groupwise INT4 |

## 6A. Vector / lattice quantization (Grok additions, Jan 1, 2027)

The biggest genuine gap Grok found: everything else on this roster is
**scalar** — one code per value. These methods encode a *group* of weights
jointly as one code (a vector codebook or lattice point), and they hold the
best published quality at 2–3 bits — squarely the Door program's territory.
They are graded like the other methods — at the **storage/quality layer**,
method-vs-method at equal bits — not as GEMM formats.

| Method | What it is | Note |
|---|---|---|
| AQLM | Additive quantization: each weight vector is a sum of codebook vectors (multi-codebook) | Strong at ~2–3 bits |
| QuIP# | Lattice (E8) codebooks with Hadamard incoherence processing | Rotation-family relative — see the rotation axis in GRID-RULES.md |
| QTIP | Trellis-coded quantization | The published relative of our Door recipe (Hadamard + trellis-trained shared codebook) — its numbers are the Door's fairest comparison class |
| VPTQ | Vector post-training quantization: per-group vector codebooks with residual indices | Very low bit budgets |

## 6B. KV-cache role entry (Grok addition, Jan 1, 2027)

| Entry | What it is | Status |
|---|---|---|
| KIVI-style asymmetric KV quantization | Keys quantized **per-channel**, values **per-token**, at 2 bits — the two halves of the KV cache get different scale axes because their outlier structure differs | The campaign already graded **symmetric** FP8/INT8 KV (parity with BF16 KV on loss + needle to ctx 4096); the asymmetric per-channel/per-token scheme is the new part. KV is its own role in layer 5, not a weights variant — it grows with context, weights don't. |

## 7. Prior-run stragglers — measured before, missing from Grok's list

Formats the earlier programs actually ran that appear on **neither** Grok's
list nor the standard rosters. These are Cory's "any of the ones we ran before
but didn't hit" clause, verified against fp8run-SPLITS.md and the Vulkan
packed-dot harness (vulkan_batchA/fmtquant.py).

| Format | Where it already ran | Battery status |
|---|---|---|
| FP8 E1M6 (1/1/6) | Splits ladder (storage grades, 3 conditions) | Storage layer done; compute/lane layers open |
| FP8 E2M5 (1/2/5) | Splits ladder — **block-32 winner on both checkpoints** (0.0069 anchor) | Storage done; rest open. The ladder's headline reversal lives here — the battery must not lose it. |
| FP8 E3M4 (1/3/4) | Splits ladder + Batch A/B (worst unscaled, 0.1660; wins inside its window per campaign #62/#63) | Storage done; rest open |
| FP8 E6M1 (1/6/1) | Splits ladder (fails by steps in every condition) | Storage done; rest open |
| FP6 E2M3 (6-bit read literally: 1 sign + 2 exp + 3 mant) | Splits ladder (0.9447 unscaled — fails by window; block-32 rescues to 0.0284) | Storage done; rest open. **Not the same entry as Grok's FP6 E2M3 line** — same split, but Grok lists it as an ML float; here it is a *measured* format with a record, so it is rostered once (in §2) and cross-referenced here rather than double-counted. |
| FP4 E1M2 (1/1/2) | Vulkan packed-dot v2 (173.9 Gelem/s, second-fastest packed path) | Shader-path speed KNOWN; storage/error layers open |

## 8. Explicitly absent — flagged, NOT added

- **Posits** (tapered-precision floats) and **logarithmic formats** (LNS):
  zero coverage in the FP8 catalog (verified by grep during the campaign) and
  absent from Grok's original list. They are **not roster formats** — but
  Grok's second pass proposed them and Cory approved (Jan 1, 2027): one
  shared accuracy-only session (posits + log + takum, LUT decode, graded on
  real-checkpoint error, no performance work) is queued in QUEUE.md,
  Layer 2. The gap is now a scheduled session, not an open question.
- **DZ4** is not a roster entry: it is a design under evaluation
  (~/workspace/dz4-eval/PLAN.md), graded by its own plan, not by the battery.
  The battery's FP4/block legs feed it evidence; that is the whole connection.
