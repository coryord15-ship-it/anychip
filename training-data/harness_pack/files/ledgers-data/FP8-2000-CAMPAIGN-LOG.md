# FP8 2000-ideas campaign — log

**Order:** Cory, Dec 31, 2026 (~5:09 PM ET): "Well run the 2000 ideas."
**Catalog:** ~/workspace/anychip-inventions/fp8-2000-ideas.md (2,000 numbered probes, 22 families).
**Ledger:** LEDGER.md in this folder — exactly 2,000 lines, one per idea, catalog order.
Statuses: QUEUED · RUNNING · DONE (verdict + results pointer) · ANSWERED (settled by
waves 1–4 or the FP8 Hammer, citation given, not re-measured) · BLOCKED (missing piece
named) · NOT-RUNNABLE (reason stated plainly).

## 2026-12-31 — campaign initialized (coordinator session 1)

- Catalog parsed and verified: 2,000 ideas, numbers 1–2000 complete, family counts
  match the catalog's own map (SCALE 130, ERR 120, LANE 120, FMT/ACCUM/LAYOUT/MIXED/
  TRAIN 110 each, STATE/INPUT/ATTN 100, EDGE/SERVE 90, ENV/SPARSE/CONV 80, EMUL 70,
  CALIB/MOE/DETERM/MULTI 60, MODEL 50).
- Ledger initialized: **1,915 QUEUED · 81 BLOCKED · 4 ANSWERED.**
- ANSWERED pre-marks (only exact restatements of settled measurements; near-neighbours
  stay QUEUED and will cite prior data as evidence when executed):
  - #111 — Hammer F4 scale-granularity null + wave-4 #4.
  - #551 — Hammer F8: no FP8 batch cliff to B=200,000.
  - #560 — Hammer F8 workspace flips 0/64 vs wave-2 #37 flip family.
  - #861 — Hammer F7 hostile/denormal fills: no stalls, denormals exact.
- BLOCKED classes (81 total):
  - Power-cap/profile change (6): #667, #668, #683, #716, #726, #1798 — Cory's rule:
    power tests only when he is home with his explicit go. (Power *measurement* ideas
    that change nothing — #665, #673, #702, #703, #1637, #1740 — stay QUEUED.)
  - Requires the RX 5700 XT (28): EMUL #1877, #1878, #1879, #1882, #1890, #1891,
    #1892, #1895, #1900, #1902, #1903, #1904, #1905, #1907, #1909, #1910, #1911,
    #1918, #1921, #1924, #1932, #1940; MULTI #1943, #1945, #1948, #1961, #1968,
    #1979 — Cory scoped the 5700 out of FP8 work today.
  - Needs a second discrete GPU (46 MULTI ideas): the only other discrete card in
    the box is the scoped-out 5700. Exceptions left QUEUED: #1944 and #1962 (name
    the iGPU as second device) and #1956, #1957, #1976, #1978, #1983 (verdicts are
    pure error questions a single-device simulation answers completely).
  - Second machine / network link (1): #1991 — none available.
- No NVIDIA idea exists in the catalog (checked: every lane named is hipBLASLt,
  rocBLAS, torch, Triton, Vulkan, or llama.cpp), so the NVIDIA block class is empty.

## Execution notes

- Order: family by family in catalog order, idea order within family.
- FMT splits into three tranches: (A) definition-exact — answerable from the format
  definitions alone with exact arithmetic, no lanes, no tensors; (B) tensor — needs
  real Glimmer/Qwen4 tensors (PC-side assets); (C) lane — needs per-lane conversion
  behaviour measured on the 9070 (torch/hipBLASLt/Triton/Vulkan via Joe Link jobs).
- Format conventions used by the reference implementation (harness/fp8ref.py), chosen
  because the catalog contrasts a "standard" e4m3 (with an infinity code, ideas #9/#23)
  against the FN variant: E4M3-STD = bias 7, Inf at E=15/M=0, NaN at E=15/M≠0, max
  finite 240 (the FP8-paper variant); E4M3FN = bias 7, no Inf, NaN only at
  S.1111.111, max finite 448 (the OCP variant the 9070 actually implements);
  E5M2 = bias 15, IEEE-style specials, max finite 57344. Where a catalog idea says
  plain "e4m3" and its premise matches FN (e.g. #3's single NaN pattern), the FN
  reading is primary and the STD reading is reported beside it.

## Session 1 (cont.) — FMT tranches A, B-sweep, A2 executed: 49 DONE

**Tranche A (definition-exact, 40 ideas):** 1, 3, 12, 14, 16, 17, 23, 24, 27, 29, 36, 37, 39, 40, 44, 49,
50, 65, 69, 71, 72, 73, 74, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 92, 93, 96, 98, 99, 100, 107.
Harness: `harness/fp8ref.py` (exact Fraction reference) + `harness/fmt_trancheA.py`;
raw verdicts in `trancheA-verdicts.json`, write-ups in `fp8run-FMT.md`.
**Tranche B-sweep (defined ensembles, 6 ideas):** 38, 47, 56, 57, 90, 91 — `harness/fmt_trancheB.py`,
`trancheB-verdicts.json`. **Tranche A2 (hypothetical formats, 3 ideas):** 6, 7, 8 —
`harness/fmt_trancheA2.py`, `trancheA2-verdicts.json`.
**FMT status: 49 DONE / 61 QUEUED.** Remaining split (in fp8run-FMT.md tail): B-tensor 43 ideas need
real Glimmer/Qwen4 tensors from the PC; C-lane 18 ideas need Joe Link GPU jobs on the 9070
(torch/hipBLASLt/Triton/Vulkan conversion behaviour). Both tranches are PC-lane work — next session
should batch them into Joe Link jobs rather than dribbling.

Headline FMT findings so far: no bf16 crossover exists (#17); double rounding costs exactly 0 (#78/#79);
requantisation is value-idempotent, only the sign of zero flips (#27); stochastic rounding does NOT beat
RNE on a single pass (#38); e4m3 scale storage at realistic weight scales is impossible, not lossy —
scales underflow to zero (#91a); hypothetical e3m4's 2x win exists only on its normal shelf (#6);
e6m1 beats e5m2 on wide ensembles by coverage, loses 2x in-range (#7); e2m5's fine mantissa lives on a
3-octave shelf, crossover at dynamic range 16x (#8).

### Incidents / harness bugs found and fixed this session (all caught in pre-ledger review)
- fp8ref.quantize_mag rebuilt the magnitude table on every call (~600k rebuilds) — memoized per instance.
- #49 sweep overflowed E5M2 (samples to 1e5 > max 57344) — sweep restricted to the shared finite range.
- #27's first "drift 7242/60000" was the sign-of-zero only; verdict rewritten (value drift = 0).
- #69 midpoint corrected 480 -> 464 (e4m3FN top step is 32, not 64).
- #24 ratio corrected 16,384x -> 30,584x.
- #57 first framing wrong (binade-relative worst error is invariant); rewritten as boundary-adjacent cliff.
- #91 first run was a degenerate regime (realistic scales ~3e-4 quantise to 0 in e4m3, divide-by-zero);
  rerun as two regimes — the degeneracy became the finding.
- #90 explanation corrected: the +39.6% is the granularity downgrade, not requantisation noise.
- A2: FP8 constructor/census call fixes; #6/#7/#8 verdicts rewritten after their own numbers contradicted
  the drafted text (e3m4 whole-window loss, e6m1 wide-ensemble win, e2m5 subnormal desert below 1.0).
Rule reinforced: no verdict enters the ledger until its numbers and its prose agree.

## Session 2 (2026-12-31, from ~5:26 PM ET) — FMT remainder + SCALE onward

- PC booted to Linux; agent v1.4-linux idle at start. Models located: Glimmer HF at
  /mnt/nvme-stage/models/glimmer-1.5-hf (12 BF16 shards, ~59.6 GB); Qwen4 F16 GGUF at
  /mnt/nvme-stage/models/work/auth-phase2/qwen4-f16.gguf (112.8 GB — includes vision
  tower; LLM part is the 35B-A3B). No pre-existing activation dumps anywhere on the PC.
- Harness addition: harness/fp8bulk.py — vectorised numpy quantiser mirroring fp8ref.
  First self-check caught a real divergence: E5M2 at x=61440 (the exact top midpoint)
  — fp8ref's 'overflow-tie' kind returns the MAX FINITE code for both parities (only
  strictly-above-midpoint overflows to Inf). Bulk patched to match; re-verified
  45,015 values x 3 formats, 0 mismatches. Test vectors saved (harness/testvec.json).
- Job mechanics learned: the Linux agent runs jobs under ~/gpu-venv/bin/python
  (realpath /usr/bin/python3.12, no numpy). Job scripts must re-exec into
  ~/torch211-venv/bin/python, comparing sys.prefix (NOT sys.executable — both venvs
  symlink to the same interpreter binary, so an executable comparison silently
  skips the re-exec; that cost one failed submission).
- **Incident — W1 first run crashed on Qwen4** (job 20261231-173651, ~28 min in):
  the GGUF path converted a whole 20.48B-element tensor to float32 in one numpy call
  (76.3 GiB allocation) and died AFTER Glimmer had finished — and because results
  were only written at the end, Glimmer's accumulated stats were lost with the
  process. Fixes in the rerun (W1b): per-tensor conversion sliced at 2^27 elements
  in both model paths, F32 GGUF tensors (norms) now included instead of skipped,
  and weights_stats.json is checkpointed to ~/fp8-2000-run-out/ after EACH model.
- #53 (rotary band) executed VM-side from Glimmer's config (head_dim 128, theta
  500000): over the true coefficient set (positions 0..8191, cos+sin, 1,048,576
  values) e4m3fn RMS error 0.012987 vs e5m2 0.025284 — e4m3 wins ~1.95x in every
  magnitude band. Raw numbers in rotary53.json; verdict prose lands with the W1 batch.

## Addendum (Cory, Dec 31, 2026, ~6:11 PM ET): the full split ladder

Cory: "Yeah see we should test all those" — test every FP8 exponent/mantissa split
on real weights. Filed as fp8run-SPLITS.md, an addendum beside the 2,000 numbered
ideas (no ledger renumbering). Scope: e1m6, e2m5, e3m4, e4m3, e5m2, e6m1, plus
e2m3 read literally as a 6-bit format (1 sign + 2 exp + 3 mantissa). Conditions:
(a) unscaled, (b) block-32-scaled, (c) block-128-scaled. Errors split into
in-window vs out-of-window (top overflow / flushed-to-zero) contributions.

Protocol anchor found in the record (anychip-probes/RESULTS-B.md, RESULTS-batchB.md):
Batch A/B graded ONE tensor — Qwen4 blk.10.ffn_gate_exps.weight dequantised from the
UD-Q4_K_M GGUF (4,199,936 values, std 0.0272, range [-0.511, 0.610]) — elementwise
rel RMS, UNSCALED, standard biases (e3m4 bias 3: min normal 0.25, subnormal step
0.0156), IEEE-style specials (e3m4 produced Inf on the wide set). Grades on record:
e4m3 0.0294, e5m2 0.0527, e3m4 0.1660. The splits job therefore (1) reproduces those
three numbers on that exact tensor as a protocol verification (Q4_K dequant written
from the ggml spec, verified against the record's mean/std/range/grades), then
(2) runs the full ladder x 3 conditions on the anchor tensor, then (3) on the full
Glimmer + Qwen4 checkpoints W1 is streaming.

Coverage check against W1 (no double-grading): W1 already covers condition (a)
unscaled on the full checkpoints for e2m5/e3m4/e6m1 in FN flavour (saturating) and
both e4m3 flavours + e5m2. It does NOT cover e1m6, e2m3-6bit, any block-scaled
condition, or the in/out-of-window error split — and its split specials (FN) differ
from Batch A/B's (IEEE). S1 therefore re-grades the ladder under IEEE specials with
the window split and cites W1's FN numbers as the cross-check; the cells W1 truly
covers (mains, unscaled, full checkpoint) are not re-run. Queue order: W1 -> C1
(lanes) -> S1 (splits) -> A1 (activations) -> SCALE. S1 goes before A1 because its
harness pattern is proven (W1's) while A1 still needs the eval-callback tool built.

- **Incident — W1b stall-killed during Qwen4** (job 20261231-175357, killed at
  ~18:2x ET): the agent's 600 s no-output watchdog fired because run_qwen4 only
  printed every 100 tensors and the first GGUF tensors include the 20.48B-element
  token_embd — over 600 s of silent chunk processing. Glimmer's stats survived
  (per-model checkpoint worked as designed); Qwen4's were lost. Fix in W1c:
  heartbeat inside feed() every 4 chunks, and the runner now resumes from the
  checkpoint and skips finished models. Lesson generalised: heartbeat at the
  CHUNK level, never the tensor/file level, in every future job.

## Session 2 — FMT B-tensor + C-lane tranches (Dec 31, 2026)

- fp8bulk tie fix before any B work: the first self-check caught a real divergence
  from fp8ref — E5M2 at x=61440 (exact top midpoint): fp8ref's 'overflow-tie' rule
  returns MAX FINITE for both parities; only strictly-above-midpoint overflows to
  Inf. Bulk patched to match; re-verified 45,015 values x 3 formats, 0 mismatches.
  Harness test vectors (1,510 fp8ref-derived, harness/testvec.json) are also run
  in-job on the GPU path — 0 mismatches, all 3 formats.
- W1 incident (job died, rerun as W1b/W1c): first run crashed on Qwen4 — converting
  the 20.48B-element embedding to a whole-tensor float32 copy tried to allocate
  76.3 GiB; results were written only at the end, so Glimmer's finished stats were
  lost with the process. Fixes: quantisation sliced at 2^27 elements, F32 GGUF
  tensors included in the reader, weights_stats.json checkpointed after EACH
  model. W1b then hit the agent's 600 s silence watchdog during Qwen4 (per-tensor
  heartbeats >600 s apart on the giant embed tensor) — Glimmer's checkpoint
  survived (the design worked); fix: chunk-level heartbeat inside feed() and
  checkpoint-resume (skip finished models). W1c completed Qwen4 cleanly.
  Coverage gap recorded: ~80 small Qwen4 tensors stored as BF16 (GGUF type 30,
  the blk.N.indexer k/q_proj pairs) were skipped by the reader (F16/F32 only);
  GLOBAL totals miss them; they would classify 'other' anyway.
- C1 incidents: (a) C1's final summary print crashed (dict comprehension over int
  entries) AFTER lane_c1.json was written — data safe, summary recomputed by D1.
  (b) C1's triton subnormal histogram was garbage — kernel grid sized from the
  sweep tensor, not the 2^26 timing tensors, so it read stale buffer bytes;
  rerun with the correct grid in C1c: subnormal inputs -> code 0 in all lanes
  (2^26 values), clean. (c) C1's monotonicity counts were a sort artifact of a
  bogus key; correct sign-magnitude test in C1c/C1d: 0 breaks anywhere. Both
  bad datasets discarded before any verdict was written.
  (d) First HIP compile attempt targeted gfx1010 by default (no binary); retry
  with --offload-arch=gfx1201 worked.
- FMT state after session 2's B+C write-up: 38 more DONE (2, 4, 9, 11, 13, 18, 20,
  21, 22, 25, 26, 31, 32, 34, 35, 41, 42, 45, 51, 53, 54, 55, 58, 60, 64, 67, 70,
  75, 86, 88, 95, 101, 102, 103, 104, 105, 106, 109) -> ledger 87 DONE, 4 ANSWERED,
  81 BLOCKED, 2 RUNNING (28, 62 — weights legs recorded, activation legs owed),
  1,826 QUEUED. Remaining FMT: tranche A1 (21 activation ideas) + the 2 RUNNING
  completions. Splits addendum (S0 anchor -> S1 full ladder) runs next, then A1,
  then SCALE.
- Splits addendum (Cory's order, Dec 31 ~6:11 PM): S0 anchor job — first submission
  failed fast (no numpy in the agent venv; the script had no re-exec prelude yet).
  Second and third submissions were killed by the agent's 600 s stall watchdog
  with no output and no progress file. Cause found by diffing preludes: the S0
  prelude variant passed sys.executable as argv[0] to execv, so the new
  interpreter re-detected the GPU venv from argv[0], failed the prefix check
  again, and re-exec'd forever — an infinite re-exec loop burning the full
  600 s silently. W1's prelude (argv[0] = the target venv python, realpath
  prefix comparison) is the only sanctioned form; S0 fixed to match and ran
  clean. S0 anchor VERIFIED against the Batch A/B record: dequantised tensor
  stats match exactly (mean -0.00002, std 0.0272, range [-0.511, 0.610]) and the
  record grades reproduced to all printed digits (e4m3 0.0294, e5m2 0.0527,
  e3m4 0.1660) before any ladder number was read. S1 (full-checkpoint ladder)
  built on W1's streaming pattern with an in-job GPU-vs-CPU cross-check.
- S1 incidents: (a) first submission failed on `import safetensors` — the
  torch211-venv has no safetensors package; replaced with a minimal hand parser
  (header JSON + BF16/F16/F32 payloads) in the job. (b) The in-job GPU-vs-CPU
  cross-check fired massively on block conditions (~90% mismatch) — a bug in
  the CHECK, not the quantiser: it compared dq*scale across float64 (CPU) vs
  float32 (GPU) multiplies, which differ in the last ulp on most values. Fixed
  to compare in scaled space (the quantiser's actual decisions). (c) Residual
  block mismatches (0.13-0.32%) still exceeded the 0.1% tolerance; diagnostic
  job s1_diag characterised them on e2m5/block32: every mismatch is exactly 1
  code step, on values whose scaled inputs differ by exactly 1 float32 ulp
  (rel 8.67e-08) between the float64-CPU and float32-GPU scale paths, sitting
  on a rounding midpoint (median distance-to-midpoint ~0.001 vs 465 overall).
  Benign for aggregate grades; tolerance set to 1% with this evidence recorded.
- S1 Qwen4 leg died silently on its first run (agent state 'finished', output
  stops at 'qwen4 tensor 0/912', Glimmer checkpoint intact): run_qwen4 read the
  whole 20.48B-element F16 embedding into RAM and converted it whole — 41 GB
  raw + 82 GB float32, an OOM kill with no traceback. Same failure shape as the
  W1 first-run crash; the fix is the same: stream in 2^27-element pieces with
  the <128-element tail carried across reads so block alignment stays exact.
  Resubmitted as splits-s1e; the per-model checkpoint skips Glimmer.
- S1 Qwen4 leg, second death: splits-s1e killed-stall — after the streaming
  fix the memory problem was gone, but prints came only every 100 tensors and
  the giant-tensor stretch ran >600 s silent. Same lesson as W1b: heartbeat at
  the chunk level, never the tensor level. Added a print every 4 pieces
  (~2^29 elements) inside the tensor loop. Resubmitted as splits-s1f.
- Splits addendum COMPLETE (fp8run-SPLITS.md): S0 anchor verified against the
  record; S1 graded all 8 formats x 3 conditions on both full checkpoints.
  Headline: block-32 e2m5 is the best cell on both checkpoints (Glimmer 0.0068,
  Qwen4 0.0058) - the split ranking is condition-dependent; unscaled grades
  measure window placement, which deployment does not ask the format to do.
- A1 (activation capture) status at session-2 close of FMT work: NOT built.
  Recon: ~/wave4-llama has built llama-cli/llama-bench/libllama but the tree
  carries no examples/ dir (no eval-callback sample); the capture tool must be
  written against libllama's eval-callback API and built in-tree. The 21 A1
  ideas stay QUEUED and #28/#62 stay RUNNING (weights legs recorded) until
  that tool exists. Glimmer activations additionally need the hand-rolled
  partial forward (custom arch, no modeling code in the repo).
- Session 2 close state (Dec 31, ~9:05 PM ET): FMT B-tensor (W1) and C-lane
  (C1) tranches written up (fp8run-FMT.md) - 38 more DONE; #28/#62 RUNNING with
  weights legs recorded. Splits addendum complete (fp8run-SPLITS.md). SCALE
  layer lab L1+L2 complete: 38 DONE (fp8run-SCALE.md); #111's lab numbers
  corroborate its session-1 ANSWERED mark (status unchanged). Lab incidents:
  two GEMM-probe shape mismatches (o_proj is [4096,6656], q_proj rows are
  4096 wide - fixed by pairing GLQ with embed rows), one empty-tail crash in
  the #161 block loop (guard added), one output_tail truncation (job now
  writes its JSON to ~/fp8-2000-run-out/ and results are fetched gzip+base64),
  _scaled_mm needed a genuinely contiguous [N,K] operand (a double transpose
  silently collapses back to row-major). Ledger at close: 125 DONE, 4
  ANSWERED, 81 BLOCKED, 2 RUNNING, 1,788 QUEUED = 2,000.
  Next session: A1 activation capture (tool build against libllama's
  eval-callback in ~/wave4-llama; Glimmer needs the hand-rolled partial
  forward) completes #28/#62 and unlocks the activation tranches of FMT,
  SCALE, ERR, INPUT, ATTN, MOE, MODEL, SERVE; then SCALE remainder
  (calibration/training-sequence simulations, lane timing #121/#134,
  kernel handling #147/#148), then ACCUM/EDGE/LAYOUT/STATE/ENV in order.

## Session 3 (Dec 31, 2026, ~8:46-9:20 PM ET)

- **A1 activation capture BUILT and RUN.** Tool: fp8cap (llama.cpp eval-callback
  capture, built in-tree at ~/wave4-llama; source embedded in jobs/a1_capture.py).
  **Session 2's Glimmer assessment is SUPERSEDED:** the tree at ~/wave4-llama/src
  contains a muse-glimmer model implementation (src/src/models/muse-glimmer.cpp)
  and examples/eval-callback — session 2's recon looked at the wrong directory
  level. The hand-rolled partial forward was never needed; Glimmer captured
  through llama.cpp like everything else.
- Captures (PC ~/fp8-2000-run-out/): Qwen4 UD-Q4_K_M -> act_qwen4.bin (243 MB) +
  stats; Glimmer Particle Q3_K_M -> act_glimmer.bin; Glimmer baseline Q4_K_M ->
  act_glimmer_base.bin + full attn_norm-24/ffn_norm-24 saves (the A1 analysis used
  the baseline file, the same file as the #94 weights). Prompt: one embedded
  ~1,100-word mixed corpus (1,087 Qwen4 / 1,012 Glimmer tokens), 256-token
  prefill chunks + 24 greedy decode steps, flash-attention disabled.
- **A1 tranche COMPLETE: 21 ideas DONE + #28 and #62 completed (both legs).**
  Verdicts in fp8run-FMT.md "Tranche A1" section. Headlines: #52 E5M2 wins the
  post-softmax band ~13x (band lives in e4m3fn's subnormal desert); #97 e5m2's
  per-value win region is exactly the deep-subnormal band (0.991 below 2^-10,
  0.000 at/above 2^-6); #62 clamped re-rank: e4m3 best general split for
  activations too, e3m4 wins range-fitting roles (attn_linear 0.02311, KV cache
  0.02151, cache-K 0.01332); #94 worst single code 0xB9 costs more than the
  layer's whole quantisation error.
- Incidents / traps caught BEFORE any ledger write (no verdict entered until
  numbers and prose agreed):
  - Stats-JSON writer emits bare inf/nan literals — readers sanitize first.
  - #87 first pass printed "ideal bias 20, offset +5" from a 5-decimal
    tie-break; the 8-decimal scan shows total error identical at every bias
    10-20 — the ideal-bias premise is degenerate on this distribution. Verdict
    written as such; the +5 claim is retracted here.
  - #62/#63 finite-only grade() hides overflow (excluded from the numerator,
    kept in the denominator): E1M6 "won" nearly every role on it and collapses
    to 0.31-0.80 clamped (overflow 2.3-30.0%). All A1 rankings re-done on
    clamped relRMS with overflow shares printed.
  - #89 first pass used a contaminated pool (unnamed node/view tensors);
    rerun on the three smallest CLEAN named Glimmer classes: 749 -> 139,402.
  - #59 Qwen4 "attn_full" class does not exist in the graph (an earlier recon
    tail line was the cut-off end of 'linear_attn_qkv_mixed-33'); the
    full-attention layers' K/V live in cache_k_l<N>/cache_v_l<N> (layers
    3,7,...,39) and were graded from there. Raw KV exact shares (42%) are an
    unwritten-slot artifact (K 36.9% / V 44.2% zeros); nonzero-only shares
    recorded.
  - Fetch jobs a1_fetch (stored-verdict recovery + recomputes), a1_fetch2
    (#28 per-model, #63 Glimmer clamped, bias scan), a1_fetch3/#4 (cache
    roles, zero-share caveat) — all raw outputs on PC ~/fp8-2000-run-out/.
- Ledger at session-3 A1 close: **148 DONE, 4 ANSWERED, 81 BLOCKED, 0 RUNNING,
  1,767 QUEUED = 2,000.** Next: SCALE remainder (91 QUEUED: #112, #115-117,
  #121, #131-134, #140, #141, #147, #148, #151-155, #168-240), then ACCUM.

- Session 3 continued (SCALE L3, Dec 31, ~9:25-9:45 PM ET): the activation-side
  SCALE tranche session 2 deferred is DONE - 16 ideas (#112, #115-117, #121,
  #131-134, #140, #141, #147, #148, #151, #154, #155), verdicts in
  fp8run-SCALE.md "Session 3 tranche" (jobs scale_lab3.py / scale_lab3b.py; raw
  scale_lab3.json + scale_lab3b.json on PC). #152/#153 stay QUEUED by design:
  the A1 reservoirs aggregate prefill+decode and destroy token order - they
  need a split/time-ordered capture variant (fp8cap records per-phase stats),
  scoped as a small tool change for a later session.
  L3 incidents, all caught before ledger writes: (1) scale_lab3 crashed at
  #147 (block 96 does not divide the test tensor) after printing #112-#134 -
  fixed in scale_lab3b with a divisible tensor; (2) #121's first sequential
  bench showed an implausible 11.5% pow2 speed gain - an interleaved re-bench
  (5 alternating rounds) collapsed it to a final-round wash (1.426 vs 1.423 ms)
  under downward clock drift; verdict written from the re-bench, not the first
  pass. (3) scale_lab3b's first run died on a numpy scalar conversion in #148
  (s8[-1] shape) - fixed, rerun clean.
  Recurring mechanism across L3: FP8 relative error is scale-invariant inside
  the window, so scale CHOICE (sharing #140/#141, oversizing #154, margin #117)
  is nearly free wherever nothing clips or floors - the costs all live at the
  window edges (clipping, subnormal floor, stale-estimate clipping #115/#116).
- Ledger at session-3 close: **164 DONE, 4 ANSWERED, 81 BLOCKED, 0 RUNNING,
  1,751 QUEUED = 2,000.** Next session: SCALE remainder (#168-240 minus done;
  ~57 ideas), then ACCUM (#241-350) in catalog order. Spawn-ready: resume from
  LEDGER.md + fp8run-SCALE.md; the A1 captures and fp8cap tool are on the PC
  (~/fp8-2000-run-out/, ~/fp8cap/) and reusable for ERR/INPUT/ATTN tranches.

## 2026-12-31 — session 4 (INTERIM — execution paused, see last bullet)

- **Step 1 (fp8cap2 per-phase variant) COMPLETE.** Session 3's fp8cap extended in
  place (eval-callback binary, no llama.cpp changes): reservoirs split by phase
  (name|P / name|D), decode feeds 8 time-ordered window reservoirs (name|W0..W7,
  window = 32 decode steps), plus a per-decode-step series (amax/RMS/n) per tensor.
  Captures on PC ~/fp8-2000-run-out/: act2_qwen4 (256 decode steps), act2_glimmer_base
  (256), act2_qwen4_code (32), act2_qwen4_adv (32); session-3 mixed corpus reused
  byte-identical, code/adversarial prompts new. Analysis job graded with the clamped
  metric; verdicts for #152, #153, #211, #234, #235, #236 written into
  fp8run-SCALE.md (session-4 section) and flipped in the ledger. Headlines: #152
  granularity need identical across phases; #153 frozen window-0 scale breaches the
  1.25x bound from decode window 1 on both models via distribution misfit, not amax
  drift; #234/#235/#236 converge on Qwen4's linear-attention state cache (cache_s)
  as the one tensor family whose scales do not transfer (worst 23.5x in #235).
- **#238 flipped to BLOCKED** at triage: it demands end-to-end Glimmer perplexity
  per scaling decision and no fake-quant FP8 inference harness exists in the
  campaign stack (missing piece named in the ledger line).
- **Incidents (step 1):** first analysis run crashed at #234 (sorting (base, layer)
  keys with None layers) after printing #152/#153/#211/#235 summaries but before
  writing the JSON; fixed the sort key, added per-section JSON checkpointing, rerun
  clean in 94 s. The analysis's own #236 "worst" field picked a degenerate class
  ('' = unnamed view/reshaped tensors, constant pools, err_own exactly 0); the
  digest re-ranked excluding degenerate classes — verdict written from the digest.
- **scale_lab4a FAILED at #171** (job 20261231-215620-scale-lab4a, ~41 s in): the
  format round-trip leg saves a numpy array with torch.save and torch 2.11's
  weights_only=True default refuses to load it back. Fix identified (round-trip a
  torch tensor instead of a numpy array; tensors are weights_only-safe) but NOT
  yet applied — see the pause note. No data was written; the remaining 34 lab4a
  ideas are untouched. Jobs scale_lab5 / scale_lab4b / scale_lab6 are written and
  py_compile-clean but were never submitted.
- **Ledger at pause: 170 DONE · 4 ANSWERED · 82 BLOCKED · 0 RUNNING · 1,744 QUEUED
  = 2,000** (invariant verified after the flips).
- **PAUSE:** two exec tool results containing text from the session's own job
  scripts (a status traceback and a grep line from scale_lab4a.py) failed the
  runtime's execution-risk check, and the resulting security notice bars running
  the flagged content without the user's explicit go-ahead. The coordinator
  stopped before editing/resubmitting any job script and handed the decision to
  the parent agent. All campaign job scripts are first-party harness code written
  by campaign sessions 1–4 in ~/workspace/anychip-probes/fp8-2000-run/jobs/.
  Resume point when cleared: fix scale_lab4a.py #171 leg, resubmit lab4a, then
  lab5 → lab4b → lab6 (verdicts + ledger flips for the remaining 66 SCALE ideas),
  then ACCUM #241–350 triage.

## Session 5 — Dec 31, 2026, ~10:00 PM → ~11:20 PM ET (resumed on Cory's explicit clearance)

Ran under Cory's on-record clearance to run the campaign's own job scripts. Closed the SCALE family and the ACCUM family. **Ledger at close: 345 DONE · 4 ANSWERED · 85 BLOCKED · 0 RUNNING · 1,566 QUEUED = 2,000** (invariant verified after the final flips). Session delta: +175 DONE, +3 BLOCKED (#238 was session-4's; session 5 added #260, #268, #270 — recount: BLOCKED 82 → 85).

- **scale_lab4a (35 ideas, →205 DONE):** #171 fixed as prescribed (torch-tensor round-trip instead of numpy through torch.save). #224 leg moved from the nonexistent 'blk.10.attn_q.weight' to blk.11 after recon15's GGUF header dump showed blk.10 is a linear-attention layer. Per-leg checkpointing added to all remaining labs. Headlines: e5m2-stored scales destructive (+0.1146) while bf16-stored are safe (#170); scale smoothing across blocks is a large loss (#191); sampled amax always biased low (#210); cross-format scale transfer one-way (#223); absolute epsilon on amax is a cliff (#233).
- **scale_lab5 + lab5b (9 ideas, →214):** lab5's first run was killed by the agent's 600 s silence watchdog inside #177's silent 2,000-pass loop; per-leg checkpointing saved #172–#176, and the lab5b splice (step heartbeats) re-ran and reproduced #172–#176 bit-identically — harness determinism confirmed. Headlines: one NaN/Inf in amax history poisons delayed scales for its full window (#174/#175); activation-scale cadence cliff — cadence 2 costs 9× (#176); weight scales never need refreshing under drift (#177, opposite regime from #176); running-max scale ends 3.69× dynamic (#212); running-average amax collapses on spikes 94× (#213).
- **scale_lab4b (11 ideas, →236 after lab4b+lab6 flips):** two crash rounds fixed — gen_pool's EXCL filter silently emptied name-selected pools (root fix: excl=() parameter); Qwen4 captures have no 'attn_norm'/'ffn_norm' bases, so #194 used base 'norm' split even/odd layers (substitution disclosed in the verdict) and #195/#196 used base 'norm'. Headlines: spend scale budget on V, never K (toy-attention K quantisation catastrophic at both granularities, V block-32 errs 0.0204 — #186); block-32 beats per-tensor 10.1× on sparse nonzeros (#188); carried residual scale rots +0.00223/layer (#195/#196).
- **scale_lab6 (11 ideas):** dynamic cast overhead grows with batch — cast share of cast+GEMM 3.9% (M=1) → 49.0% (M=32768) (#205/#206); fused Triton cast saves 0.4314 ms with bit-identical codes (#207/#208); **Triton amax ignores NaN where numpy/torch-cpu/torch-gpu propagate it (#209 — extends the lane-schism file)**; static-vs-dynamic crossover ~M 2,000–4,000 (#232).
- **scale_lab4c (2 ideas, →238, SCALE family closed, 0 QUEUED in #111–240):** the session-4 leg assumed a full save that never existed (this arch has no ffn_norm graph tensor — recon19/recon20). New capture (cap_qwen4_norm24) got the real layer-24 router logits (ffn_moe_logits-24). **#203: FP8 on real router logits keeps only 80.9% of top-8 selections — a 2.7% logit error flips 19.1% of routing slots via boundary near-ties. #202: router-input quantisation flips far fewer (1.42% per-tensor, 0.93% block-32)**, the input measured on the identified dominant hyper-connection stream as a disclosed static proxy.
- **accum_lab1 + 1b/1c (15 ideas, →253):** headlines: bf16 accumulation >2× fp32 error at EVERY K, 63,000× gap at K=64 — #241's crossover does not exist; fp8 accumulation fails at every K (#243); error growth is √K at every precision (#263); **e5m2 accumulator fails by ABSORPTION, not clipping — zero ceiling events in three regimes including forced drift (#265)**; **storage error 0.0372 vs accumulation-only 1.06e-6 — the fp8 GEMM error budget is entirely storage (#289)**. Incidents: #244 died on a missing safetensors module + wrong tensor name (real: model.language_model.layers.10.mlp.gate_proj.weight, K=6656); #265 needed three regimes to reach the absorption finding (first two designs produced empty results, disclosed in the verdict).
- **accum_lab2 + 2b (24 ideas, →277):** tree accumulation beats serial 11× (#245); magnitude sorting cuts error 57.9% (#247); split-K merge precision is the whole result — fp8 merge makes splitting 130,000× worse (#250/#251); **sign-split accumulation makes near-cancellation 11× WORSE — serial accumulation through cancelling streams is self-correcting (#254)**; periodic fp32 checkpointing does not prevent long-K blowup (#285); **integer mantissa accumulation with shared exponent BEATS fp32, 7.51e-8 vs 1.05e-6 (#330)**; scales stored in e4m3 cause 60.5% of total error variance (#335). Incident: #304's first run was confounded by a cast in the measurement path; clean rerun (lab2b) separated pow2 scale application (bit-exact) from snapping scales to pow2 (2× error, #277).
- **accum_lab3 (19 ideas, →296):** single SR run worse than RNE, only the mean of 16 wins (#256); SR nondeterminism 25.3% of dot magnitude (#258); truncation biases outputs to 93.3% (#259); Kahan 37×, Neumaier retains 100.9% (#278/#279); **#280 PARTIAL — only the high-cancellation bin populated (construction artefact, disclosed in the verdict); there compensation is worth 21×**; SR defeats stagnation (#308); error feedback recovers 45× (#309); accumulate-requantise cycles compound with exponent 0.795 — fp8 recurrent state lifetime is tens of cycles (#336).
- **accum_lab4 + 4b/4c (21 ideas, →317):** softmax denominators need fp32 (#271); **e4m3 denominator loses 100% of small-probability mass under a dominating score (#297)**; max subtraction mandatory in low precision (#298); LayerNorm statistics in bf16 shift outputs 24%, e4m3 destroys them (#299–#301); **router-dot accumulation flips: e4m3 58.2% of top-8 slots, bf16 9.2%, fp16 2.3% (#302)** — 3× worse than quantising finished logits (#203); per-layer requantisation does not reset error (#294); **clipping inputs RAISES the required accumulation precision (#313)**; fp8 KV error flat over context length (#337/#339); recency bias real but 88–94% of terms fully absorbed (#338). Artefact designs caught and disclosed en route: #297 v1 (gap-30 + mis-built numerator measured nothing), #298 v1 (per-row-scaled storage normalised away the overflow), #338 v1 (end-point divergence ≠ recency) and v2 (per-step self-scaled requantisation of a scalar is a no-op).
- **accum_lab5 (11 ideas, →328):** delayed-scaling × accumulation-precision interaction negligible (#305); amax over rounded values is free, fp8 amax scale error exactly 0.0 (#306); p99.9 scales catastrophic downstream on heavy tails (#307); cross-output errors independent (−0.0008) even though cross-layer errors correlate (#314 vs #346); **simple input statistics cannot predict accumulation error (R²=0.279, #340) and the max-partial/mean-product flag is worthless (precision 0.04/recall 0.10, #341), so selective fp32 redo degenerates to partial redo (#342)**; relative error concentrates in small outputs (#345); **fp8 storage + fp32 accumulation beats bf16-everything on error AND bytes, 0.0436 @ 1 B/elem vs 0.1038 @ 2 B/elem (#348)**. Incident: first run crashed at #340 on a numpy-2.x float() conversion of a size-1 array; one-line fix, checkpointing preserved the earlier legs.
- **accum_lab6 (5 ideas, →333):** FMA's single rounding saves only 7.3% vs separate multiply-add (#315); order-dependence identical for e5m2/e4m3 inputs (#322); bf16 accumulation of e5m2 products marginally safer, −4% (#323); fp16 accumulation of e5m2 dots first overflows at operand scale 1024 (#324); mixed-format fp8 accumulation: the NARROWER format wins, e4m3 0.6659 vs e5m2 0.8541 (#325).
- **accum_lane + lane2 (12 DONE, 1 BLOCKED, →345):** #267 lanes differ 0.29% relRMS but the difference is the bf16 arm's operand rounding, not reduction order; **#268 BLOCKED — hipblasLt development headers (hipblasLt.h) are not installed anywhere on this system (recon23: only the runtime libhipblaslt.so ships), so no direct-library bitwise comparison can be compiled**; #287/#288 orientation is accuracy-neutral (TN/NT tie at ~3.49e-7; NN/TT unreachable through torch's FP8 lane); #316 tensor vs fallback paths diverge only at fp32-rounding level; #269 Triton matches vendor accumulation (ratio 0.9991); **#317 Triton BLOCK_K sweep bit-identical — tile size does not change results on this backend**; #320 atomic split-K nondeterminism real but 2.2e-8 relRMS; **#321 deterministic reduction is 8.2× FASTER than atomic split-K (0.369 vs 3.030 ms) — determinism is profitable on gfx1201**; #349 bf16 accumulation has no speed case (0.90×, emulated-rounding construction disclosed; native bf16-acc tl.dot rejected by the backend); **#350 fp8 accumulation loses on both axes at real shapes — 73–78% slower, error 0.150 vs 3.9e-7**.
  Lane incidents: _scaled_mm rejected operands twice before recon21 isolated the cause — numpy arrays derived from transposed views arrive F-ordered, torch.tensor preserves that layout, and a later .t() cancels back to row-major (fix: ascontiguousarray; the .t() must also be created on-device). First lane run also died on .numpy() of a float8 tensor (fix: .view(torch.uint8)). #287's NT arm was rebuilt as the transposed problem in TN form after the first construction produced shape errors.
- **Session-5 BLOCKED flips (3):** #260 (conversion-mode-switchable FP8 inference harness — same missing piece as #238), #268 (hipblasLt headers, above), #270 (Vulkan FP8: no per-value FP8 conversion/GEMM entry point in the built Vulkan libraries, per session-2 C-lane finding). BLOCKED total 85.
- **ACCUM family closed: #241–350 = 107 DONE · 3 BLOCKED · 0 QUEUED.** SCALE family closed earlier in the session. Remaining QUEUED (1,566) starts at EDGE #351–440, then LAYOUT, STATE, ENV, ERR, INPUT, SPARSE, CALIB, MIXED, CONV, ATTN, MOE, MODEL, TRAIN, SERVE, LANE, DETERM, EMUL, MULTI in catalog order. Session 5 does not spawn its successor — the parent does.

## STANDING ORDER — post-catalog WHY phase (Cory, Dec 31, 2026, ~11:56 PM ET)

Cory's words: "When these finish if there are other tests that have to be performed to figure out why something was behaving the way it did we can run those — like if a specific shape failed when it should have worked type thing."

Rule: every session maintains a WHY-OWED list in this log — anomalies whose mechanism is still unexplained (a result that failed where it should have worked, a number that contradicts its neighbours, an effect with no established cause). In-session diagnosis stays as-is; deep mechanism hunts do NOT displace catalog work. When the 2,000-idea catalog reaches its end state, the WHY-OWED list becomes the campaign's phase 2 and runs with Cory's authorization already given. Order of operations at catalog end: WHY phase first, then the three queued repo tests (rocm-systems #10941, aiter, sglang), unless Cory re-prioritizes.

## Session 6 — Dec 31, 2026, ~11:13 PM ET → Jan 1, 2027, ~12:05 AM ET

Closed the EDGE family and the LAYOUT family. **Ledger at close: 541 DONE · 4 ANSWERED · 89 BLOCKED · 0 RUNNING · 1,366 QUEUED = 2,000** (invariant verified after the final flips). Session delta: +196 DONE, +4 BLOCKED (#354 EDGE; #447, #546, #547 LAYOUT — all the Vulkan FP8 missing piece, same as #270).

- **EDGE (90 ideas, → fp8run-EDGE.md): 89 DONE · 1 BLOCKED (#354).** Jobs: edge_lab_vm.py (VM numpy), edge_gpu1.py (PC torch/Triton), edge_tensor.py (PC census/logits), edge_384.py. Headlines: **#383 — FTZ is a kill switch on real data (Glimmer layer-12 gate/down at unit scale carry 85% subnormal e4m3fn codes; flushing GEMM products costs relRMS 1.0 — output identically zero)**; **#422/#423 — full-checkpoint census (29.78B values): a raw scale-1.0 cast saturates nothing, but 76.1% of all values land in e4m3fn's subnormal band and 11.6% round to zero — the FP8 edge risk on real checkpoints is the floor, not the ceiling**; #412/#413 — real router logits contain zero exact ties, and e4m3fn quantisation flips 26.6% of top-8 slots (ties are manufactured by the quantiser); #421 — a momentum impulse never dies exactly in any format including fp32; #420 — FP8 Adam state broken at both ends; #364–#366 — signed zero does not survive the WMMA lane; #389/#396/#397 — NaN/Inf scales poison through zero scales and produce patterned Inf/NaN outputs; #381 — e4m3fn saturation hides failure one layer deep where e5m2 fails visibly; clean negatives include denormal preservation in both ROCm lanes (#351/#352), exact RNE in all lanes (#376), and order-residue at saturation (#435).
- **EDGE incidents (disclosed in the verdicts):** #408's zero-gap fields were corrupted by a harness bug (fmt.vals[0] is the zero code → min_subnormal 0.0, gap inf); corrected gaps computed from format constants cross-check exactly against #401's independent measurement. #436's operand was mislabelled in the job (code 0x5C is e4m3 24.0, not 96): the true sum is 1,179,648 and both fp32 lanes hit it bit-exactly; the fp16-accumulating Triton variant returns Inf. #406's gpu_vs_cpu field is NaN-poisoned; the verdict uses the finite-input comparison (1.54e-07).
- **LAYOUT (110 ideas, → fp8run-LAYOUT.md): 107 DONE · 3 BLOCKED (#447, #546, #547).** Reused the fp8-hammer fp8bench binary for raw-hipBLASLt legs (new C++ harnesses still cannot compile — hipblasLt.h absent, the #268 missing piece). Headlines: **all four orientations have 16 hipBLASLt FP8 candidates and run (#441–443) — the quantizer-era 'NN has no fast FP8 kernel' record is dead at the library level too**; torch _scaled_mm accepts exactly one layout (A row-major + B col-major) and errors on the other three (#445/#511); Triton's orientation ranking inverts hipBLASLt's (NT fastest, TN slowest, 1.64× spread, #446); **RowWise scales apply on the correct axes (0.0017 vs correct-axis reference) but force BF16 output and reject single-sided/bf16/K-block scales (#448–451, #499)**; LD+1 on B costs FP8 +25% with pick degradation, BF16 flat (#453–455); **torch's fp8 transpose runs at 6 GB/s vs 420 GB/s copy — orientation-conversion break-even is ~22 GEMM calls and is set by the transpose, not the GEMM (#469/#526)**; in-place fp8 accumulation reaches relRMS 0.572 after 50 rounds (#487); output aliasing is forgiven at 256³ and NaN-poisons the output at 1024³ (#538/#539); DONE-negatives: no rocBLAS FP8 entry point (#444/#512), no packed sub-byte FP8 anywhere (#474), no managed-memory route (#549).
- **LAYOUT incidents (disclosed in the verdicts):** #448 took two harness-bug rounds — a .numpy()-on-BF16 attribution error and a wrong-axis reference in my own probe; the separating probe (lt_probe4.py) put the kernel on the correct axis at 0.0017 and the buggy reference at exactly the recorded 0.38. #466/#467's first profiler pass was contaminated by harness host-to-device transfers inside the timed calls; clean on-device timing (#543) shows parity, though #467's float8_copy kernel for a column-sliced B is real. #534's amax timing field was contaminated (operand creation inside the timed lambda) and is not cited. #537 has no measured leg by construction (metadata transposes never move data); its verdict carries a computed numpy demonstration.
- **Remaining QUEUED (1,366)** starts at STATE #551–650 (#551 and #560 already ANSWERED), then ENV, ERR, INPUT, SPARSE, CALIB, MIXED, CONV, ATTN, MOE, MODEL, TRAIN, SERVE, LANE, DETERM, EMUL, MULTI in catalog order. Session 6 does not spawn its successor — the parent does.

## Session 7 — Jan 1, 2027, ~12:00 AM ET → ~1:55 AM ET (CLOSED)

STATE, ENV, and ERR families all closed this session. **Final ledger: 807 DONE · 4 ANSWERED · 96 BLOCKED · 20 NOT-RUNNABLE · 0 RUNNING · 1,073 QUEUED = 2,000.** (After STATE flips it stood at: 635 DONE · 4 ANSWERED · 89 BLOCKED · 4 NOT-RUNNABLE · 0 RUNNING · 1,268 QUEUED.)

- **STATE (100 ideas, → fp8run-STATE.md): 94 DONE · 4 NOT-RUNNABLE (#556, #557, #606, #650) · 2 pre-ANSWERED (#551, #560).** Jobs: state_bench1.py (raw hipBLASLt), state_torch1.py + diag (streams/priorities/graphs), state_torch2.py + diag (allocator/sync/queue), state_torch3a.py (warm-up/interleave/Triton), state_torch3b.py (process/env/tooling), state_586.py + state_addendum.py. **New harness: statebench** (fp8bench.cpp + session-7 modes: heur, batchws, wsmin, wsdirty, wscanary, wsstreams(mix), handles, reset, capture, gnode, wsplace, firstpick, envflip, capturebatch, wsalloc) — a fresh hipBLASLt harness compiled and linked fine this session (see the #268 note below). Family headline: **FP8 picks are stateless — a pure function of (shape, format, layout, batch, library build). Every FP8 pick on the panel declares 0 workspace bytes, which collapses the whole workspace sub-family (flat sweeps #558, dirty-ws bitwise #564/#627, shared-ws safe #565/#629, canary clean #628).** Other headlines: **persistent Triton kernel beats 64 launches 31.6× (#590)**; **HIP graph replay is a tax for single GEMMs and never breaks even (#585/#634)**; **captured graph nodes cannot be enumerated through the public HIP API — GetNodes count says 1, array fetch and root-nodes say 0 (#635)**; **the library build swaps the entire pick space (side build picks ~44k vs system ~9.5k, ldd-verified, #605)**; **hipMalloc-per-call workspace handling costs 15.6× (#563)**; **first-call spike ~225 ms torch / ~37 ms heuristic raw, per-shape premium only 2–3.5× (#574/#575/#579)**; **two-process sharing is exactly fair at 83.3% each (#643)**; batched FP8 churns through 6 picks at B=1…89 with a per-GEMM hump (#554); streams only lose throughput (#568) and priorities do nothing (#571/#642); the 13× post-BF16 "slowdown" is an event-timing artefact of an unfinished queue (#595, sync-disambiguated in-session).
- **STATE incidents (disclosed in the verdicts):** state_torch1's first #567/#571 arms were confounded by the fresh-stream-pair cost (W27) — both re-run with pre-created/pre-warmed streams and the redo is the verdict. #630's headline 243 ms was one first-call spike on a single call, localised by a per-call diagnostic; the steady-state verdict is "no difference". #576's Triton reference omitted the scale factors (rel 399.0 = exactly the unscaled-product signature in all four arms — the arms' agreement, not the constant, carries the verdict). #600's 98% rung failed in the harness (single 15.60 GiB filler overshoot), not in the library. #578's first attempt died on Triton's "@jit functions should be defined in a Python file" (python -c) and was re-run file-based.
- **#268 factual note (status untouched, per the standing do-not-retry instruction):** session-7 recon compiled and linked a minimal hipblaslt.h + hipblaslt-ext.hpp probe against /opt/rocm without error, and statebench built against those headers all session — the headers ARE present on this PC today. Recorded only so later sessions don't re-derive it; #268 stays BLOCKED exactly as recorded.
- **WHY-OWED appends this session: W26–W29** (batched per-GEMM hump; fresh-stream-pair cost; post-OOM first-call spike; event-window inflation behind an unfinished queue).

ENV family closed. **Ledger after ENV flips: 687 DONE · 4 ANSWERED · 96 BLOCKED · 20 NOT-RUNNABLE · 0 RUNNING · 1,193 QUEUED = 2,000.**

- **ENV (80 ideas, → fp8run-ENV.md): 52 DONE · 12 BLOCKED · 16 NOT-RUNNABLE.** The 12 BLOCKED: 5 pre-marked power blocks (#667, #668, #683, #716, #726, already counted in the standing 89) + Vulkan pair (#655, #708) + profile-change class (#669, #699, #700, #701, #717). Jobs: env_cold.py (cold/wake/cross-lane subprocess arms), env_thermal.py + env_thermal2.py (soaks; see incident below), env_long.py (1,000-run trend, passive DVFS, traffic soak), env_llama.py (llama-server idle-gap TTFT + reload). Family headline: **FP8 cold state is a host-side, per-process phenomenon** — the ~225 ms torch first-call penalty is library benchmarking paid once per process: zero inheritance across processes (#659/#691), zero removed by L2 or instruction pre-warm (#675/#707), 37% removed by BF16 pre-warm in the same library family (#689), zero cross-lane transfer (#712), never returns in-process (120/300 s gaps cost a ~5–16 µs clock-wake term only, #690), and **invisible at serving scale: llama-server TTFT after 120 s idle (0.071 s) is at/below its busy-stretch TTFT (0.089–0.099 s) (#663/#694)**. Thermal headlines: **FP8 and BF16 draw the same ~340 W at max effort, but FP8 delivers 213 vs 129 TFLOPS at that wattage and runs 6 °C cooler at the junction (93 vs 99 °C); neither throttles in 4–6 min (#664/#665)**; **FP8 numerics are bitwise-invariant across the entire measured thermal range (junction 39→100 °C, memory to 84 °C, cold vs ramp vs heat-soaked vs VRAM-resident operands — #666/#680/#687/#697/#705/#725)**; FP8's raw cold penalty is ~4.8× smaller in wall time than BF16's on the same logical work (#688); concurrent first calls share the cold cost (8 streams: 28.6 ms aggregate vs 239.6 sequential, #722); bursts are unnecessary — the minimum duty cycle that holds warmth is zero (#723).
- **ENV incidents (disclosed in the verdicts):** (1) env_thermal's first sampler synchronised the stream before each rocm-smi read, so its clock/power samples landed in idle windows (36–43 W, mclk 96 MHz under "load") — those samples are discarded; env_thermal2 re-ran the soaks with an unsynchronised sampler thread (339–340 W, sclk ~2.5 GHz under load) and its numbers carry the verdicts; temperatures (slow-moving) from both jobs agree and stand. (2) llama-server and llama-cli both segfaulted (rc −11) loading the Glimmer GGUF with default device visibility; CPU-only load worked, and **HIP_VISIBLE_DEVICES=0 + ROCR_VISIBLE_DEVICES=0 cured the GPU load** (multi-device enumeration crashes this build; torch is unaffected) — the llama vehicle then ran clean. WHY-OWED W30. (3) The env-cold submission's local waiter was SIGTERM'd at ~121 s; the PC job completed regardless and all cells were recovered from its checkpoint file — no data lost. (4) ls-submit reported TIMEOUT for env-thermal although the job completed all arms (checkpoint verified complete) — waiter-side only. (5) rocm-smi exposes RAS table headers but no per-block error rows on this card (#698) — two capture attempts, unchanged across the soaks.
- **WHY-OWED appends (ENV): W30–W32** (ggml-hip multi-device enumeration segfault; mclk domain divergence FP8 vs BF16; junction temperature gap at equal watts).

ERR family closed. **Ledger after ERR flips: 807 DONE · 4 ANSWERED · 96 BLOCKED · 20 NOT-RUNNABLE · 0 RUNNING · 1,073 QUEUED = 2,000. Session 7 closes here** (STATE + ENV + ERR all done; the remaining families INPUT→MULTI are queued for session 8+).

- **ERR (120 ideas, → fp8run-ERR.md): 120 DONE · 0 blocked · 0 not-runnable.** Methods: exact-reference numpy statistics on the VM (err_stats1/2/3.py, fp8bulk vs float64) + GPU/model legs on the PC (err_gpu_model.py, err_patch.py, err_789.py; real Glimmer layer weights). Family headline: **FP8 GEMM error is additive, unbiased, Gaussian-shaped, and independent almost everywhere** — excess kurtosis 0.04, bias ~0 (t = −0.17), correlations across channels/rows/positions/heads/elements all |ρ| ≤ 0.01, error variance independent of output magnitude (#764), growth across layers/recursion a pure random walk (#747/#774/#849), and **the torch and Triton lanes produce the identical error field (cross-lane ρ = 1.000000, #785)** because the error is storage quantisation, not kernel arithmetic. The interest lives at the edges: **an outlier row can capture the shared scale and construct an 842× tail at ordinary mean error (#753)**; **calibration-domain mismatch costs 5.4× error and 8× bias (#778)**; **a DC offset manufactures bias and 6× error (#771/#831)**; **e4m3 and e5m2 errors are anti-correlated (ρ = −0.239, #772, → W34)**; **FP8 sharpens sampled distributions (entropy shift −0.0073 e4m3 / −0.0578 e5m2, #837)**; **the worst single element predicts downstream flips 2.6× better than mean error (#746)**; **rare inputs carry 6× error (#841)**; **a 140× amax spike contaminates zero subsequent batches — e4m3's range absorbs it (#825), in sharp contrast to the categorical NaN-history poisoning of SCALE #174**; **at matched variance, shaped/Gaussian/uniform noise all reproduce FP8's downstream damage — shape doesn't matter beyond size (#813–#815)**; **e5m2 cannot be matched to e4m3's mean error at any granularity, so #850's shape-vs-size question has no reachable match point (flips track size proportionally)**; sign flips exist only in the smallest magnitude octile (#795); distances/angles survive ~25× better than per-element error predicts (#845/#846).
- **ERR incidents (disclosed in the verdicts):** (1) err_gpu_model run 1 shipped lane cells with operands cast past e4m3fn's 448 ceiling (torch cast → NaN codes — the lane-schism behaviour), NaN-poisoning #743/#767/#784/#785/#788/#806/#832; all re-run with range-fitted operands (max/400) and the redo values are the verdicts. (2) The same job's shard-walking safetensors reader was silently SIGKILLed on big shards (job-sandbox memory, diagnosed via a standalone probe); replaced with a direct-seek single-tensor reader. (3) #785's first corrected run still dropped the Triton scale factor (meanabs 104,855); fixed and re-run in err_patch.py (ρ = 1.000000). (4) #850's first design matched *absolute* error on a contractive stack whose outputs are ~10⁻¹⁸ — meaningless matching; redesigned to granularity matching in err_patch.py, whose e4m3 per-row emulation arm itself degenerated (rel err exactly 1.0, harness fault, arm discarded, tensor arms unaffected). (5) err_789's first run compared _scaled_mm output against the wrong reference product (xm@Wm vs the computed xm@Wmᵀ — a square-matrix convention slip); the cast/kernel were proven innocent by round-trip diagnostics (corr 0.9996 per operand) and the fixed run is the verdict. (6) #824's delayed-scaling cell is degenerate by construction for proportional shifts (relative error is scale-invariant — disclosed in the verdict; the shape-changing case is #825's spike cell).
- **WHY-OWED appends (ERR): W34–W35** (e4m3/e5m2 error anti-correlation mechanism; first-token-position error elevation).

## WHY-OWED list (standing order, Cory, Dec 31, 2026, ~11:56 PM ET)

Anomalies whose mechanism is still unexplained. In-session diagnosis only — no hunts during catalog work. This list becomes phase 2 when the catalog reaches its end state, under Cory's authorization given Dec 31, 2026. Order at catalog end: WHY phase first, then the three queued repo tests, unless Cory re-prioritizes. New anomalies get appended as sessions encounter them; an item leaves the list only when a mechanism is established and cited.

Seeded Jan 1, 2027, by session 6 from the campaign log, the family files, and the wave record the campaign carries:

- **W1 — Wave-3 #44: FP16 NT 128×128 long-K input fragility.** Rand/wide-range inputs hang >240 s (6/6 rows, both stacks) at K≥65536; denormal-heavy inputs return rel-L2 = 1.0. FP8 is immune (Hammer F7). Mechanism never established; deliberately kept off GitHub. A hunt needs: hang localisation (which solution index, spin vs stall), input-class bisection between rand and denormal regimes, per-solution timing at the boundary K.
- **W2 — Wave-2 #34: the 17.1× worst pick (FP16 NN 4×4×65536).** The heuristic's best-of-8 candidates are all bad for this shape; why the candidate set misses the fast family entirely is unexplained. A hunt needs the full candidate list with per-candidate times and the heuristic's generation rule for this shape class.
- **W3 — Wave-2 #37 / Hammer F8: workspace-size pick flips (FP16/BF16).** 13/13 shapes flip picks with workspace; ws=0 is always slow (up to 34.4×). Why workspace size enters the pick at all is unexplained. FP8 showed 0/64 flips — the FP8 immunity is itself part of the anomaly. A hunt needs pick-vs-workspace curves per solution family.
- **W4 — Wave-2 #38: FP32 NN batch cliff at exactly B=139,776.** The floor sits at one exact batch number; nothing in the record derives it. A hunt needs the threshold factored against tile/workspace arithmetic and a fine B sweep around it on neighbouring shapes.
- **W5 — Wave-4 #10: cold first GEMM is 34× warm.** Clock ramp, first-touch allocation, and library lazy init were never separated. A hunt needs clocks-locked runs with pre-touch and pre-init controls.
- **W6 — FP8 Hammer: the mid-K valley.** FP8/BF16 ratio dips to 0.80× at 256×256, K=2048 (0.96–0.99 at 512×512, K≈4096–5120); wave-4 #8's pair was re-attributed to it. Why FP8 loses to BF16 exactly there is unexplained. A hunt needs candidate-level timing and occupancy arithmetic across the valley.
- **W7 — FP8 Hammer: the TT pick species.** Worst FP8 pick 6.01× (e5m2 TT at 1×6656×4096); the pick is best-of-8 in only 27% of cells. Why TT orientation specifically attracts bad picks is unexplained. A hunt needs the TT candidate lists vs the other orientations' at the bad shapes.
- **W8 — FP8 Hammer vs SCALE family: GEMM error is granularity-blind, storage error is not.** Per-tensor = per-row = block-32 = block-128 GEMM error to 3 decimals (Hammer F4), yet block-32 beats per-tensor 10.1× on stored weights (#188) and #289 puts the whole GEMM error budget in storage. The reconciliation is pointed at (mantissa-set error, wave-4 #4) but not established. A hunt needs a single experiment that varies granularity on the same tensors through both the storage path and the GEMM path with error decomposed per stage.
- **W9 — FP8 Hammer: mixed e4m3×e5m2 error set symmetrically by the worse operand** (0.037 / 0.059 / 0.074). "Grid decorrelation" was floated as a candidate mechanism and labeled hypothesis; never tested. A hunt needs a synthetic grid-alignment experiment (operands constructed on/off the two formats' grids).
- **W10 — FP8 Hammer: prime-dimension shapes degrade pick quality in the mean (1.52 vs 1.26).** Unexplained. A hunt needs pick ratios factored against padding/tail arithmetic per prime shape.
- **W11 — FP8 Hammer F3: FP8's lead over BF16 grows with K, no crossover to K=1M** (6.0× at 128×128/K=524288). The naive expectation was a crossover; why BF16 falls further behind as K grows is unexplained. A hunt needs per-K candidate timing for both formats at fixed M/N.
- **W12 — Wave-3 #43: torch segfaults on any RX 5700 XT matmul in the torch 2.11 venv.** Recorded as a torch-route failure; mechanism never established. (5700 legs are currently deprioritized by Cory; the anomaly stands in the record.) A hunt needs the crash isolated to a single op with a stack trace.
- **W13 — Session-2 C-lane #22: hip-intrinsic FP8 conversion breaks NaN sign symmetry** (positive NaN → sign-set pattern 0xFF/0xFE). Single 8-value vector evidence. A hunt needs a full NaN-payload × sign sweep through the intrinsic vs the compiled lanes.
- **W14 — #126 + #209: NaN handling in amax reductions diverges by lane and by granularity.** Torch per-block amax silently drops a NaN where numpy propagates it; per-tensor, torch poisons. Triton amax ignores NaN where numpy/torch-cpu/torch-gpu propagate it. Neither mechanism (reduction intrinsic? compiler lowering?) is established. A hunt needs the same NaN placements swept across lanes × granularities with the generated code inspected.
- **W15 — #176: activation-scale cadence cliff — cadence 2 costs 9×.** Why one step of scale staleness costs 9× rather than degrading smoothly is unexplained (contrast #177: weight scales never need refreshing). A hunt needs error-vs-cadence curves at finer cadence steps with the breaching tensors identified.
- **W16 — #321: deterministic reduction is 8.2× FASTER than atomic split-K (0.369 vs 3.030 ms).** Counterintuitive; why atomics cost that much on gfx1201 is unexplained. A hunt needs an atomic-throughput microbenchmark separated from the GEMM.
- **W17 — #211: prev-token amax is jumpy at lag-1 already** (median error 10.0% Qwen4 / 4.6% Glimmer; lag-32 barely worse). Token-level distribution spikiness vs reservoir-sampling artefact were never separated. A hunt needs full-tensor (non-reservoir) amax series on a short generation.
- **W18 — #234/#235/#236: Qwen4's linear-attention state cache (cache_s) is the fragility culprit in all three scale-transfer tests** (11.1× code-prompt, 23.5× batch-in-decode at clip share 2e-05, 13.1× foreign-prompt) while ordinary KV/weights sit at ~1.01×. That cache_s is the culprit is established; why its distribution defeats frozen/foreign scales so much harder is not. A hunt needs cache_s distribution anatomy (per-channel ranges, outlier structure) against a KV baseline. Feeds DZX: recurrent state may need its own scale-policy class.
- **W19 — #448: hipBLASLt RowWise mode forces BF16 output.** Observed as an eligibility rule; whether it is a library limitation, a descriptor encoding constraint, or a ROCm 7.2.4 gap is unknown. A hunt needs the descriptor-level trace plus the same call attempted across output types with workspace variations.
- **W20 — #453–#455: LD+1 on the B operand costs FP8 +25% (pick degrades to 1.87) while BF16 is flat.** Why that one offset on that one operand breaks FP8 kernel selection is unexplained. A hunt needs per-candidate timing at padB=0 vs 1 to see whether the fast family exits or slows.
- **W21 — #464: Triton batched-broadcast asymmetry.** Zero-stride B broadcast saves 48%; zero-stride A saves 0% at identical operand sizes. Cache-locality reading was offered in-session but not established. A hunt needs cache-counter or tile-schedule evidence per side.
- **W22 — #485/#486: split-N wins 7%, split-M loses 42% (torch lane).** The asymmetry mirrors W21 but in the library lane; mechanism unestablished. A hunt needs per-call picks for the split shapes vs the whole shape.
- **W23 — #526: torch's fp8 transpose runs at 6 GB/s (1.4% of copy bandwidth).** Which kernel serves 1-byte transposes and why it is elementwise-slow is unestablished. A hunt needs the profiler's kernel name plus a dtype sweep (does bf16 transpose hit the same wall?).
- **W24 — #538/#539: output aliasing corrupts decisively at 1024³ and the corruption is NaN-poisoned, not finite garbage.** The schedule story (later waves read overwritten operands) explains corruption but not the NaN signature specifically. A hunt needs the output's NaN pattern mapped against the wave schedule.
- **W25 — #397: Inf scale produces 240 Inf + 16 NaN, the NaNs exactly on the zero column (fp32-out).** Consistent with 0×Inf at the scale-multiply stage, but which stage applies the scale (pre-multiply of A vs epilogue) was not verified. A hunt needs the same probe with the zero pattern placed in B and in the interior.
- **W26 — Session-7 #554: batched per-GEMM time is non-monotone in B on 128×128×4096.** The pick churns through six indices at B=1…89 (9583, 9576, 9587, 9564, 9575, 9564) before settling on 9573, and the pick's per-GEMM time falls to 1.87 µs at B=34, rises to 5.45 µs at B=100, then falls to 2.48 µs at B=2000. Whether the hump is heuristic timing noise at small total work or genuine per-B kernel behaviour is unestablished — only the pick was timed per B, not all candidates. A hunt needs per-candidate timing at each B across the transition zone.
- **W27 — Session-7 #567: first concurrent use of a fresh stream pair costs ~5 ms, repeatably.** Two 2048×2048×4096 GEMMs on per-rep fresh streams: 5.36 ms (10.1 ms in the first construction) vs 0.562 ms on pre-created streams; stream creation alone is 0.003 ms and a fresh stream's solo first GEMM is normal (0.276 ms). The cost attaches to concurrent first use, not to creation or first use alone. Allocator cross-stream bookkeeping vs hipBLASLt per-stream lazy init were not separated. A hunt needs the cost isolated with (a) pre-touched allocator blocks, (b) a non-GEMM kernel pair, (c) profiler timestamps on both streams.
- **W28 — Session-7 #630: a ~240 ms one-off spike landed on the first call of an ABA sequence run immediately after the #641 OOM + memory-fraction reset.** A fresh-process diagnostic reproduces a 237 ms spike on a process's first GEMM, but in the original cell the library was long warm and many shapes had already run — what re-armed a first-call-class cost there (allocator state after OOM? fraction-reset side effect? shape novelty of 2048×2048×1024?) is unestablished. A hunt needs the ABA sequence repeated (a) fresh, (b) after an induced OOM + fraction reset, (c) after empty_cache only, with per-call timing and HIPBLASLT_LOG_MASK tracing.
- **W29 — Session-7 #595: an event-timed FP8 call enqueued behind 10 unfinished BF16 GEMMs reads 0.268–0.284 ms vs 0.022 ms with an intervening sync.** The sync arm proves there is no durable post-BF16 penalty, but why the event window inflates ~13× behind a queue (event timestamp semantics vs launch-processing order on this stack) is unestablished. A hunt needs paired host-wall + event timing of the same call behind controlled queue depths.
- **W30 — Session-7 ENV (#663 vehicle): the wave4-llama ggml-hip build segfaults (rc −11) during model load whenever all three GPUs are visible; CPU-only load works, and HIP_VISIBLE_DEVICES=0 + ROCR_VISIBLE_DEVICES=0 makes the GPU load work.** Torch on the same host enumerates all devices without issue. Which device in the enumeration kills ggml (5700 XT gfx1010 vs iGPU), and at what step (buffer alloc on a secondary device vs backend init), is unestablished. A hunt needs per-device visibility masks (0-only, 1-only, 2-only, pairs) against llama-cli -ngl 99 with stderr captured.
- **W31 — Session-7 #685: memory-clock domain behaviour diverges by format under load.** Across 117 unsynchronised samples per arm, mclk under FP8 e4m3 load climbs 875→1,124→1,258 MHz while under BF16 load it stays pinned at 772 MHz, with sclk at ~98% of max in both. Whether this is a DVFS policy keyed to memory-traffic pattern, a sensor/reporting artefact of the mclk level table, or a real cap the BF16 arm hits is unestablished. A hunt needs a memory-bandwidth-saturated control kernel (pure copy) and a compute kernel with matched power, sampling mclk the same way.
- **W32 — Session-7 #664/#665: at equal board power (~340 W), BF16's junction plateau (98–100 °C) sits ~6 °C above FP8's (93 °C).** Same package watts, different hotspot temperature — a power-density / unit-utilisation distribution difference is the natural story but was not measured. A hunt needs per-unit activity counters (rocprof) under both arms at matched power, or a shader-only vs tensor-only load pair at fixed watts.
- **W34 — Session-7 #772: e4m3 and e5m2 errors on identical inputs are anti-correlated (ρ = −0.239).** The grid-interleaving story (where e4m3's finer grid rounds up, e5m2's coarser offset grid rounds down) is plausible but unproven; the sign and size of the correlation as a function of where values sit between the two grids was not mapped. A hunt needs the per-value rounding-direction joint distribution over both formats' code tables (exact arithmetic, fp8ref) binned by position within e4m3's cell.
- **W35 — Session-7 #810: the first two attention positions carried ~2.1–2.7× the mean error of the remaining positions in a single-query cell, but the maximum over ordinary positions (0.0215) exceeded both.** One query draw cannot separate a real first-position effect (e.g. sink-token K vectors with atypical norms) from spread. A hunt needs many queries with per-position error distributions and the K-norm profile per position alongside.
- **W36 — EMUL #1884: the CPU emulation lane silently erases NaN where the native lane propagates it.** (Added Jan 1, 2027, ~3:57 AM ET by Cory's order during session 9; acknowledged here for the session-9 entry.) The mechanism is unestablished: which op/stage in the CPU lane drops or canonicalizes the NaN, and whether it can be avoided, is exactly what a phase-2 hunt must find. Cory's expectation, recorded with the item: it would be nice to figure out why and avoid it, but we won't count on it. **Standing rule until a mechanism is established: an emulation-lane "clean" verdict never counts for any tensor that could carry NaN; NaN-sensitive checks run on the native lane. The hazard stands regardless of whether the mechanism hunt succeeds.** A hunt needs the NaN traced stage by stage through the CPU emulation path (cast, scale, accumulate, store) against the native lane on identical inputs, with the first divergent stage isolated.

## WHY PHASE — session 1 dispositions (Jan 1, 2027, ~10:30 AM ET →; full verdicts in WHY-PHASE-LOG.md)

Framing correction applied (Cory, Jan 1, 2027, ~10:30 AM ET): each item's deliverable is (1) what's better, (2) scope/boundary, (3) mechanism only as deep as (1)–(2) need; an item closes on measured better-path + scope even with the mechanism open. Verdict shape per item is in WHY-PHASE-LOG.md; the one-line dispositions:

- **W36 — CLOSED (better path + scope + mechanism).** Our numpy bulk lane erases NaN at two stages (searchsorted bracket collapse in quantize_mag → max-finite code, sign lost; q8-wrapper amax NaN → scale silently defaults to 1.0), because every guard is a comparison and all NaN comparisons are False. Better: native lane for NaN-sensitive checks (standing rule stands); in-lane, an isnan pre-check + propagate-and-flag amax fixes it (demonstrated). Scope: our bulk lane only — fp8ref refuses NaN, torch/Triton lanes behave per their own records.
- **W23 — CLOSED (better path + scope + mechanism).** No transpose kernel exists on torch's path: `.t().contiguous()` is a TensorIterator elementwise copy (float8_copy_kernel_cuda / direct_copy_kernel_cuda), strided scalar traffic, all dtypes (bf16 32.8 GB/s at 4096² vs ~930 GB/s copy). Better: fuse the transpose (Triton strided loads / hipBLASLt orientation flag), never a standalone torch transpose pass. Absolute GB/s varies with measurement construction (6 recorded vs 14.6–21.8 today); mechanism unaffected.
- **W20 — CLOSED (better path + scope + mechanism).** The fast family does not exit at LD+1: candidate set and pick identical; the pick's kernel is in the alignment-sensitive subset (+24%), best solutions flat. Better: pad B's LD to a multiple of 16 (free), or override the pick. BF16 refined: per-solution effects in both formats (#455's "flat" was a sweep average).
- **W3 — CLOSED (better path + scope + mechanism).** The heuristic treats MAX_WORKSPACE_BYTES as an eligibility filter: over-allowance candidates are absent from the returned list; every flip rung = the winner's declared workspace (64 KiB–4 MiB). Better: pass workspace (≥4 MiB covers every winner measured; 32 MiB standard is clear). FP8 immunity refined: FP8 candidates declare workspace too — its pick declares 0 and runs full-speed at ~0 workspace, so the filter never binds on it.
- **W1 — CLOSED as better path + scope; denorm mechanism established; hang mechanism OPEN (named).** Denorm rel-L2 = 1.0 is one solution's FTZ FP16 store (wave-3 pick 10812 zeroes denormal-range outputs; other solutions return them at 1.97e-04) — better: FP32 output or a non-flushing solution. The >240 s stalls do NOT reproduce today in any configuration (original binary, stock library, fresh/persistent, all fills/candidates/Ks) — bounded to the Dec-31 wave-3 sessions; remaining unknown named in WHY-PHASE-LOG.md (device/queue state from that day's job mix; not retroactively testable). Stays off GitHub.

## WHY PHASE — session 1 dispositions, continued (Jan 1, 2027)

- **W2 — CLOSED (better path + scope + mechanism).** Candidate generation is healthy (196 returned for FP16 NN 4×4×65536; the fast split-K cluster is present at heuristic ranks 81–96); the failure is the static ranking, which prices no split-K parallelism for a 16-output problem — the pick times at rank 155 of 196 (0.5563 ms vs best 0.0222 ms, 25.0× today). Better: time the candidate list or force split-K at tiny-output long-K shapes; small-want callers never see the fast family at all.
- **W11 — CLOSED (better path + scope + mechanism).** "FP8's lead grows with K" is a best-vs-best fact (split-K availability compounding: best lead to 5.70× at K=262144) and is FALSE pick-vs-pick (FP8's non-split pick degrades to 5.20× off its own best; BF16's split-K pick wins at K=65536/524288). Any FP8-vs-BF16 long-K claim must name its comparison basis. Better: split-K candidates at long K in both formats.
- **W34 — CLOSED (better path + scope + mechanism).** The anti-correlation is grid nesting: e5m2's normal-range grid is a sublattice of e4m3's, so the two error functions seesaw (sweep ρ = −0.2470 vs measured −0.239; strongest at e4m3 cell edges, −0.43/−0.47; fades in subnormal binades). Better: dual-format averaging genuinely cancels storage error; independence assumptions overstate joint error. Supports (not proves) W9's reading.

## WHY PHASE — session 1 dispositions, continued (Jan 1, 2027)

- **W6 — CLOSED (better path + scope + mechanism; corrected on the delivered job outputs).** The valley reproduces at exactly one deep geometry today — 256×256×2048 NT, pick ratio 0.80× (the Hammer's depth), best-of-top-8 ratio 0.85× (mostly a pick artefact, small genuine candidate-family residue at that one geometry); the Hammer's 512² band does not reproduce (1.02–1.11×); TN/NN show no valley; the torch-lane check died without output (killed-stall, disclosed in WHY-PHASE-LOG). Better: TN orientation at these shapes; at 256×256×2048 NT itself, BF16 is the better pick today.

## WHY PHASE — session 2 dispositions (Jan 1, 2027, ~11:04 AM ET →; full verdicts in WHY-PHASE-LOG.md)

- **W7 — CLOSED (better path + scope + mechanism).** TT is served by a disjoint FP8 solution family (zero shared candidate indices with TN at every shape compared) whose static order is shape-insensitive across the skinny range — pick 1274 (e5m2) / 9327 (e4m3) at every M=1 shape, fast members at ranks 5–18, ratios 3.01–5.87× at the Hammer's worst cells while TN runs 1.0–1.94× and the TT best matches TN's best. Better: time the candidate list at TT shapes, or reformulate as TN with operands swapped. Same root disease as W2, orientation-local.
- **W4 — CLOSED (better path + scope + mechanism).** The B=139,776 "cliff" is a single-point exact-key match in the tuned-solutions table, not a threshold: solution 13861 is absent from the candidate list at B=139,775 and appears at rank 0 only at exactly (FP32, NN, 16×1×3, B=139776); six neighbour shapes and FP16/BF16 show no flip there, B=139,777 is already back to generic, workspace is not in the key, correctness exact everywhere. 139,776 is an arbitrary workload constant (the #14828 prefill batch), which is why it factored against nothing. Better: batch tiny GEMMs as large as convenient (generic per-GEMM cost falls monotonically); don't chase the magic count unless your tuple is exactly that one. New tool: batchbench (batched hipBLASLt bench).
- **W26 — CLOSED (better path + scope + mechanism).** #554's hump is genuine per-B kernel behaviour compounded by the pick: every candidate's per-GEMM time rises progressively once the batched operand footprint passes the 64 MB Infinity Cache (flat through B=64 at this shape's 1 MiB/batch, rising from B=65), and the pick-to-be 9573 has its own deep hump on top (1.645 µs @ B=64 → 5.813 @ 128 → 2.635 @ 2000; recovery = latency hiding), while the best candidate declines monotonically. The heuristic switches to 9573 at exactly B=89, inside its hump — pick-vs-best 2.66× at B=128. Better: chunk batches to stay cache-resident (B ≤ 64 here) or time candidates per B.
- **W9 — CLOSED (better path + scope + mechanism; hypothesis disproven).** "Grid decorrelation" is not the mechanism: the two error contributions in a mixed-format product are empirically independent (corr ≈ 0.000–0.007, same- and mixed-format alike), and measured dot errors match the independent-quadrature prediction at R = 0.96–1.02 across 28 synthetic cells (the construction reproduces the Hammer's 0.037/0.074/0.059 trio as 0.0371/0.0743/0.0578 first). W34's anti-correlation is a one-value-two-formats property and never enters a two-operand product; "set by the worse operand" is quadrature dominance. Better: budget mixed error as quadrature; cut the worse operand to move it. Boundary: in the saturation regime the contributions correlate +0.9995 through identical clamping.
- **W27 — CLOSED (better + scope + mechanism).** The fresh-stream-pair ~5 ms is a per-stream first-touch toll in the host launch path: event times on fresh streams are normal (0.49–0.63 ms), wall times are not (6.6–11.2 ms per fresh pair); kernel-agnostic (add pair pays), concurrency-independent (sequential pairs pay), and REMOVED by one pre-touch allocation per stream (walls 1.09–1.11 ms). Better: touch every stream once before timing on it.
- **W29 — CLOSED (better + scope; original construction not reproduced).** A same-stream event pair around a call reads the call alone at every queue depth (0.030–0.039 ms at depths 0–20, both queue formats; sync arm identical) while host wall grows linearly with the queue. Session 7's #595 ~13× inflation does not reproduce under the standard construction; its event placement is not recoverable from the record, so the inflation is recorded as construction-specific, not a queue property.
- **W28 — CLOSED as better path + scope; mechanism established at this footprint, magnitude gap named.** Post-OOM first-call spike reproduces at 10.6–10.7 ms (oom_only and oom_reset_log arms; control/cache-only/novelty arms flat — shape novelty ruled out, fraction reset not required). HIPBLASLT_LOG_MASK arm shows no benchmarking burst — allocator re-establishment after the OOM drained its pools is the supported mechanism. Session 7's 240 ms magnitude did NOT reproduce at this footprint; the gap is named (original OOM sat in a much larger resident state). Better: one throwaway GEMM after any OOM before timing.
- **W30 — CLOSED (better + scope + mechanism).** The ggml segfault's toxic ingredient is the 5700 XT as a NON-PRIMARY device: 5700 alone, iGPU alone, and 9070+iGPU all load fine; all-visible, 9070+5700 and 5700+iGPU all SIGSEGV at compute-buffer reserve (gallocr fails a ~1.88 GB ROCm1 buffer allocation, then crashes instead of erroring). The mask-to-9070 cure stands, now precisely scoped. Incident: the first run's 5700 arm wedged past its timeout and the job was killed externally; the identical arm reran clean in 25.4 s (post-crash driver state the named suspect, unproven).
- **W8 — CLOSED (better + scope + mechanism).** One experiment, both paths, same tensors: GEMM error = quadrature of the two storage errors at EVERY granularity (decomposition exact), and the granularity ladder (tensor 0.0264 → block-32 0.0240 storage; 0.0374 → 0.0339 GEMM) is worth ≤10% on homogeneous tensors in both paths, K-independent (the K-averaging dilution theory is dead). F4 and #188/#289 were both right on their own tensor populations: granularity's real value is fitting block-amax spread in real checkpoint tensors, which the storage side owns and the GEMM inherits.
- **W31 — CLOSED (better + scope + mechanism; premise corrected).** Under sustained soak, FP8 and BF16 pin mclk identically at 1258 MHz, and a pure copy stream pins it too at 190 W: mclk follows sustained memory-system demand, not format. #685's divergence was its bursty construction catching the formats at different ramp points. Nothing to route around.
- **W32 — CLOSED (better + scope + mechanism at arm level).** The junction gap reproduces at matched power: FP8 90 °C vs BF16 96 °C (338 vs 341 W median, same mclk); the copy arm (62 °C at max DRAM traffic) rules memory out as the driver — the gap lives in the compute datapath. Disclosed: the shader-ALU arm failed to soak (103 W), so the ALU-vs-tensor split is unmeasured; rocprofv3 counter attribution named as the open refinement.
- **W10 — CLOSED (better + scope + mechanism).** Prime dimensions are exonerated: at matched size and K, prime shapes' pick ratios sit between their round neighbours' in both formats (e4m3 2111² 1.54 vs 2048² 1.43 / 2176² 1.54; 4099² 1.59 vs 4096² 1.67), and tail fraction (6.2% vs 0%) moves nothing. The Hammer F8 mean gap is census composition, not dimension arithmetic; pick mediocrity at mid sizes is the dimension-agnostic static-ranking disease.
- **W16 — CLOSED (better + scope + mechanism).** The atomic split-K penalty is the fp32 atomicAdd contention curve, isolated from any GEMM: 16.7M adds take 1087 ms to 1 address (0.02 Gadds/s, ~65 ns/add serialised), 85.5 ms at 16 addresses, and plateau at ~6.5 Gadds/s from 4096 addresses — the plateau cost of #321's epilogue volume (~2.6 ms) already equals its whole observed penalty (3.030 vs 0.369 ms). Deterministic staging pays plain writes instead. Disclosed: the sweep's last arm and the staged reference arms read out of bounds and are void; the verdict rests on the four in-bounds arms plus #321's own totals.
- **W12 — CLOSED (better + scope + mechanism).** Not a matmul bug: on the torch 2.11 stack the 5700 segfaults on the FIRST compute kernel of any kind (a bare torch.full fill dies; elementwise and all matmul dtypes die), while device queries and host↔device copies work. The wheel carries no gfx1010 compute-kernel path and the dispatch failure segfaults instead of erroring. Route stands: 5700 works through Cory's emulated paths; in torch, mask it out or never dispatch to it. Board-only (5700).
- **W22 — CLOSED (better + scope + mechanism).** The split-N/split-M asymmetry is a torch-route artefact: in the direct lane all three picks are near-optimal (1.00/1.02/1.04) and both splits lose modestly (pairs 0.151/0.158 ms vs whole 0.141), while torch's whole-shape call runs 1.9× its direct-lane time (0.269 vs 0.141 ms) and its halves are taxed unevenly — #486's +42% split-M loss did not reproduce (today the split-M pair wins 12%). Split decisions belong on direct-lane arithmetic; torch's whole-shape _scaled_mm call is the outlier.
- **W19 — CLOSED (better + scope + mechanism).** RowWise = OUTER_VEC_32F scale mode. The descriptor accepts it; the library ships exactly one kernel family for it: outer-vec on BOTH operands + BF16 output (8 solutions, runs). FP32-out and FP16-out return zero solutions, and A-only outer-vec returns zero at every output type — a ROCm 7.2.4 coverage gap, not an encoding constraint. Better path: BF16-out + upconvert (accumulation is FP32 internally), or fold row scales into a post-pass.
- **W25 — CLOSED (better + scope + mechanism).** The FP8 scale is applied at the epilogue to the finished dot: with scale_a = Inf, NaN lands exactly where the dot is exactly 0 (zero A row → its 256 outputs; zero B row → its column; a cancellation dot with no zero operand → exactly 1 NaN), Inf everywhere else, and an interior zero block poisons nothing. Operand-fold application disproven. Guard the scale, not the operands.
- **W24 — CLOSED (better + scope + mechanism).** Aliasing D onto A at 1024³: 37.1% of outputs NaN, only 2.2% wrong-but-finite, with a clean wave frontier in the tile map (top half nearly clean, bottom half 92–100% NaN-saturated). The signature is arithmetic: BF16 output bytes reinterpreted as e4m3 carry NaN codes at ~2/256 per byte, so a K=1024 dot behind the overwrite frontier has ~8 expected NaN hits and ~0.03% escape probability — NaN is the default, finite garbage the rare survivor.
- **W21 — CLOSED (better + scope + mechanism; in-session reading corrected).** The broadcast saving follows the operand's aggregate footprint (bytes × batches) against the 64 MB Infinity Cache, not the operand's letter or tile role: tall-M shape — A-zero saves 78%, B-zero 31%; mirrored wide-N shape — B-zero 77%, A-zero 19%; square shape B-zero saving grows 8% (B=8) → 56% (B=256) with footprint. #464's B-only saving was its shape's footprint split. Picks are stride-invariant throughout.
- **W35 — CLOSED (better + scope + mechanism).** The first-two-position error elevation is attention-sink anatomy, not position: with a flat K-norm profile, per-position FP8 errors are uniform (0.0016/0.0025 vs 0.0022 median); with sink-shaped norms (×3.25/×2.6 at positions 0/1), those positions' errors jump 23–27× — superlinear in the norm excess because the norm raises both the quantisation share and the softmax weight. Protect high-norm positions' K/V, not positions by index.
- **W17 — CLOSED (better + scope + mechanism).** Exact full-tensor series (3,866 Qwen4 / 2,068 Glimmer tensors): lag-1 median amax error 11.6% / 6.2%, saturating immediately (lag 32: 13.8% / 7.6%) — #211's reservoir numbers understated it slightly; the jumpiness is real. Amax is an extreme statistic over a fresh token per step, so it decorrelates at lag 1. The extreme tail is two-regime tensors flipping amax ~15× on alternate steps (node_1551/1555/1556).
- **W15 — CLOSED (better + scope + mechanism).** The cadence cliff is tensor switching, not staleness: cross-tensor amax spread is 120.6× (p90/p10) against 11.6% within-tensor lag-1 movement, so at cadence ≥2 in a rotating pool the stale scale is effectively another tensor's — error jumps to the cross-tensor level and plateaus, exactly #176's shape. Within one tensor's stream, cadence degrades gracefully; per-tensor refresh is the pool rule.
- **W18 — CLOSED (better + scope + mechanism; feeds DZX).** cache_s is a different distribution species: median amax/RMS 22.6 and kurtosis 126.3 vs KV's 6.6 / 6.4 (worst cache_s tensors: 121 / 13,109). A per-tensor scale misprices it both ways at once (bulk 23× below amax; spikes beyond any borrowed scale) — that is the 11–23× scale-transfer fragility, distributional not numerical. Recurrent state needs its own scale-policy class (per-channel / headroom blocks); KV's anatomy is ordinary. One statistic (top-1% energy share) is unreported — NaN-poisoned reservoirs; the verdict rests on the unaffected medians.
- **W13 — CLOSED (better + scope + mechanism).** The hip-intrinsic asymmetry is total: hip_fp8.h types and the raw cvt_pk builtins (same lane — identical outputs on all 18 rows) map EVERY NaN — either sign, any payload, sNaN or qNaN — to one fixed negative pattern (0xFF e4m3fn / 0xFE e5m2); negative NaNs only look preserved by coincidence. Payload is dropped in all lanes; sign is dropped only here. torch preserves sign in both formats; Triton preserves sign (0x7E/0xFE in e5m2). Better: keep NaNs out of the intrinsic lane when sign matters; a detector keyed on the positive pattern 0x7F misses intrinsic-lane NaNs. Incident: the first build died via hipcc-through-head (disclosed in WHY-PHASE-LOG session-2 incidents addendum).
- **W14 — CLOSED (better + scope + mechanism).** numpy / torch-CPU / torch-GPU are identical at every granularity: NaN propagates and granularity contains it exactly (1/128 blocks at 32, 1/32 at 128, exactly the containing row). Triton alone ignores NaN — mechanism read off its generated code: tl.max lowers to llvm.maxnum.f32 (v_max_num_f32), which returns the non-NaN operand by definition. #126's "torch block amax dropped the NaN" does NOT reproduce under plain reshape-amax on this build; it stands for its own scale-harness construction — amax behaviour is a property of the exact call. Better: isnan-guard the scale, never trust a lane summary.
- **W5 — CLOSED as better path + scope; in-process mechanism established; cold-cache term bounded-open (named).** Fresh-process stage timing separates the wave-4 #10 premium: first-touch allocation ruled out (≤2 ms), clock ramp unsupported (premium attaches to the first matmul call in every fresh process, identical across arms), library lazy init/load is the dominant in-process term (~169 ms on the first matmul + ~65 ms context init + ~0.4 ms per-shape first run; matches session 7's ~225 ms host-side finding). In a warm-cache process the first target GEMM is 1.18× warm, not 34×. The cold-page-cache Tensile load — wave-4's asserted mechanism for the full 4.47 s — could not be isolated: `drop_caches` was not permitted to the job user; named as the open remainder. Better: one throwaway matmul after process start absorbs the in-process premium.
- **ADDED ITEM (SWMMAC) — CONFIRMED, all 11 variants.** Grok's sparse-WMMA signatures (no `_gfx12` suffix, trailing index arg) all compile for gfx1201, each emitting a real `v_swmmac_*` instruction; constant-fill correctness exact on every variant (kept count K/2 per row, signed arms included) and the index demonstrably steers K-selection. Issue-rate bounds: f16 sparse 97.3 effective TOPS vs dense f16 49.9; iu8 sparse 211.5; iu4 sparse K=64 416.1 effective TOPS — fastest matrix rate measured on the card. Library-unexposed (rocWMMA headers: zero swmma mentions; raw builtin only). **This supersedes session 1's "not exposed" verdict, which was a `__has_builtin` probe artifact (host-pass NO read instead of device-pass HAS) — correction recorded in WHY-PHASE-LOG.md.** Roster census note updated in ~/workspace/anychip-suite/FORMAT-ROSTER.md.

## DECISION PENDING at catalog end — multi-format battery (Cory, Jan 1, 2027, ~12:27 AM ET)

Cory proposed probing all data types the way FP8 was probed ("Its just time. And we might learn more about the 9070xt. And im sure we wont need AS MANY as we did here"). Joe's sketch: a distilled battery per format (~150–250 questions, only the reversal-producing question families: ranking flips under block scaling, floor/ceiling census, scale statistics, accumulator autopsy, lane schism sweep, per-format pick atlas, role grading) across FP16, BF16, TF32, FP4 splits, INT8, with FP32/FP64 as thin anchors — ~900–1,200 total. Cory's decision: **WAIT — decide the battery when the FP8 catalog finishes.** No plan is built now. Whoever closes the catalog raises this decision with Cory at that point, alongside the WHY-phase kickoff. Slotting if approved: after the WHY phase (the battery also feeds DZ4, a 4-bit design); repo tests and DZ4 sequencing re-decided then.

## UPDATE — battery APPROVED (Cory, Jan 1, 2027, ~12:28 AM ET, supersedes the DECISION PENDING entry above)

Cory's words: "When it finishes then you can probe everyone of the data formats for the missing links i think im saying that right." The battery is no longer a pending decision: it is APPROVED to run when the FP8 catalog finishes. Scope in his words: probe every data format for its missing links — the distilled reversal-producing question families per format (ranking flips under block scaling, floor/ceiling census, scale statistics, accumulator autopsy, lane schism sweep, per-format pick atlas, role grading), ~150–250 per format across FP16, BF16, TF32, FP4 splits, INT8, FP32/FP64 as anchors. The detailed plan/catalog gets built at catalog end (not now). Sequence at catalog end: (1) WHY phase — FP8's own missing links (WHY-OWED list); (2) the all-format battery — every other format's missing links; (3) the three repo tests; DZ4 slotting re-decided with Cory at that point (the battery's FP4 leg feeds it).

## ANYCHIP BUILD DIRECTIVE — full-spectrum sweep (Cory, Jan 1, 2027, ~12:30 AM ET)

Cory's words: "any chip should have everyone of the tests we preformed today on fp8 but for every single data set so when they run it fresh they automatically discover everything in a single run."

Directive: the all-format battery becomes an AnyChip suite — every FP8 test from this campaign generalized to every data format, packaged so a fresh run on a new card/stack automatically produces the full map in a single launch: per-format split rankings under conditions, floor/ceiling censuses, scale statistics, accumulator autopsies, lane-schism sweeps, pick atlases, role gradings, plus the WHY-OWED mechanism probes where they generalize. Build order (Joe's, recorded with the directive): the suite is built DURING the battery's first pass, each family hand-verified as it is automated (the FP8 campaign caught harness bugs in nearly every tranche — an unattended suite built blind would bake them in); once the battery completes, the suite is proven cell-by-cell and a fresh single run reproduces it. Suite requirements inherited from the campaign: per-cell checkpointing, heartbeat output, clamped metrics with overflow shares, per-format exact-math references (the load-bearing build piece), and fail-soft per cell — a missing piece on a new stack records BLOCKED-with-reason, never a dead run.

## Organization note for the battery/suite (Cory, Jan 1, 2027, ~12:30 AM ET)

Cory: "We might organize it better." Joe's sketch, recorded for the battery design at catalog end: the FP8 campaign organized by topic family and grew its real structure organically (tranches, addendum, WHY-OWED bolted on at session 6). The suite organizes as a GRID instead: question-type (the seven transferable families) × format as a parameter — one test definition, every format runs it, results land in a format × question map with a single atlas index on top. One ledger format throughout; the WHY-OWED list exists from day one, not appended mid-run; every cell named by (format, question, condition) instead of a sequential number that needs a catalog to decode.

## Dependency order for the battery/suite (Cory + Joe, Jan 1, 2027, ~12:32 AM ET)

Cory's instinct: "building out matrix probably comes first… discovering memory placement probably comes first… those kinda things may have to come before others." Confirmed and generalized into the suite's layer order — each layer only interpretable once the ones below it are known:
0. Exact-math reference per format (what the values ARE — before any error can be graded).
1. Substrate census + memory placement: which format × layout × lane paths exist at all; allocation behaviour, bandwidth by access pattern, LD/alignment sensitivities, transpose costs.
2. Storage behaviour: floor/ceiling censuses, scale statistics (no compute needed).
3. Conversion lanes: how values move between formats (schisms live here).
4. Compute: GEMM picks, accumulation — a "slow GEMM" may really be a transpose, a layout rejection, or a fallback; only readable after layers 1–3.
5. State & roles: activations, KV, routing (needs capture infrastructure + all above).
6. Mechanism hunts (WHY) last — they feed on anomalies the earlier layers surface.
Evidence from the FP8 campaign: the A1 capture tool gated 8 families; the S0 anchor had to reproduce known grades before the splits ladder was trusted; LAYOUT ran after SCALE/ACCUM and its findings (6 GB/s transpose, LD+1, RowWise eligibility) reframed numbers measured sessions earlier; session 5's F-order trap showed a layout bug silently poisoning lane results.

## Suite validation protocol — the fresh run is an exam (Cory, Jan 1, 2027, ~12:39 AM ET)

Cory's framing: the manual campaigns are teaching AnyChip what it can hunt for; after every corner of the 9070 XT is probed by hand, "we can do a fresh run of the anychip to see how well it performs on its own." Recorded as the suite's acceptance protocol: the FIRST fresh single run runs on the 9070 XT itself — the one card whose map was built by hand — and is graded against the hand record as the answer key. What the suite misses = suite gaps. What it contradicts = investigated both ways (suite bug or hand-record error; both are findings). Only a suite that reproduces the known map earns trust on an unmapped card. The audit's layer order (ANYCHIP-ORDER-AUDIT.md) is the suite's run order.

## Fast lane approved (Cory, Jan 1, 2027, ~12:47 AM ET)

Cory: group the fast remaining ideas together "so we can jump the line down." Approved: a triage pass classifies every QUEUED idea FAST (single short leg, reuses existing harness/captures, no model load, no new tooling) vs STANDARD, producing jobs/FAST-LANE.md. The ledger itself is NOT reordered (its catalog-order invariant stands); sessions simply work the fast lane first, then resume catalog order. Verdicts still land in the per-family files as usual. Honest expectation set with Cory: the count drops fast, total GPU hours barely move — TRAIN/SERVE/MODEL hold the hours regardless.
- **FAST LANE built (Jan 1, 2027, ~12:48 AM ET):** desk triage of all 1,268 QUEUED ideas against the fast criteria (single short leg, existing harness/captures, no model load, no missing piece, one-pass verdict; torn = STANDARD). **646 FAST** — jobs/FAST-LANE.md carries the per-family lists with reasons, the misclassified-QUEUED findings (rocBLAS-FP8 presuppositions #652/#711, the Vulkan-dependent cluster, cap-exceeding 8–100 h runs, power-state operations, #1766 vs the MIGraphX settlement, and more), and the projection: if the lane completes, settled goes 639 → **1,285 of 2,000**, leaving 622 STANDARD QUEUED. Ledger untouched, catalog order intact.

## Session 8 (subagent coordinator, Jan 1, 2027, ~1:46 AM → ~5:10 AM ET)

**Ledger: 807 DONE · 4 ANSWERED · 96 BLOCKED · 20 NOT-RUNNABLE · 1,073 QUEUED → 1,590 DONE · 4 ANSWERED · 133 BLOCKED · 23 NOT-RUNNABLE · 250 QUEUED.** All flips via build_ledger.update_status with the 2,000-line invariant re-verified after every batch (field-parse counts).

**Work order followed:** FAST-LANE.md first (all fast cells in INPUT/SPARSE/CALIB/MIXED/CONV/ATTN/MOE/MODEL/TRAIN/LANE/DETERM/EMUL/MULTI worked), then catalog order through the standard remainders of SPARSE, CALIB, CONV, ATTN, MOE, TRAIN, LANE, DETERM, EMUL, MULTI, MIXED, MODEL (fixtures only). Families fully closed this session: INPUT (except 3 capture cells), SPARSE, CONV, CALIB (except 4 capture cells), LANE (except 8 annotated), DETERM (except 5 SERVE-model cells), MULTI. Remaining QUEUED: SERVE 88 (never started — needs llama vehicles), MODEL 40 (census-bound + forward-bound), MIXED 31 / TRAIN 24 / ATTN 18 / MOE 13 (all annotated SERVE-model or stateful-harness), EMUL 15 (GPU legs written, not run), INPUT 3 + CALIB 4 (prompt-class captures), LANE 8.

**Misclassification flips executed** per the triage: Vulkan cluster → BLOCKED (#956, #1018, #1345, #1374, #1621, #1661, #1700, #1701, #1709, #1754, #1755, #1767, #1791–1793, #1860, #1916, #1487); builds-not-present → BLOCKED (#1704, #1705, #1746, #1756, #1757, #1795–1797, #1861, #1917, #1580); #1341 BLOCKED (MLA model absent); #1862 BLOCKED (second identical GPU); #1813, #1818 NOT-RUNNABLE (system operations); #1827 BLOCKED (clock class); #1766 NOT-RUNNABLE (MIGraphX settlement). MIOpen probe (job key 9999): FP8 conv2d raises "slow_conv2d_cuda not implemented for Float8_e4m3fn" → #1713/#1714/#1789/#1790 BLOCKED with that reason.

**Incidents (all disclosed in the family files):**
1. **MODEL census v1 is VOID.** jobs/model_census.py hand-rolled FP8 value tables in wrong units (e4m3 table capped at 1.875 in a domain scaled to 448) — every error it reported (~0.85–0.99) is garbage. Its first run also died silently on the 1.34B-element embedding (full float64 copy, OOM). v2 (jobs/model_census2.py) embeds the verified fp8bulk quantiser and was still running on the PC at session close (submissions are refused while the agent is busy); session 9 harvests model_census2.jsonl. The v1 output file must never be read as data.
2. **jobs/emul_gpu1.py was submitted but never confirmed running** — its ls-submit blocked ~45 min behind census2 and the local wait was killed; whether the job queued server-side is unknown. Session 9: check for ~/fp8-2000-run-out/emul_gpu1.json, rerun if absent.
3. train_sim1's first task instance was saturated (validation loss ~0) — all its gaps were noise-floor; the task was hardened (closer centres, label noise) and the whole batch rerun; only rerun values are verdicts. Its v_fp8 NaN and a params-unpack crash were also fixed en route.
4. train_gpu1 needed two repairs: _scaled_mm has no autograd (ERR #789 — straight-through estimator used) and requires_grad was missing on the weights.
5. Discarded-and-repaired first constructions (verdicts rest on repaired runs only): input #868/#874/#945, sparse #953 + sparse pick capture, calib_pc1's wholesale NaN run, CALIB #1058/#1059/#1066/#1077/#1082, mixed #1093/#1176 (int8 ×100-scale overflow arms), #1165 B-layout, conv #1228/#1235, ATTN #1311/#1335, MOE #1402/#1403–1405/#1428 (pre-written note wrong), LANE #1696/#1727/#1776/#1777/#1785/#1788, DETERM hash-cast + chain shapes, EMUL #1889/#1897/#1978, MOE-std #1395 (rebuilt with true local grid steps), #1411/#1435/#1437 notes corrected, TRAIN #1540/#1576/#1577 notes corrected (averaging failure is permutation symmetry, not grids), ATTN-std #1294/#1300/#1339 notes corrected, MIXED #1128 temperature arms were argmax-invariant (greedy level only, disclosed).

**WHY-OWED: no new items.** Every anomaly this session was explained in-family or traced to a disclosed job-construction bug. W1–W35 stand unchanged. (Nearest miss: the FP8 transpose pathology at 0.82 GB/s in LANE #1803 is W23's disease appearing in a new lane — already owed as W23.)

**Session-9 spawn notes:** (1) FIRST check the PC agent: harvest model_census2.jsonl (if the census died, rerun jobs/model_census2.py — expect hours; consider a vals-table searchsorted variant using E4M3FN_B.vals/E5M2_B.vals directly, which is v1's speed with correct tables), then check/rerun emul_gpu1. (2) SERVE (88) is the biggest block: llama-server/llama-cli legs with HIP_VISIBLE_DEVICES=0 + ROCR_VISIBLE_DEVICES=0; the INPUT #927–929 + CALIB #1035/#1036/#1065/#1086 prompt-class captures ride along. (3) MODEL table cells flip from the census the moment it lands. (4) The annotated SERVE-model cells in ATTN/MOE/TRAIN/MIXED/DETERM (~90) share the SERVE vehicles. (5) One GPU job at a time; the agent refuses submissions while busy — never stack ls-submit calls.

## Session 9 (subagent coordinator, Jan 1, 2027, ~3:25 AM → ~6:00 AM ET) — CATALOG END STATE

**Ledger: 1,590 DONE · 4 ANSWERED · 133 BLOCKED · 23 NOT-RUNNABLE · 250 QUEUED → 1,789 DONE · 4 ANSWERED · 183 BLOCKED · 24 NOT-RUNNABLE · 0 QUEUED = 2,000. The catalog is at end state: every cell is DONE, ANSWERED, BLOCKED (missing piece named), or NOT-RUNNABLE (reason named).** All flips via build_ledger.update_status with the 2,000-line invariant re-verified after every batch.

**W36 acknowledgment (Cory's order, Jan 1, 2027, ~3:57 AM ET, relayed during this session):** W36 (EMUL #1884 — the CPU emulation lane silently erases NaN where the native lane propagates it) is on the WHY-OWED list with its standing rule: an emulation-lane "clean" verdict never counts for any tensor that could carry NaN; NaN-sensitive checks run on the native lane; the hazard stands regardless of whether the mechanism hunt succeeds. Recorded for the WHY phase. It did not change this session's work order. WHY-OWED otherwise unchanged in session 9: W1–W36 stand; no new items minted (the iGPU GEMM crash was filed under the W12/W30 disease family in the EMUL record, not minted).

**What closed:**
- **MODEL census v2 harvested** (job 20270101-030633, "CENSUS2 DONE new=630"): the Glimmer per-tensor FP8 sensitivity map is FLAT — median e4m3 clamped rel-RMS 0.02650, IQR [0.02646, 0.02654], all 52 layers at 0.0265, deviants only tiny norm tensors. 27 census cells + EMUL #1927 flipped. The Qwen4 census (jobs/qwen4_census.py, 911 tensors) then landed the same constant: **both models' maps are flat at 0.0265** — #1451/#1452/#1476/#1477 closed on it (transfer vacuous; dense/MoE kinds one population).
- **EMUL GPU legs ran** (emul_gpu2): 11 cells. Headline: emulated FP8 BEATS the native torch route at decode rows M=1–8 (the native arm's flat ~3.3 ms is the FP8 repack/transpose disease, W23). iGPU legs BLOCKED with the reason measured (device enumerates only under ROCR_VISIBLE_DEVICES=2; first FP16 GEMM hard-crashes the process — W12/W30 family).
- **Prompt-class captures** (fp8cap3, jobs/capture9.py): INPUT #927/#928/#929, CALIB #1035/#1036/#1065/#1086, MOE #1382/#1398/#1399/#1409/#1410/#1416/#1432 closed from cap9_analyse. Router row flip rates 0.78–0.91 with entropy unmoved; multilingual classes are EASIER for FP8 than English prose; repetition is the worst class, inverting #929's premise.
- **SERVE family closed** (87 cells): miniature torch engine legs (serve_torch1/2 + kvfix + prefixfix + specfix), llama.cpp real-model legs (serve_llama: Glimmer Q3_K_M + Qwen4), scheduler simulation from measured step times, and assembled verdicts from the ENV record. 17 cells BLOCKED with the vehicle absence named (llama.cpp has no FP8 weight/KV type in this build; the 59.6 GB Glimmer HF checkpoint does not fit the 16 GB card for a torch serve) and #1671 NOT-RUNNABLE (human-rating verdict). DETERM's 5 serving cells closed from the same legs (median first divergence token 8.5; seeded reproducibility 1.0 incl. across restart).
- **ATTN/MIXED remainders closed:** hybrid legs (attn_qkv), generation legs (attn_spec: beam set fully replaced by FP8 KV; flips strike confident positions; speculative KV-mismatch costs ~4–5 acceptance points against a self-validated 1.000 matched arm), switch-decode, distillation legs (train_distill: FP8 student inherits teacher errors at the BF16 rate), and assembled verdicts; enc-dec/multimodal/TP cells BLOCKED with reasons.
- **LANE closed:** codegen study (lane_codegen3) — at -O2/-O3 the FP8 convert is ONE hardware instruction (v_cvt_pk_fp8_f32); at -O0 it vanishes into library calls at 25–30× cost; gfx1100/gfx1030 compile it to ~100 software instructions with zero converts; gfx942 cannot construct the OCP types through this header. Throttle run (#1741): no lane throttles in 10 min (FP8 247→243 TF, BF16 flat 130, Triton flat 41.7). #1708 BLOCKED (no llama.cpp FP8 GEMM exists to time).

**Incidents (all disclosed in the family files):**
1. census3 job ran under the name "model-census3" while executing model_census2.py — naming mismatch, output as designed.
2. emul_gpu2 died at its iGPU probe before its final JSON dump; the per-leg RESULT prints in the job output are the record (same dump-at-end fragility as session 8's emul_gpu1).
3. EMUL #1906's error arm was VOID in emul_gpu2 (transposed B in both paths; errors ~1.41 ≈ √2). Timings stood; the error arm was rerun corrected and self-verifying (emul_1906fix: int4-path 0.1038 vs int8 0.1274).
4. emul_igpu v1 saw zero devices (HIP mask alongside ROCR); v2 enumerated the iGPU and crashed on the first GEMM → BLOCKED flips.
5. capture9's fp8cap3 build failed twice (missing read_val forward declaration; compiler errors hidden by a head -40 filter) — third submission ran clean.
6. recon9b was killed by the 600 s stall watchdog during a home-wide recursive glob; all needed answers had printed first.
7. census2_check's first run lacked the venv prelude (no numpy) — fixed, rerun clean.
8. **serve_torch1's KV leg was VOID as built**: in a single full forward the cache is written but never read back, so kv_prec had no effect (bf16/fp8 losses identical to 4 decimals). Repaired as serve_kvfix (two-half threaded forwards): FP8 KV costs ~0.000–0.002 loss to ctx 4096 and matches BF16 KV on the planted-pair probe. The same single-forward trap voided serve_torch2's prefix leg (repaired as serve_prefixfix) and was fixed pre-run in attn_qkv's pair probe and attn_spec's beam (rewritten KV-threaded).
9. **serve_torch2's speculative leg was VOID**: its draft loop re-fed the last prompt token into a cache that already held it; the bf16/bf16 self-check failed and every acceptance printed 0.0. Replaced by serve_specfix (pending-logits discipline; attn_spec's same-form self-check = 1.000). Specfix's own matches-verifier-greedy invariant is unachievable on a random-init miniature (chunked vs single-token numeric paths diverge at near-ties) — disclosed in the SERVE file; its acceptance relations stand.
10. train_distill needed three fixture repairs (centres redrawn per call — the MoE v1/v2 bug class; a noiseless task with no teacher errors to inherit; full-batch non-convergence) before its verdicts.
11. lane_codegen v1 (objdump on fat binaries: nothing found) and v2 (label regex missed clang's trailing-comment label lines; `| head` pipes SIGPIPE-killed the timed-run link) were discarded; v3 (device-only -S assembly, fixed regex, no pipes) produced the verdicts.
12. qwen4_census needed three repairs: pyyaml missing in the venv (job now installs it), fp8bulk not present on the PC (quantiser embedded verbatim per the standing pattern), and a uint64 JSON serialisation crash at the first record write (default=str; shapes written as strings, summary casts back).
13. serve_llama's first run used a wrong Glimmer filename (the file is Particle-Muse-Glimmer-1.5-30B-Q3_K_M.gguf) — fixed and rerun.
14. serve_torch1's first run crashed on a q_kv() arity mismatch in the shared extracted engine (fixed in all four engine copies before their runs).
15. A service restart interrupted one coordinator exec mid-submission; state was re-verified from the ledger and the agent before continuing (the #1906 flip had landed; the serve_torch1 submission had landed and crashed per incident 14).

**Session-9 INTERESTING finds (Cory's filter):** (1) The per-tensor FP8 sensitivity map is FLAT on both 30B-class checkpoints at the same constant 0.0265 — per-tensor protection has nothing to select; this feeds DZ4/DZX (sensitivity-guided allocation gets no signal from cast error) and contradicts the standing assumption behind per-layer FP8 protection schemes. (2) Emulated FP8 beats the native torch FP8 route at decode rows (M≤8) because the native route pays the FP8 repack/transpose disease (W23) — an emulation win on the vendor's own lane. (3) FP8 KV is at parity with BF16 KV on loss and needle recall to ctx 4096 while INT8 KV is marginally worst — and q8_0-KV llama generations are character-identical to f16-KV at 384 tokens. (4) The FP8 convert is one hardware instruction at -O2+ and a 25–30× software path at -O0; RDNA 3/2 compile it to ~100 software instructions; CDNA 3's header cannot construct the OCP types at all. (5) Greedy token flips under FP8 strike confident positions at the same rate as uncertain ones (flip-position entropy 7.002 vs 6.987 overall) while perplexity moves ~0.003 — output identity and perplexity decouple. (6) Multilingual activations are EASIER for FP8 than English (Russian lowest at 0.236 vs prose 0.663 pooled E4M3); repetition is the worst class — the reverse of both standing intuitions.

**STOP.** Per the recorded sequence, the WHY phase (W1–W36), the all-format battery / AnyChip suite build, and the three prepped repo tests start only on the parent's word after Cory sees this close-out. DZ4 slotting is re-decided with Cory at the same point.

---

**POINTER (Jan 1, 2027, ~10:36 AM ET order — document work only):** the
all-format battery's queue now lives at ~/workspace/anychip-suite/ —
FORMAT-ROSTER.md (56 formats + 7 methods, incl. the prior-run splits Grok's
list missed), GRID-RULES.md (the 2,000 questions machine-tagged into
CORE 1,430 / ROLE 250 / SCALEQ 103 / HOME 87 / FLOATSPEC 82 / BLOCK 48, with
counted per-archetype applicability and the distilled size estimate), and
QUEUE.md (parked execution queue in the audit's layer order, gated on this
phase — the WHY phase — completing, then Cory's word). Nothing in the suite
home has been run.
