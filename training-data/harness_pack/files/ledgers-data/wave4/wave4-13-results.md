# AnyChip wave 4 — #13 Heat half-life (Dec 31, 2026)

**Verdict: PARTIAL BY DESIGN — no time-resolved router data exists on disk, so a temporal half-life cannot be measured from kept data; the cross-corpus substitute was measured instead: expert heat does NOT persist across workload changes (mean Spearman 0.32), while layer-level concentration does (Pearson up to 0.86).** Raw: PC ~/wave4-results-t9/results.jsonl. Data: the Dec 27 hot-expert run's four imatrix files (coding / json / math / prose) for Qwen4 — per-expert importance vectors (ffn_down_exps .in_sum, 256 experts × 40 layers per corpus). No model load, no GPU.

## Per-expert persistence (Spearman of expert rankings within each layer, averaged over 40 layers)
- coding~json 0.372 · coding~math 0.199 · coding~prose 0.436
- json~math 0.336 · json~prose 0.360 · math~prose 0.202
- **Mean 0.317.** Worst single layer 0.028 (math pairs) — some layers' hot experts are essentially unrelated between workloads. Math is the outlier corpus in every pairing.

## Layer-level persistence (Pearson across the 40 layers, from agg-results.json)
- effective_experts: coding~prose 0.864, coding~json 0.567, json~math 0.584, coding~math 0.356, prose~json 0.443, prose~math 0.067
- gini: coding~prose 0.844, others 0.10–0.65
- hottest_share: weaker still (two pairs ≈ 0 or negative)

## Reading
WHICH LAYERS run concentrated is a stable property of the model; WHICH EXPERTS are hot inside a layer is a property of the workload. A pooled-heat layout (the standing Q-tip config, pooled +3.2–6.1% from Dec 27) is therefore averaging over heat maps that agree only ~0.32 — the pooled gain is real but it is the floor of what per-workload heat layouts could pay, and any "heat half-life" in deployment is governed by workload switches, not wall-clock decay. A true temporal half-life needs an instrumented router log over time, which does not exist yet; producing one is a new run, not an analysis.

## True temporal half-life — scoped plan (Dec 31, 2026 follow-through; NOT run)

**Status: scoped only. Nothing below has been built or run. Every PC-side fact is marked "to verify on the box" — this plan was written VM-side without access to the PC source tree, so no claim here that the build is small should be read as verified.**

### 1. The instrument

- The only MoE on the box is Qwen4-35B-A3B as a GGUF; the serving stack is the wave-4 llama.cpp HIP build (PC `~/wave4-llama`, commit `6ea86e8` as reported by the binary — to verify on the box).
- Plan: patch that build to dump, **per decoded token, per MoE layer, the router's top-k expert ids + weights** to a JSONL sidecar, one record per (token, layer), token index as the time axis. Record format sketch: `{"t": <decode token index>, "l": <layer>, "e": [<top-k expert ids>], "w": [<top-k weights>]}`.
- **Where the router lives (design knowledge, to verify on the box):** in llama.cpp the Qwen35-MoE graph is built in the model's source file (expected `src/models/qwen35moe.cpp` in this vintage). Per MoE layer it applies the router weight (`ffn_gate_inp`) to the hidden state, normalises the router scores (softmax/sigmoid per the model's router variant), and takes a top-k, producing tensors of the `ffn_moe_topk` / probs family that then drive the expert gather. The dump hook belongs at that top-k tensor: it is the last point where (expert id, weight) pairs exist as a small dense tensor before the expert FFNs consume them. Exact tensor names, the router normalisation variant, and the top-k value (expected k = 8 for this model) are **to verify on the box** against the actual source and the GGUF metadata (`n_expert`, `n_expert_used`).
- **Callback vs source patch (to verify on the box):** llama.cpp has historically exposed an eval/graph callback on the context (`cb_eval` in `llama_context_params`, fired per graph tensor during compute) that tools use to inspect intermediate tensors by name. If commit `6ea86e8` exposes it and the top-k tensor is materialised and named in the decode graph, the instrument is a *tool-side* change only (a small driver that registers the callback, filters by tensor name, and writes the sidecar) — no model-code patch. If the callback is absent, renamed, or the top-k tensor is fused/not materialised in this vintage, a source patch in the model file is required. **Which of these two routes is real is the single largest cost uncertainty in this plan and can only be settled by reading the tree on the box.**
- **Hybrid architecture caveat:** Qwen4-35B-A3B is a hybrid — not every block is the same kind of layer (attention type alternates), and only layers carrying an MoE FFN have a router at all. The wave-4 substitute data shows router importance tensors for 40 layers, but the exact count of MoE-FFN layers, and whether any layer lacks `ffn_gate_inp`, is **to verify on the box** from the GGUF header. Layers without a router emit no sidecar records; the analysis must key heat vectors per layer actually present, not assume 40 uniform layers.
- **Expected sidecar size:** per (token, layer) record with k = 8: 8 small ints + 8 floats in JSON ≈ 150–200 bytes. At 40 router layers that is ≈ 6–8 KB per decoded token. For the designed run below (8,192 decoded tokens) ≈ **50–65 MB JSONL**; at the 16k-token ceiling ≈ 100–130 MB. Trivial next to the model file; if size ever mattered, a binary packing (uint8 ids — 256 experts fit in one byte — plus fp16 weights ≈ 24 B/record) would cut it ~8×, but JSONL is the design because the analysis reads it directly.

### 2. The run design

- **Workload stream:** one session, four workload blocks in fixed order — coding → prose → math → json — each block = a prompt for that workload followed by exactly **2,048 decoded tokens** of generation. Total **8,192 decoded tokens** (design range 8–16k; 8,192 is the scoped figure, extendable to 4 × 4,096 = 16,384 only if the first pass shows correlation still moving at block end). Switch points are known exactly: decode-token indices 0, 2048, 4096, 6144.
- **Conditions:** temperature 0, fixed seed, single session (no restart between blocks — the KV/session state carries across switches, which is the deployment condition being measured), 9070 XT only with `ROCR_VISIBLE_DEVICES=0` (the standing isolation), patched build in its own directory (see risks).
- **Analysis (VM-side python, after the run):**
  - Per layer, build expert-heat vectors over sliding windows of W = 128 decoded tokens, step 32: heat = summed router weight mass per expert within the window, normalised to sum 1 (top-k frequency as a cross-check).
  - For each switch point and each layer: let H₀ = heat vector of the last window before the switch. Compute C(L) = Spearman(H₀, heat of the window centred L tokens after the switch), for L from 0 to the end of the next block.
  - Block-internal baseline: C_block = mean Spearman between window pairs separated by comparable lags *inside* one block (the correlation level heat has with itself when the workload does not change).
  - **Half-life L½ = the lag at which C(L) crosses C_block / 2**, interpolated between window steps, reported per layer and as a median across layers.
- **The number that answers the queue item:** a single L½ in tokens (median across MoE layers, with the per-layer spread). That is the temporal half-life #13 asked for: how many tokens of a new workload it takes for the previous workload's hot-expert layout to be half-forgotten.
- **What would falsify "half-life" as a concept here:** if C(L) drops to its new-block asymptote within the first window after a switch and is flat thereafter, there is no decay constant — heat is a **workload step function**, and the honest verdict is "no half-life exists; layout staleness is governed entirely by switch points" (consistent with, and sharper than, the cross-corpus substitute above). The opposite falsifier: if C(L) never falls to C_block / 2 within a full block, the half-life exceeds 2,048 tokens and the pooled layout is effectively permanent on deployment timescales — also a complete answer.

### 3. Cost

All figures are estimates from the design; PC-side items carry the uncertainty stated.

| Piece | Estimate | Uncertainty |
|---|---|---|
| Instrument (callback route) | ~100–200 lines in 1–2 tool/driver files, no model-code change | Only if the eval callback exists and the top-k tensor is named/materialised in this vintage — to verify |
| Instrument (source-patch route) | ~150–300 lines across 2–3 files (model graph hook + writer + CLI flag) | Tensor-name and graph-shape details to verify; estimate could move ±50% |
| Scoping/verification read of the PC tree | ~30 min of the job: confirm commit, callback presence, tensor names, MoE layer count | Settles which route above is real before any code is written |
| Rebuild | One HIP rebuild of the patched tree, est. 15–40 min on the 9900X3D at capped threads | To verify — no timed build of this tree is in the record |
| The run | 8,192 decoded tokens: minutes of pure decode at A3B speeds, but bound the whole job at **30 min wall** including model load, dump overhead, unload, and VRAM-baseline verification | Dump overhead unmeasured by design (see risks) |
| Analysis script | VM-side python, est. 1–2 h to write and run (JSONL → windowed heat vectors → Spearman curves → L½) | Low uncertainty; pure data work |
| **Total** | **≈ 4–7 hours of work end to end, of which exactly one bounded PC job (≤ 30 min box time)** | Dominated by which instrument route the tree forces |

**Risks, stated plainly:**
- **The dump path perturbs timing.** Callback or patch overhead per token is real and unmeasured; any tok/s from the patched build is invalid for speed claims. This instrument measures *heat only* — it must never feed a performance number.
- **A patched build must never become the serving build.** It lives in its own directory, is never pointed at by Q-tip's launch config, and is deleted or clearly quarantined after the run. The standing serving build stays untouched.
- **Bounded model load rules apply:** the run loads Qwen4 once, unloads after, and the job verifies VRAM returns to baseline (rocm-smi before/after) — the standard unload + baseline check, not optional.
- **Temp-0 single-session decode is the measurement, not a demo:** if generation degenerates into repetition inside a block, that block's heat is still real router data, but the run report must flag it rather than quietly averaging it in.

### 4. Verdict

**Bounded: yes — one small instrument (≤ ~300 lines worst case), one rebuild, one ≤ 30-minute bounded run, and 1–2 hours of VM-side analysis (≈ 4–7 hours total) buys the true temporal half-life or a clean proof that no half-life exists; recommendation: build it as its own small job later, on Cory's pick, and leave #13 PARTIAL until then.**
