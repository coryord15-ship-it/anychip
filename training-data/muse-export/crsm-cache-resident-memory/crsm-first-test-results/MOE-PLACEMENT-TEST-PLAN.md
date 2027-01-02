# MoE Expert Placement Test — Scope

**The idea (Cory's, reframed by Bob):** the payoff isn't the 64 MB
cache — it holds only a handful of experts. The payoff is deciding
which experts live in the 9070 XT's 16 GB of VRAM and which sit in
system RAM, and predicting the hot ones ahead of time. llama.cpp
already allows manual placement, so there is a real baseline to test
against.

**Why it might work:** experts specialize. A coding conversation fires
a different expert mix than a story or a math session, and the mix is
stable *within* a topic. If the next topic's hot set can be predicted
from the conversation so far, the right experts can be resident before
they're needed instead of paged in on a miss.

## Test article

A real MoE model that does NOT fit comfortably in 16 GB at useful
quantization, so placement actually binds. Candidates:

- **Qwen3-30B-A3B** (30B total, ~3B active) at Q4 — ~18 GB. The
  natural candidate: slightly too big, 128 experts per layer.
- **gpt-oss-20B** (~21B total, ~3.6B active, MXFP4 ~12 GB) — fits,
  weaker test of placement, useful as a control.
- Mixtral 8x7B — too big for this card's RAM/VRAM balance to be the
  first test; skip.

Primary: Qwen3-30B-A3B Q4 via LM Studio / llama.cpp on the 9070 XT.

## Arms (same prompts, same settings, only placement changes)

1. **Default offload.** llama.cpp/LM Studio decides (experts split by
   layer count, e.g. a fixed number of MoE layers on CPU). This is
   what a user gets today.
2. **Measured-hot placement.** First pass: run the prompt set with
   expert-activation logging, count fires per expert per topic, then
   place the globally hottest experts in VRAM up to the byte budget.
   Static, informed, no prediction.
3. **Topic-predicted placement.** A compact index (the CRSM resolver's
   job) classifies the incoming conversation's topic from its first
   tokens and selects that topic's hot set for VRAM. Placement changes
   when the topic changes. This is the arm the whole CRSM thread has
   been building toward.

## Workloads

Fixed prompt batteries per topic — code, math, story/prose, chat —
each long enough (multi-hundred-token generations) for expert paging
to matter, run in topic blocks and in a topic-switching sequence
(blocks of A, then B, then A) to measure switch cost.

## Metrics

- Tokens/sec per arm per topic (the headline).
- Expert miss cost: time spent with experts resident in RAM vs VRAM —
  via llama.cpp timing logs where available, else inferred from
  tok/s deltas between arms.
- Switch penalty: tok/s in the first N tokens after a topic change,
  arm 3 vs arm 1.
- VRAM/RAM footprints per arm (must be equal-budget: same total bytes
  in VRAM across arms, or the comparison is rigged).

## Controls / honesty rules

- Same quant, same context length, same prompts, same seed settings.
- Equal VRAM byte budget across arms.
- Report per-topic and pooled; a placement that wins on code and
  loses on story gets reported as exactly that.
- The null result is publishable inside the project: if predicted
  placement doesn't beat measured-hot static placement, prediction
  adds nothing over counting, and we say so.

## What it needs

- llama.cpp build with expert-offload controls (`--n-cpu-moe` /
  tensor-override placement) — LM Studio's bundled engine may or may
  not expose per-expert placement; if it only exposes per-layer,
  arm 2/3 fall back to per-layer hot placement, which is coarser but
  still testable. This is the first thing to verify.
- Expert-activation logging: llama.cpp has expert-usage debug output
  in recent builds; otherwise a small patch or a proxy that infers
  from timing (worse). Second thing to verify.
- The topic classifier for arm 3: the CRSM CPU resolver over a small
  topic index — 20 us a lookup, already built and measured.

## Sequence

1. Verify llama.cpp knobs (placement granularity, activation logs).
2. Arm 1 baseline numbers.
3. Activation logging pass; build hot tables.
4. Arm 2 numbers.
5. Arm 3: wire the resolver as the predictor; numbers.
6. Write-up with the same rules as the CRSM exchange: raw numbers,
   nulls included.

---

## Addendum — Step 1 verification results (Nov 28, 2026, primary sources)

**Placement controls exist, and LM Studio already exposes the main one.**

- llama.cpp mainline: `--cpu-moe` (all expert weights on CPU) and
  `--n-cpu-moe N` (expert weights of the **first N layers** on CPU).
  Both are shortcuts that inject `--override-tensor` rules.
- `--override-tensor` (`-ot`) takes regex patterns, first match wins,
  so **arbitrary layer sets** are placeable — e.g. offload only late
  layers: `-ot "blk\.(4[0-7])\.ffn_(gate|up|down)_exps\.weight=CPU"`.
- LM Studio (current 0.4.29, Nov 25 2026) has a GUI slider, "Number of
  layers for which to force MoE weights onto CPU," wrapping
  `--n-cpu-moe` — Arms 1 and the coarse form of 2 need no flags at
  all. Since 0.4.24 it also accepts raw llama.cpp **argument
  overrides** per model; non-GUI flags are confirmed working through
  it by a first-hand report, and `-ot` specifically is *plausible but
  unverified* through that field (the bundled engine, llama.cpp
  b11337 as of 0.4.26, certainly contains `-ot` — it has existed
  upstream since April 2025). A 5-minute in-app test settles it.
- One open dispute: a GitHub issue claims LM Studio's slider moves
  entire layers, not just expert weights. LM Studio hasn't replied.
  Verify empirically in the first run (watch what lands in VRAM).

**Correction to the plan's language — placement is per-layer, not
per-expert.** In GGUF, all experts of a layer live in one stacked
tensor. Nothing can put expert 17 in VRAM and expert 42 in RAM within
the same layer. Arms 2 and 3 therefore choose **which layers' expert
stacks** are VRAM-resident. Topic prediction picks a per-topic layer
set; it does not pick individual experts. The test still works — the
unit of placement is just coarser than the original framing.

**Activation logging is the real gap.** Mainline llama.cpp has **no**
per-expert activation logging — no flag produces it. Options:

- **Fork (adrianhoehne/llama.cpp):** adds `--moe-layer-perf-out
  experts.json` (per-expert usage stats) and `--moe-hot-cache` to
  consume the profile. The only true profiler. Costs: a separate
  build, run outside LM Studio, ROCm behavior untested.
- **Mainline `--moe-cache-mib`:** llama.cpp now has its own GPU LRU
  cache for CPU-resident experts, with aggregate hit/miss stats at
  `-lv 4`. No per-expert data, but it is itself a baseline arm —
  "let the engine cache hot experts automatically" is the competitor
  any predicted placement has to beat.
- An unmerged upstream PR (#26563) does heatmap-based hot-expert
  caching, but it is CUDA-only — irrelevant on this card.

**Revised sequence:** (1) done. (2) Arm 1 via the LM Studio slider.
(3) Test whether `-ot` survives LM Studio's argument overrides; if
yes, Arm 2 (arbitrary hot layer sets) runs inside LM Studio too.
(4) Profiling route is the one open decision: fork build for true
per-expert data, or mainline cache stats and layer-level inference.
(5) Arm 3's predictor picks layer sets per topic under the same
equal-VRAM-budget rule.
