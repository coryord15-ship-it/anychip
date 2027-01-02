# MoE Placement Test -- Arm 2, Measured-Hot Placement

**Date:** Nov 28, 2026, ~9:45-9:58 PM EST
**Article:** Qwen3-Coder-30B-A3B-Instruct Q4_K_M (18.63 GB,
128 experts, 48 layers, arch qwen3moe)
**Battery (identical to Arm 1):** code / math / story / chat,
temperature 0, 300 max tokens, context 16384, 12 threads,
client wall-time tok/s. Each config ran the battery twice
(pass 1 cold, pass 2 warm); comparisons use pass 2, pass 1
is shown for the warmup/learning drift.
**Arm 1 bar:** 30.15 tok/s mean (LM Studio, offloadRatio 0.7).

## Route: standalone vendor llama-server (proven, then used)

LM Studio cannot pass `-ot`/`--n-cpu-moe` and has no
load/unload API, so Arm 2 ran on the standalone
`llama-server.exe` from LM Studio's own ROCm backend
(`llama.cpp-win-x86_64-amd-rocm-avx2-2.83.0`), with the
vendor bin (`win-llama-rocm-vendor-v6\bin`, the only place
`libhipblas.dll` exists) put on PATH -- the fix for the
historical modal-dialog hang. Proven first on gpt-oss-20B:
health OK in ~7 s, code prompt at 129 tok/s client-side,
tree killed clean. No hang on any run tonight.

Flags confirmed present in this build's `--help`:
`-ot/--override-tensor`, `--cpu-moe`, `--n-cpu-moe`,
`--moe-cache-mib`, `--moe-cache-cpu-share`. **No per-expert
activation logging exists in mainline llama.cpp** -- no
flag produces it (full help text captured).

## The hotness table: BLOCKED, not faked

The only true per-expert profiler is the adrianhoehne fork
(`--moe-layer-perf-out`). Its release binary
(`release-05-07-2026`, `llama-exp-win-all-x64.zip`, Windows
Vulkan/CUDA/SYCL builds) was downloaded to
`D:\YourProject\moe-arm2\fork\` -- and then **flagged by a
security execution-risk check and NOT run**. Running
third-party binaries from that download needs Cory's
explicit go-ahead. So:

- **No per-layer activation-share table exists for Arm 2.**
  Nothing below is dressed up as one.
- What ran instead is the strongest mainline substitute:
  the engine's own expert cache (Arm A), which *is*
  measured-hot placement -- it counts activations at
  runtime and keeps the hottest experts in VRAM -- plus a
  positional split arm (Arm B) and a bridge control.

## Budget (equal-budget rule, from a GGUF header parse)

Tensor-exact layout of the 30B GGUF: expert stacks total
17.44 GB across 48 layers (mean 366 MB/layer, range
278-392 MB; one final tensor's size is offset-bounded,
~+0.12 GB), all dense (attention/embedding/router) tensors
total 1.07 GB.

| Config | GPU-resident weights | How |
|---|---|---|
| Arm 1 (LM Studio 0.7) | ~13.2 GB | ~34 of 49 layers, all tensors |
| Bridge control | ~13.2 GB | standalone, `-ngl 34`, plain split |
| Arm B split | ~13.15 GB | all dense on GPU + expert stacks of layers 15-47 on GPU; experts of layers 0-14 on CPU (`-ot`) |
| Arm A cache | ~12.6 GB | all dense on GPU + all experts on CPU + `--moe-cache-mib 11500` (log confirms: "ROCm0 MoE cache size = 11497.85 MiB for 16740.00 MiB of host experts") |

Budgets match within ~0.6 GB (the cache figure is a cap).
KV cache (ctx 16384) and compute buffers are additional
and comparable across configs. The 30B was never fully
offloaded; max GPU weight load ~13.2 GB on the 16 GB card.

## Numbers (tok/s, client wall time)

### Arm B -- split (dense all GPU, experts of layers 0-14 on CPU)

| Pass | code | math | story | chat | Mean |
|---|---|---|---|---|---|
| 1 | 38.76 | 45.40 | 45.90 | 48.35 | 44.60 |
| 2 | 45.31 | 46.21 | 45.79 | 48.68 | **46.50** |

### Bridge control -- plain layer split, standalone engine

| Pass | code | math | story | chat | Mean |
|---|---|---|---|---|---|
| 1 | 36.21 | 40.62 | 40.94 | 42.72 | 40.12 |
| 2 | 40.85 | 41.11 | 41.05 | 42.78 | **41.45** |

### Arm A -- expert cache (all experts CPU + 11.5 GB GPU LRU cache)

| Pass | code | math | story | chat | Mean |
|---|---|---|---|---|---|
| 1 | 21.53 | 34.00 | 36.59 | 41.68 | 33.45 |
| 2 | 29.40 | 34.49 | 37.55 | 42.07 | **35.88** |

### Arm 1 reference (LM Studio, ratio 0.7, single pass)

code 27.90 / math 31.27 / story 28.55 (243 tok, stopped
early) / chat 32.88 -- **mean 30.15**.

## Verdict

Decompose Arm B's headline before believing it:

- **Serving path, not placement: +11.3.** The bridge control
  -- Arm 1's exact positional split, same budget, but
  served by the standalone llama-server instead of LM
  Studio -- scores 41.45 against Arm 1's 30.15. Most of
  Arm B's apparent +16.4 over Arm 1 is the LM Studio
  serving path being slower on this rig, not placement.
  (Corroborated by the control model: gpt-oss-20B code ran
  63.11 tok/s through LM Studio in Arm 1 and ~129-140
  tok/s through the standalone server tonight.)
- **Placement, same engine, same budget: +5.05 (+12%).**
  Arm B beats the bridge 46.50 vs 41.45. The win is
  arrangement, and it is the classic MoE split: every
  layer's attention/dense tensors live on the GPU (they
  are small -- 1.07 GB total -- and fire for every token),
  and only the bulky expert stacks are split. Arm 1's
  ratio split wastes GPU bytes replicating that split at
  whole-layer granularity, leaving ~14 layers' attention
  on the CPU. Note this choice was *positional*, mirroring
  Arm 1's layer range -- it was not driven by measured
  per-layer hotness, because that data is blocked (above).
- **The dynamic expert cache loses to the plain split.**
  Arm A's measured-hot LRU cache reaches only 35.88 --
  below even the bridge's dumb positional split at the
  same budget. The learning effect is real (pass 1 -> 2:
  +2.43 mean; the cold first prompt, code, gained +37%),
  but on this battery the cache's hit economics don't beat
  simply parking two-thirds of the stacks in VRAM
  permanently. As a competitor arm, mainline's automatic
  hot-expert caching is beaten by static placement here.

**Plain verdict:** at equal VRAM budget on this card,
*how* you split beats *that* you split: dense-on-GPU +
expert-split is worth ~+12% over the default layer split
in the same engine. Runtime-learned hot-expert caching
(the only measured-hot mechanism mainline offers) does
not beat static placement on this battery. Whether
*profile-driven* per-layer placement (the fork's data)
adds anything over Arm B's positional choice remains
untested -- it is exactly the piece waiting on Cory's
word about the fork binaries.

## Caveats

- **Comparability confound (the big one):** Arm 1 was
  served by LM Studio; Arm 2 by the standalone build of
  the same llama.cpp lineage. The bridge control exists
  precisely to price that difference (+11.3 tok/s); all
  placement claims above are made *within* the standalone
  engine only.
- **No per-expert/per-layer activation table.** Blocked,
  not skipped -- see above. Arm B's layer choice is
  positional, and any future claim that hotness-driven
  selection beats it needs the fork profile.
- **Battery generalization:** hotness (and cache behavior)
  measured on 4 prompts x 300 tokens may not generalize;
  it is the plan's fixed battery, kept for comparability.
  The cache arm's pass-1->2 gain would presumably grow
  with longer, topic-stable sessions and shrink with
  topic switching -- untested here.
- Story generated the full 300 tokens in all standalone
  runs vs 243 (early stop) in Arm 1 -- a small
  serving-path behavioral difference, noted for the
  record; it does not drive the means.
- Single runs per config (two passes each); pass-to-pass
  drift of +1.3 to +2.4 tok/s exists in every config, so
  differences under ~2 tok/s should be read as noise.
  The B-vs-bridge gap (+5.05) and A-vs-bridge gap (-5.57)
  are both clear of that band.
- One non-fatal engine note: the standalone server logs
  "rocblaslt error: Cannot read TensileLibrary_lazy_
  gfx1201.dat" and falls back; generation is unaffected.
  Flash Attention over K/V rows is disabled by the ROCm
  backend in this build (same for all standalone arms).

## Safety / housekeeping

- LM Studio verified empty (all 7 models not-loaded)
  before every standalone load; nothing ran concurrently.
- The 30B was never fully GPU-offloaded in any config
  (max ~13.2 GB of weights); the 0.7 / context-16384
  concrete config in LM Studio was never touched.
- Every standalone server tree was killed at the end of
  its run (pids 8848, 23276, 12720, 9916); final check:
  Joe Link idle, queue empty, LM Studio empty, RAM free
  back to 24.8 GB.
- The fork binaries sit unrun at
  `D:\YourProject\moe-arm2\fork\` pending Cory's decision.
- Jobs: `20261128-214508-moe-arm2-proof`,
  `20261128-215131-moe-arm2-run`,
  `20261128-215602-moe-arm2-bridge` (Joe Link "failed"
  labels are the known v1.0 meta-save bug; all outputs
  complete).
