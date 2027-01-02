# MoE Placement Test -- Arm 1 Baseline, Primary Article

**Date:** Nov 28, 2026, ~7:29 PM EST
**Route:** Joe Link job `20261128-192942-moe-arm1-30b-fixed`
**Article:** Qwen3-Coder-30B-A3B-Instruct Q4_K_M (18.63 GB,
128 experts, arch qwen3moe) -- the primary test article.
**Settings:** temperature 0, 300 max tokens, same fixed battery
as the gpt-oss control run.

## The load failure, root-caused (LM Studio server log)

First attempt tonight (job `20261128-192038-moe-arm1-30b`) failed
with HTTP 400 in 23 s -- no lockup. The server log
(`.lmstudio/server-logs/2026-11/2026-11-28.1.log`) says why:

- `common_fit_params: failed to fit params to free device
  memory: n_gpu_layers already set by user to 31, abort`
- `allocating 17444.50 MiB on device 0: cudaMalloc failed:
  out of memory` / `failed to allocate ROCm0 buffer of size
  18291888128`

The 30B had **no saved per-model load config** and neither
preset pins load fields, so LM Studio's JIT path defaulted to
full GPU offload (ratio 1.0, all layers) and its fit routine
refused to reduce an explicitly-set value. 17.4 GB of GPU
allocations on a 16 GB card = load death. This is also the
family of job-046's evening lockup: the load config, not the
model, is the hazard.

## The fix

Created the model's concrete load config in LM Studio's own
format (`.lmstudio/.internal/user-concrete-model-default-config/
lmstudio-community/Qwen3-Coder-30B-A3B-Instruct-GGUF/
Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf.json`), mirroring the
8B judge's file: contextLength 16384, cpuThreadPoolSize 12,
**offloadRatio 0.7**, numParallelSessions 1,
keepModelInMemory false. LM Studio restarted by Joe afterward.

## Numbers (offloadRatio 0.7, context 16384)

- JIT load + first tokens: **7.8 s**
- code: 300 tok in 10.8 s = **27.90 tok/s**
- math: 300 tok in 9.6 s = **31.27 tok/s**
- story: 243 tok in 8.5 s = **28.55 tok/s** (stopped early)
- chat: 300 tok in 9.1 s = **32.88 tok/s**
- **Mean: 30.15 tok/s**

Footprint after load: system RAM free fell 25.4 GB -> 6.3 GB
(~19 GB resident on the CPU side: the ~30% of weights not on
the GPU, plus KV and runtime). Machine load 79%.

## Split sweep (same battery, same settings, only the ratio moves)

- offloadRatio 0.50: code 23.94 / math 25.69 / story 26.80 /
  chat 26.85 -- **mean 25.82 tok/s** (load 5.5 s)
- offloadRatio 0.70: **mean 30.15 tok/s** (table above)
- offloadRatio 0.85: code 33.58 / math 36.13 / story 35.16 /
  chat 35.58 -- **mean 35.11 tok/s** (load 7.4 s)
- offloadRatio 1.00: does not load (OOM, see above)

Roughly +4.6 tok/s per +15 points of GPU residency across the
measured range -- a clean, monotonic placement curve.

## Reading

- Control (gpt-oss-20B, fully GPU-resident): mean 54.67 tok/s.
- Primary (30B, 70% GPU): mean 30.15 tok/s. The placement cost
  is real and measurable -- the phenomenon this test exists to
  quantify.
- Arm 1 note for the write-up: pure LM Studio default is NOT a
  runnable arm for this article on this card (the JIT default
  OOMs). Arm 1 = the fitting config above. Placement is not an
  optimization here; it is a precondition.
- Next per plan: vary the split (the -ot / n-cpu-moe arm),
  then the activation-logging route decision (fork profiler
  vs mainline cache stats).
