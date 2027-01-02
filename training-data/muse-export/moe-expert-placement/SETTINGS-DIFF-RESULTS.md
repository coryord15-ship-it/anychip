# MoE Placement Test -- Step 1: Settings Diff (Bob's #2)

**Date:** Nov 28, 2026, ~10:26-10:34 PM EST
**Question:** Arm 2's bridge control (standalone llama-server,
-ngl 34) beat Arm 1 (LM Studio) 41.45 vs 30.15 tok/s, both by
client wall time. Was the +11.3 a real LM Studio serving-path
tax, or a settings/measurement difference?
**Method (Bob's):** extract LM Studio's EFFECTIVE settings
from its server log, run the standalone server with exactly
those settings, time BOTH sides by server-reported timings
only (LM Studio log timing lines; standalone response
`timings.predicted_per_second`). Battery identical to
Arms 1/2: code/math/story/chat, temp 0, 300 max tokens,
ctx 16384.
**Engine both sides:** LM Studio ROCm backend
`llama.cpp-win-x86_64-amd-rocm-avx2-2.83.0`;
`llama-server --version`: `version: 1.0.0-dev (build 1,
commit 33aeb17)`, built with Clang 21.0.0 for Windows AMD64.
LM Studio serves through the same engine build internally.

## First finding: the saved config is NOT what the brief said

The concrete config on disk
(`.lmstudio/.internal/user-concrete-model-default-config/
lmstudio-community/Qwen3-Coder-30B-A3B-Instruct-GGUF/
Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf.json`, read
read-only, NOT changed) contains:

| Field | Value |
|---|---|
| contextLength | 16384 |
| cpuThreadPoolSize | 12 |
| **offloadRatio** | **0.85** |
| numParallelSessions | 1 |
| keepModelInMemory | false |

Arm 1's split sweep left the file at 0.85 (its last swept
value); nobody reset it to 0.70. The server log confirms the
effective value: `common_fit_params: failed to fit params to
free device memory: n_gpu_layers already set by user to 42,
abort` -- 0.85 x 49 layers = 42. So tonight's LM Studio runs
are at **n_gpu_layers 42**, and the correct historical
client-wall comparison at this ratio is Arm 1's sweep point
0.85 = 35.11, not the 0.70 baseline of 30.15.

## Effective settings, side by side

| Setting | LM Studio (from its server log) | Standalone MATCH42 (as run) |
|---|---|---|
| n_gpu_layers | **42** (log, explicit) | `-ngl 42` |
| threads | **12** (`llama threadpool init, n_threads = 12`) | `-t 12` |
| context | **16384** (`n_ctx_slot = 16384`) | `-c 16384` |
| parallel slots | **1** (`n_slots = 1`) | `-np 1` |
| kv_unified | **'true'** (log) | 'false' (build default; log) |
| flash attention | not exposed (log + settings files searched) | build default |
| KV cache type | not exposed | build default (f16) |
| batch / ubatch | not exposed | build defaults |
| mmap / load mode | not exposed | build default (mmap on) |

LM Studio's log contains no llama_context init dump, and a
grep of its settings files found no load knobs beyond the
concrete config -- flash/KV/batch/mmap are simply not
observable from LM Studio's side. The standalone ran those
at the same engine build's defaults. The one named
difference, kv_unified true vs false, has no plausible
speed effect at 1 slot.

Full standalone command lines:
- MATCH42: `llama-server.exe -m <Q4_K_M.gguf> --host 127.0.0.1 --port 18099 -c 16384 -t 12 -np 1 -ngl 42` (vendor bin on PATH, cwd = backend dir)
- BRIDGE34: same with `-ngl 34`

## Numbers (server-reported decode tok/s)

### LM Studio, ngl 42 (log timing lines, eval rate)

| Pass | code | math | story | chat | Mean |
|---|---|---|---|---|---|
| 1 | 50.34 | 51.29 | 51.59 (283 tok) | 51.36 | 51.40 |
| 2 | 51.29 | 51.19 | 51.62 (283 tok) | 51.42 | 51.38 |

Prompt eval (warm): 91.8-212.0 tok/s. Per-request server
totals: 5.60-6.50 s for 283-300 tokens. RAM: 24.8 GB free
before load -> 5.2 after load -> 3.6 after the battery.
JIT load + first tokens: 8.4 s.

### Standalone MATCH42, ngl 42 (response timings)

| Pass | code | math | story | chat | Mean |
|---|---|---|---|---|---|
| 1 | 51.68 | 52.84 | 52.48 (295 tok) | 52.22 | **52.30** |
| 2 | 53.30 | 53.45 | 55.06 | 54.46 | 54.07 |
| 3 | 55.55 | 55.31 | 55.87 | 55.31 | 55.51 |

RAM free with server loaded: 6.4 GB. Note the steady climb
pass over pass -- warm-up drift (clocks/caches), present in
both engines; this is why pass1->pass2 deltas are not a
noise band.

### Standalone BRIDGE34, ngl 34 (response timings; reference)

| Pass | code | math | story | chat | Mean |
|---|---|---|---|---|---|
| 1 | 41.64 | 43.24 | 43.49 (278 tok) | 43.11 | 42.87 |
| 2 | 43.26 | 43.35 | 43.45 | (tail cut) | ~43.3 |

Cross-check: Arm 2 measured this same config at 41.45 by
client wall time. Server total time reconstructed from
tonight's timings (prompt ~0.4 s + 300/43.3 eval ~6.9 s =
~7.3 s) matches Arm 2's client wall (7.34 s for code)
almost exactly -- the standalone client path adds
negligible overhead, so Arm 2's standalone numbers were
honestly measured.

## Verdict

**The gap does not survive exact matching.** At the
settings LM Studio provably ran (ngl 42, 12 threads,
ctx 16384, 1 slot), LM Studio's own server timings give
51.39 tok/s mean decode; the standalone server at the same
settings gives 52.30 on its first pass (+0.9, ~2%, inside
the warm-up drift both sides show) and climbs from there.
There is no +11.3 LM Studio serving-path tax under
server-timing measurement.

The historical 41.45 vs 30.15 was confounded:

1. **Unlike measurements.** Arm 1's LM Studio numbers were
   client wall-clock; no server timings were captured that
   night, so that side cannot be reconstructed. Tonight,
   the same client pattern against LM Studio would have
   read ~48-49 tok/s (server totals 5.6-6.5 s per
   283-300-token request), not 30. Whatever slowed Arm 1's
   wall clock that night (machine load was noted at 79%
   during the run) was not in the engine's serving path as
   measured tonight.
2. **An unlogged settings drift.** The "LM Studio at 0.7"
   baseline and tonight's config differ (the file sits at
   0.85), and until tonight nobody had read LM Studio's
   effective n_gpu_layers out of its log. Comparisons
   against "LM Studio" without the log line are comparisons
   against an unknown split.

What survives from Arm 2: the within-engine placement
result (Arm B split 46.50 vs bridge 41.45, same engine,
same client measurement, both standalone) is untouched by
this finding. What does not survive: any claim that
LM Studio itself costs ~11 tok/s. Retire it.

## Caveats

- Flash attention, KV type, batch/ubatch and mmap could
  not be matched knob-for-knob because LM Studio does not
  expose them; the standalone used the same build's
  defaults. Any residual effect from those knobs is
  bounded by the matched result (<= ~1 tok/s on pass 1).
- VRAM for the Step 1 configs was metered in a follow-up
  run (`20261128-223553-settings-diff-vram`, Windows GPU
  counters, MATCH42 standalone): idle baseline dedicated
  1,340 MB / shared 75 MB; with MATCH42 loaded and after a
  short generation, **dedicated 15,838 MB / shared
  2,671 MB** -- the 16 GB card is essentially full at
  ngl 42, which is what 0.85 of this file means in
  practice. Counters returned to baseline after the tree
  was killed.
- Story token counts differ slightly by serving path
  (283 LM Studio, 278-295 standalone) -- same early-stop
  behavior noted in Arm 2; it does not drive the means.

## Housekeeping

- LM Studio was verified empty before the LM load, and
  restarted (kill tree + `--run-as-service`) to unload
  before the standalone runs; verified empty again after.
- The concrete config was read, never modified. The Q4_K_M
  was never fully offloaded (max ngl 42 of 49).
- All standalone server trees killed; final state: Joe
  Link idle, LM Studio running empty, RAM free 24.7 GB.
- Jobs: `20261128-222621-settings-diff-lm`,
  `20261128-222912-settings-diff-logdump`,
  `20261128-222957-settings-diff-logdump2`,
  `20261128-223038-settings-diff-lmgrep`,
  `20261128-223133-settings-diff-standalone`
  ("failed" labels are the known Joe Link v1.0 meta-save
  bug; all outputs complete).
