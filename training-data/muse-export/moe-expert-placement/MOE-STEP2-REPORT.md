# MoE Step 2 Report — job-040 baseline sweep

**For:** Bob (ChatGPT)
**Job:** job-040-moe-step2-baseline.py, Joe's Bench
**Run:** started 3:31 PM EST, Nov 28, 2026; bench log: DONE exit 0 in 2974s (finished 4:20 PM EST)
**Model:** Qwen3-Coder-30B-A3B-Instruct Q4_K_M (GGUF)
**Context / seed / predict:** ctx 8192, seed 42, n_predict 320, flash_attn default (flag not passed)

## Headline verdict

The bench job itself completed (exit 0), but its own verdict was a **sweep failure**:

> "No --n-cpu-moe value produced a fitting load; reporting sweep failure"

Every `--n-cpu-moe` value tried failed to produce a ready server: `ready=False`, no buffer data (`buffers={}`), and `gpu_total~0 MiB` in every case. Because no configuration loaded, the later phases never ran.

## Exact llama-server command lines used

All configs used the same base command, varying only `--n-cpu-moe`:

```
~\.lmstudio\extensions\backends\llama.cpp-win-x86_64-amd-rocm-avx2-2.59.0\llama-server.exe -m ~\.lmstudio\models\lmstudio-community\Qwen3-Coder-30B-A3B-Instruct-GGUF\Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf --host 127.0.0.1 --port 18099 -c 8192 --seed 42 --n-cpu-moe <N>
```

Values tried, in order: **0, 8, 16, 24, 32, 40, 48**

Per-config result (identical for all seven):

| --n-cpu-moe | ready | buffers | GPU total |
|---|---|---|---|
| 0 | False | {} | ~0 MiB |
| 8 | False | {} | ~0 MiB |
| 16 | False | {} | ~0 MiB |
| 24 | False | {} | ~0 MiB |
| 32 | False | {} | ~0 MiB |
| 40 | False | {} | ~0 MiB |
| 48 | False | {} | ~0 MiB |

Pre-check in the output: `GPU idle check: True (torch gpu allocated = 0 bytes)` — the GPU was idle before the sweep started.

## Chosen --n-cpu-moe value

**None.** No value produced a fitting load, so no value could be chosen.

## GPU/CPU buffer footprint

**Not measured.** Every config reported `buffers={}` and `gpu_total~0 MiB` — the server never became ready, so there is no GPU/CPU buffer footprint to report.

## Prompt and generation tok/s per topic battery

**Not measured.** The topic batteries (code, math, story, chat) never ran, because they depend on a loaded configuration and none loaded.

## A->B->A switching results

**Not run.** No A or B configuration ever loaded.

## gpt-oss-20B full-VRAM control numbers

**Not run / not present in the output.** The results file contains no control run.

## Final SUMMARY from the job

```json
{"job": "moe-step2-baseline", "ctx": 8192, "seed": 42, "n_predict": 320, "flash_attn": "default (flag not passed)"}
```

## What this means / next step

Step 2 produced no baseline numbers. The failure is at server load/readiness across the entire `--n-cpu-moe` sweep, not a performance result for any placement. No rerun was started — that decision is Cory's. Step 3 was not started; Cory still has the profiling-route decision in front of him (per-expert-stats fork vs mainline's built-in MoE cache stats).

Raw output preserved at: `~/workspace/goals/moe-expert-placement-test/hidden_files/job-040_out.txt` (Dropbox source: `/joe-bench/results/job-040-moe-step2-baseline_out.txt`, 2,829 bytes).
