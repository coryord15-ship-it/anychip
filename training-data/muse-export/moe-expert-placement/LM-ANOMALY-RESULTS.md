# LM Studio Hosting Anomaly — Isolation Results

**Date:** Nov 29, 2026, ~2:04–2:27 AM EST (overnight chain)
**Order (Cory):** keep going down the chains — isolate
why LM Studio's hosting prefills the Q3 at ~400 tok/s
when the same vendor engine standalone does ~3,992.
**Subject:** UD-Q3_K_XL (`Qwen3-Coder-30B-A3B-Instruct-
UD-Q3_K_XL.gguf`) in LM Studio 0.4.28, ROCm backend
2.83.0 (commit 33aeb17), RX 9070 XT.
**Method:** clean-machine gate before every arm (LM
Studio empty, RAM free > 8 GB, GPU shared <= 400 MB
and dedicated <= 2,500 MB pre-load; idle baselines
tonight 1,062 MB dedicated / 81 MB shared). All
timings are server-reported (llama.cpp log timing
lines for hosted runs, response `timings` block for
standalone). Scored prompt throughout: the
steam-engine passage x55 — 3,652 engine tokens
(3,655 by API count) — plus the standard battery
code prompt (300 tokens, temp 0) where noted.
**Machine-state discards: none.**

## Verdict — MECHANISM IDENTIFIED

**LM Studio spawns its ROCm llama-server with
`--flash-attn off`.** That one default is the
anomaly. With flash attention off, the HIP backend's
prefill attention path collapses: hosted prefill
measures **~410 tok/s** where the identical engine,
identical model, identical context — spawned by LM
Studio with the single config field
`llm.load.llama.flashAttention: true` added — runs
**3,310–3,343 tok/s**, and the standalone server
(`-fa 1`) runs **3,627** fresh tonight (3,991.9 on
record). Flipping that one field, with every other
spawned flag left exactly as LM Studio writes it,
recovers ~8x of prefill. The hosting layer itself is
exonerated: LM Studio's **Vulkan** spawn of the same
model carries `--flash-attn on` by default and
prefills at 2,116 hosted — the off default attaches
to LM Studio's **ROCm backend spawn**, not to
hosting as such.

The ~2.8 GB of GPU shared-memory residency in the
hosted loaded state is real but secondary: ~1.1 GB
of it is a fellow-traveller of the FA-off path, and
most of the rest is the f16 KV cache at ctx 16384
not fitting in dedicated memory beside the 13.8 GB
of weights (it shrinks to 779 MB at ctx 8192, and
the Vulkan spawn — same f16 KV, same ctx — holds it
in dedicated at 626 MB shared). Residency tracks
the decode-at-depth penalty; it does not explain
prefill, which moved only when FA moved.

**The fix exists and is one field** (measured, not
applied — see Housekeeping):
`llm.load.llama.flashAttention: true` in the Q3's
concrete config. Expected effect, from tonight's
arms: hosted prefill ~410 → ~3,300 tok/s; hosted
battery decode 111.6 → 130.6 tok/s (standalone:
~142–143); hosted shared residency 2,859 → 1,731 MB.

---

## Task 1 — fresh matched pair (config as found)

Hosted arm uses the Batch 1 concrete config exactly
as found (ctx 16384, threads 12, offloadRatio 1.0,
1 session, no keep-in-memory). Standalone arm is
the proven vendor-server route (`-c 16384 -t 12
-np 1 -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0`).

| Measure | Hosted (LM Studio) | Standalone |
|---|---|---|
| Prefill, 3,652 tok | **419.66 tok/s** (8,702 ms) | **3,627.13 tok/s** (1,008 ms) |
| Decode right after, 58 tok | **44.08 tok/s** | **125.12 tok/s** |
| GPU loaded-idle (ded / shared MB) | 14,488 / **2,859** | 15,264 / **192** |
| GPU peak during run (ded / shared MB) | 14,997 / 2,864 | 15,426 / 194 |
| RAM free, loaded (GB) | 4.2 | 7.4 |

Batch 1's hosted readings (403.29 control / 412.94
env-var arm) and tonight's isolate baseline (409.80)
form one cluster: **hosted prefill as found is
403–420 tok/s across four independent loads.**
Hosted decode is now measured for the first time:
44.08 tok/s in the wake of the deep prefill, and
111.60 tok/s on the shallow battery prompt (final
job, below) — the anomaly taxes decode too, by
~1.3x shallow and ~2.8x in the post-prefill sample.

## The forensic core — LM Studio's spawn line

Process forensics during the hosted load: LM Studio
spawns the backend's `llama-server.exe` as a child
(random port, per-launch API key). Its full command
line, captured verbatim:

```
llama-server.exe --model <Q3.gguf> --host 127.0.0.1
--port <random> --api-key <...> --verbosity 3
--no-webui --jinja --chat-template-file <...>
--lazy-mode auto --ctx-size 16384
--n-gpu-layers 999999 --n-cpu-moe 0 --main-gpu 0
--tensor-split 0 --split-mode layer
--ctx-checkpoints 32 --batch-size 2048
--ubatch-size 512 --threads 12 --parallel 1
--cache-type-k f16 --cache-type-v f16
--flash-attn off --kv-offload --kv-unified
--load-mode mmap
```

Against the standalone invocation, the material
differences are exactly three: **`--flash-attn
off`** (standalone: on), **KV f16/f16** (standalone:
q8_0/q8_0), and LM-only extras (`--kv-unified`,
`--ctx-checkpoints 32`, `--lazy-mode auto`).
Batch size (2048), ubatch (512), threads (12),
context (16384) and mmap loading are identical.
Every isolation arm below keeps the LM-only extras
in place — they are exonerated by the FA flip
recovering speed with them present.

## Task 2 — isolation arms (one variable at a time)

All arms: config edited → LM Studio killed and
relaunched → gate → JIT load → same prompts.
Prefill/decode from the server log; decode@depth is
the 54–66-token generation immediately after the
3,652-token prefill (short sample, read as such);
battery decode is the 300-token code prompt at
shallow depth — the metric comparable to the
standalone battery's 141.96–143.89.

| Arm | Change vs as-found | Prefill | Decode @depth | Battery decode | Loaded-idle ded / shared (MB) |
|---|---|---|---|---|---|
| Baseline (x3 loads) | — | 409.80 / 419.66 | 43.24 / 44.08 | **111.60** | 14,488 / 2,859 |
| A1 | `offloadKVCacheToGpu=true` | 413.09 | 43.53 | — | 14,488 / 2,859 |
| A2 / C1 | `flashAttention=true` | **3,310.47 / 3,342.62** | 68.48 / 67.90 | **130.64** | 14,606 / 1,731 |
| A3 | ctx 8192 (FA still off) | 415.09 | 69.92 | — | 15,253 / 779 |
| A4 | threads field removed | 417.34 | 43.68 | — | 14,488 / 2,859 |
| C2 | A2 + `k/vCacheQuantization=q8_0` | fields **not honored** | — | — | = C1 |

Per-knob verdicts:

- **Flash attention — THE mechanism.** The config
  field `llm.load.llama.flashAttention` is real and
  honored: setting it true changed the spawn line
  to `--flash-attn on` (verified in both A2 and C1
  command lines) and prefill jumped ~410 → ~3,310
  and ~3,343 in two independent arms. Nothing else
  moved prefill by more than noise (±2.4%).
- **KV offload — already on; the field is a no-op
  here.** The spawn line already carries
  `--kv-offload`; adding `offloadKVCacheToGpu=true`
  changed no flag, no memory figure, no speed. The
  shared residency is **not** a CPU-resident KV
  cache in the `--no-kv-offload` sense.
- **KV cache type — not exposed via concrete
  config.** `llm.load.llama.kCacheQuantization` /
  `vCacheQuantization` set to `"q8_0"` left the
  spawn line at `--cache-type-k f16 --cache-type-v
  f16` and memory identical to C1. Under those key
  names the knob does not exist; hosted runs f16 KV
  regardless. (One principled key pair tested and
  verified negative in the spawn line — not a
  shotgun search.)
- **Context length — moves residency and
  decode@depth, not prefill.** At ctx 8192 with FA
  still off: prefill unchanged (415.09), shared
  residency fell 2,859 → 779 MB, dedicated rose
  14,488 → 15,253 MB, and decode@depth rose
  43.68 → 69.92. The ctx-proportional share of the
  shared residency is the f16-KV-era buffer set
  spilling out of a nearly-full 16 GB card.
- **Threads — honored but inert.** With the config
  field, the spawn passes `--threads 12`; without
  it, LM Studio's own default `--threads 9` (the
  threadpool init line agrees). Speeds identical
  within noise (417.34 / 43.68 vs baseline).
- **mmap — not a variable.** The spawn uses
  `--load-mode mmap`; the standalone default is
  also mmap; no concrete-config field for it was
  found, and the FA flip recovered ~8x with mmap
  untouched, so it cannot be carrying the gap.

Decode, stated carefully: the catastrophic number
is prefill (8.6–8.8x). Decode as found is 111.60 on
the battery vs standalone ~142–143 (1.28x), and
43–44 in the short post-prefill sample vs
standalone 125.12 (2.8x). FA-on closes the battery
gap to 130.64 (~92% of the standalone mean) and
the post-prefill sample to ~68. The residual
decode delta rides with the f16 KV and its shared
residency (A3 reached the same ~70 at depth by
shrinking residency alone); no second mechanism is
needed to explain the table, and none is claimed.

## Task 3 — hosted on LM Studio's Vulkan runtime

LM Studio offers a Vulkan GGUF engine (selected via
`lms runtime select`; ROCm 2.83.0 selection recorded
first and restored after — verified by `runtime ls`).
One wrinkle, reported plainly: the select named
`...vulkan-avx2@2.73.0`, but the process that served
ran from the `llama.cpp-win-x86_64-vulkan-avx2-
2.83.0` folder — LM Studio resolved the family to
its newest installed version at spawn.

The Vulkan spawn line is identical to the ROCm one
flag-for-flag **except `--flash-attn on`**. Config
as found, ctx 16384:

| Measure | Hosted Vulkan | Hosted ROCm (as found) |
|---|---|---|
| Prefill, 3,652 tok | **2,116.03 tok/s** | ~410 |
| Decode @depth, 66 tok | 122.78 | ~44 |
| Battery decode, 300 tok | **187.22 tok/s** | 111.60 |
| GPU loaded-idle (ded / shared MB) | 15,325 / **626** | 14,488 / **2,859** |

This separates the layers cleanly: **the penalty
lives in LM Studio's ROCm spawn defaults, not in
LM Studio hosting.** Hosted Vulkan out-decodes even
the standalone ROCm server (187.22 vs ~143 battery)
— consistent with the matched test's Vulkan >
ROCm decode result — while its prefill (2,116)
trails ROCm-with-FA-on (3,310–3,343 hosted /
3,627 standalone), consistent with tonight's
standing pattern that ROCm prefills faster once FA
works. The Vulkan allocator also keeps the f16 KV
in dedicated memory (626 MB shared) where the ROCm
spawn spills ~1.7–2.9 GB to shared.

## LM Studio version / update check

- **Installed: 0.4.28+2** (FileVersion 0.4.28+2,
  ProductVersion 0.4.28.0), backend llama.cpp
  2.83.0 for both ROCm and Vulkan spawns.
- **An update is available:** lmstudio.ai/download
  offers **0.4.29** (checked Nov 29, 2026). Not
  installed — check only, per orders. Whether
  0.4.29 changes the ROCm FA-off spawn default is
  **unknown** (the 0.4.29 release-notes page did
  not resolve from here); the concrete-config field
  fixes it on 0.4.28 regardless.

## Housekeeping / final state

- **Changes left on the PC: none.** Every arm's
  config edit was temporary; the Q3 concrete config
  was restored from the captured original bytes and
  verified byte-identical twice (isolate + confirm
  jobs) and field-identical in the final job. The
  runtime selection was restored to ROCm 2.83.0 and
  verified selected. The FA fix above is therefore
  a *recommendation for Cory's approval*, not a
  change made under this order.
- Final verification (last job): config fields =
  the Batch 1 original five; LM Studio running,
  **no models loaded**; **no llama-server
  processes**; GPU at idle baseline **1,062 MB
  dedicated / 81 MB shared**; RAM free 19.8 GB.
- Nothing installed, nothing downloaded, vendor
  bin untouched, ROCBLAS_USE_HIPBLASLT not set in
  the final state (LM Studio relaunched normally).
- Jobs: `20261129-020436-lm-anomaly-recon`,
  `20261129-020630-lm-anomaly-pair`,
  `20261129-020948-lm-anomaly-isolate`,
  `20261129-021542-lm-anomaly-confirm`,
  `20261129-022017-lm-anomaly-vulkan`,
  `20261129-022302-lm-anomaly-final`. ("failed"
  labels are the known Joe Link v1.0 meta-save bug;
  all outputs complete and quoted above.)
- Inference flagged as inference: the FA-off
  default was measured on the Q3 only, but it sits
  in the ROCm backend's spawn template, so other
  models Cory hosts on the ROCm backend (the Q4
  included) very likely spawn with it off too.
  Not measured for any other model tonight.
