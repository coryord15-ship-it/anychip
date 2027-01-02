# N8 — LM Studio Runtime Fair Fight (Vulkan vs ROCm, FA on both)

**Date:** Nov 29, 2026, ~1:00–1:04 PM EST (N-queue link N8,
Bob's order)
**Question (Bob, review #14 §5 N8):** the overnight anomaly
test hosted the Q3 on LM Studio's Vulkan runtime with FA on
against ROCm with FA **off** — not a fair fight. Now that FA
is on in the Q3's concrete config, re-run the pair hosted,
same session: LM Studio's Vulkan runtime vs its ROCm
runtime, FA on both.
**Subject:** UD-Q3_K_XL (`Qwen3-Coder-30B-A3B-Instruct-
UD-Q3_K_XL.gguf`) in LM Studio **0.4.28** (the 0.4.29 update
is NOT installed — Cory has not approved it), RX 9070 XT.
**Method:** runtime switch mirrored exactly from the
overnight anomaly Task 3 job (`lms runtime select`, kill LM
Studio, relaunch `--run-as-service`, JIT chat load via port
1298). Battery mirrors VULKAN-VS-ROCM-MATCHED-RESULTS.md /
ext-e5 phase A1: one unscored warmup (code prompt), then two
passes of code/math/story/chat, temp 0, 300 max tokens,
plus the 3,652-token steam passage per arm for prefill.
Timings are server-reported: LM Studio's API returned empty
`timings` blocks, so all figures come from the backend
server log's prompt-eval / eval lines (the same source the
anomaly work used), captured as per-request log deltas.
Clean-machine gate before each arm (LM Studio empty, RAM
free > 8 GB, GPU shared <= 400 MB, dedicated <= 2,500 MB).
**Machine-state discards: none.**
**Job:** `20261129-130049-n8-lms-runtime` (state "done",
exit 0, "N8-LMS-RUNTIME DONE").

## Verdict

**The trade-off survives the fair fight, unchanged in
shape.** With flash attention on on both sides, LM Studio's
Vulkan runtime still **decodes ~30% faster** (186.77 vs
143.19 tok/s battery grand mean) and its ROCm runtime still
**prefills ~1.9x faster** (3,998.59 vs 2,129.79 tok/s on the
3,652-token prompt). What FA changed is the ROCm side's
catastrophes, not the ordering: hosted ROCm prefill went
from ~410 (FA off) to ~3,999, its post-prefill decode from
~44 to 129.58, and its loaded shared-GPU residency from
2,859 MB to 198 MB — and its shallow battery decode
(143.19) now matches the standalone vendor server's
matched-test 143.72 almost exactly. Hosted Vulkan
replicates its overnight self (186.77 vs 187.22) and sits
~4% under the standalone official b12843 server (194.44).

| Measure (hosted, FA on both) | Vulkan runtime | ROCm runtime |
|---|---|---|
| Battery decode, grand mean | **186.77 tok/s** | **143.19 tok/s** |
| Prefill, 3,652 tok | 2,129.79 tok/s | **3,998.59 tok/s** |
| Decode right after prefill | 163.17 (66 tok) | 129.58 (54 tok) |
| GPU loaded-idle (ded / shared MB) | 15,398 / 116 | 15,703 / 198 |
| GPU peak during arm (ded / shared MB) | 15,446 / 120 | 15,719 / 202 |
| Spawn flash-attn flag | `--flash-attn on` | `--flash-attn on` |

## Battery detail (decode, server-reported tok/s)

### Vulkan runtime (backend package vulkan-avx2 2.73.0)

| Pass | code | math | story | chat | Mean |
|---|---|---|---|---|---|
| warmup | 187.86 | — | — | — | — |
| 1 | 186.37 | 186.17 | 187.35 | 187.33 | **186.81** |
| 2 | 187.65 | 187.78 | 185.85 | 185.67 | **186.74** |

**Grand mean: 186.77 tok/s** (300 tokens per generation).

### ROCm runtime (backend package amd-rocm-avx2 2.83.0)

| Pass | code | math | story | chat | Mean |
|---|---|---|---|---|---|
| warmup | 143.33 | — | — | — | — |
| 1 | 143.36 | 143.28 | 142.61 | 143.10 | **143.09** |
| 2 | 142.92 | 143.80 | 143.22 | 143.19 | **143.28** |

**Grand mean: 143.19 tok/s** (300 tokens per generation).

Both arms are tight (per-prompt spread under 2 tok/s on
each side) — these are stable serving rates, not noise.

## Spawn lines (captured verbatim, per-launch fields trimmed)

Vulkan arm:

```
~\.lmstudio\extensions\backends\
llama.cpp-win-x86_64-vulkan-avx2-2.73.0\llama-server.exe
--model <Q3.gguf> --host 127.0.0.1 --port <random>
--api-key <...> --verbosity 3 --no-webui --jinja
--chat-template-file <...> --lazy-mode auto
--ctx-size 16384 --n-gpu-layers 999999 --n-cpu-moe 0
--main-gpu 0 --tensor-split 0 --split-mode layer
--ctx-checkpoints 32 --batch-size 2048 --ubatch-size 512
--threads 12 --parallel 1 --cache-type-k f16
--cache-type-v f16 --flash-attn on --kv-offload
--kv-unified --load-mode mmap
```

ROCm arm: identical flag-for-flag, from
`llama.cpp-win-x86_64-amd-rocm-avx2-2.83.0\llama-server.exe`,
also carrying **`--flash-attn on`** — the concrete-config
field `llm.load.llama.flashAttention: true` doing its work
on the ROCm spawn. The two spawn lines differ only in the
backend folder (and the random port / API key / template
temp path). FA state: **on, both arms — confirmed in the
spawn lines, not inferred.**

## Gates and machine state

| Check | Vulkan arm | ROCm arm |
|---|---|---|
| Gate (pre-load) | PASS — LM empty, RAM 20.2 GB, GPU 624 / 83 MB | PASS — LM empty, RAM 20.3 GB, GPU 624 / 83 MB |
| Loaded-idle | GPU 15,398 / 116 MB; RAM free 7.2 GB | GPU 15,703 / 198 MB; RAM free 7.1 GB |
| Peak during arm | GPU 15,446 / 120 MB; min RAM free 6.8 GB | GPU 15,719 / 202 MB; min RAM free 6.7 GB |
| Discards | none | none |

Notes on state: free RAM sits at ~6.7–7.2 GB while a model
is hosted — that is the hosted server's normal ~13 GB host
footprint, the same flat delta documented in N6 and N7;
the pre-load gates passed at ~20 GB on both arms and GPU
state stayed flat throughout (shared never above 202 MB,
against 2,859 MB in the FA-off era). No degradation
signature on either arm.

## Caveats, stated plainly

- **Backend package versions differ between the arms.**
  The Vulkan select named `...vulkan-avx2@2.73.0` (the
  exact engine string the anomaly job used) and this time
  the spawn actually ran from the **2.73.0** folder; the
  ROCm arm ran **2.83.0**. (Overnight, the anomaly's
  Vulkan spawn had resolved to the 2.83.0 folder instead —
  LM Studio's family resolution is not stable between
  sessions.) So the hosted fight as LM Studio presents it
  today is its 2.73.0 Vulkan package against its 2.83.0
  ROCm package. The decode gap is far larger than any
  plausible patch-version effect and matches the standalone
  matched test's ordering, but the asymmetry is on the
  record.
- **Prompt cache touched one prompt-eval line per arm:**
  pass-1 code shows 1 prompt token processed on both arms
  (the hosted server's ctx-checkpoint cache served the
  warmup's identical prompt). It lands symmetrically and
  does not touch decode, the scored metric; short-prompt
  prompt-eval rates are not reported here for the usual
  reason (fixed overheads dominate them).
- The ROCm battery decode (143.19) vs the anomaly session's
  FA-on single-prompt battery reading (130.64): different
  instruments — that was one 300-token code generation;
  this is the full 4-prompt x 2-pass matched battery, and
  it lands on the standalone matched figure (143.72). The
  post-deep-prefill decode pair also replicates across
  sessions: 129.58 today vs 129.01 in the FA-fix
  verification.

## Restore verification and final state

- After the Vulkan arm: model unloaded (`lms unload --all`,
  verified empty), runtime re-selected to
  `llama.cpp-win-x86_64-amd-rocm-avx2@2.83.0`, LM Studio
  relaunched, and `lms runtime ls` showed the checkmark on
  the ROCm 2.83.0 engine — **before** the ROCm arm ran.
- The ROCm arm's own spawn line then proved the restore in
  the strongest form: the serving process ran from the
  amd-rocm-avx2-2.83.0 backend folder with `--flash-attn
  on`.
- **Final state, verified at job end:** `lms runtime ls`
  shows ROCm 2.83.0 selected; LM Studio running with **no
  models loaded**; no llama-server processes left; GPU back
  at idle baseline (624 MB dedicated / 83 MB shared); RAM
  free 20.3 GB. LM Studio left running empty on the ROCm
  runtime, exactly as found.
- Nothing installed, nothing downloaded, no config files
  edited — the only changes were the runtime selection
  (switched and restored) and two JIT loads (both
  unloaded).
