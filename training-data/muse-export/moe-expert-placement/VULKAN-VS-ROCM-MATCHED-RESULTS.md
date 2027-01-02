# Vulkan vs ROCm -- Matched Serving Test (Bob's follow-up)

**Date:** Nov 28, 2026, ~11:37-11:42 PM EST
**Question (Bob's pushback):** the Q3's 143 (ROCm server,
server-timed battery) vs 200.63 (Vulkan, llama-bench
tg128 into an empty context) were measured with
different tools. Is ROCm actually slower at *serving*,
or was the gap the measuring tool?
**Method:** same file (UD-Q3_K_XL), same flags, same
4-prompt battery, server-reported timings only, both
sides re-run fresh back to back in one session, behind
the new clean-machine gate. Two full battery passes
per side after one unscored warmup generation.
**Job:** `20261128-233740-vulkan-vs-rocm-matched`
(its "failed" label is the known Joe Link v1.0
meta-save bug; the run completed end to end --
"MATCHED TEST DONE" -- and the final state verified
clean).

## Verdict

**The gap is real, not a measuring-tool artifact.**
At matched measurement, the official Vulkan server
decodes the battery at **194.44 tok/s** against the
ROCm vendor server's **143.72 tok/s** -- a 50.7 tok/s
gap, Vulkan ~35% faster. The measuring tool accounts
for only ~6 tok/s of the original 57-point gap
(llama-bench's 200.63 vs the same backend's
server-timed 194.44); the rest is a genuine backend
difference at serving on this card. Bob's suspicion
that the tool inflated the comparison was worth
testing and explains a small slice; it does not
explain the gap.

## The two builds

**ROCm side:** LM Studio's vendor llama-server,
backend package `llama.cpp-win-x86_64-amd-rocm-
avx2-2.83.0`; `version: 1.0.0-dev (build 1, commit
33aeb17)`, Clang 21.0.0 (per the Q3 report). Run
standalone with the vendor bin on PATH -- the proven
route from Arms 2-3. LM Studio itself stayed a
bystander, verified empty before, between, and after.

**Vulkan side:** OFFICIAL ggml-org/llama.cpp release
**b12843** (the newest release carrying a Windows
Vulkan binary; the semver "latest" v1.1.0 ships no
binaries), target commit
`918fe468dbaae80bcdaf975c1b368023f2578ead`.
Asset: `llama-b12843-bin-win-vulkan-x64.zip`,
39,399,534 bytes, sha256
`36c21a6f74695b573a9099cc78073d2b880e01c71faf43414c2bc3c1dea90826`
-- verified against the GitHub API digest after
download. Extracted to
`D:\YourProject\moe-arm2\vulkan-official\b12843\`
(left on disk). Its own `--version`:
`version: 1.1.0-dev (build 12843, commit 918fe468d)`,
built with Clang 22.1.8 for Windows x86_64.
The fork's llama-server was NOT used (documented
pathology on this arch: 8.72 tok/s on this file).

## Command lines (identical but for the binary)

ROCm:
`~\.lmstudio\extensions\backends\llama.cpp-win-x86_64-amd-rocm-avx2-2.83.0\llama-server.exe -m ~\.lmstudio\models\unsloth\Qwen3-Coder-30B-A3B-Instruct-GGUF\Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf --host 127.0.0.1 --port 18099 -c 16384 -t 12 -np 1 -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0`

Vulkan:
`D:\YourProject\moe-arm2\vulkan-official\b12843\llama-server.exe -m ~\.lmstudio\models\unsloth\Qwen3-Coder-30B-A3B-Instruct-GGUF\Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf --host 127.0.0.1 --port 18099 -c 16384 -t 12 -np 1 -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0`

Battery (both sides): code/math/story/chat, temp 0,
300 max tokens, timings from each response's
`timings` block (`predicted_per_second`,
`prompt_per_second`). One unscored warmup (code
prompt) preceded the scored passes on both sides:
ROCm warmup 141.69, Vulkan warmup 166.08.

## Clean-machine gate (first application of the rule)

Thresholds: LM Studio empty; RAM free > 8 GB; GPU
shared < 400 MB and dedicated < 2,500 MB before load
(idle baselines tonight: ~1,060 MB dedicated,
~66 MB shared). Mid-run discard trips: shared
> 1,500 MB or RAM free < 8 GB.

| Check | ROCm side | Vulkan side |
|---|---|---|
| Gate (pre-load) | PASS -- LM empty, RAM 25.5 GB, GPU 1,060 / 66 MB | PASS -- LM empty, RAM 25.6 GB, GPU 1,060 / 66 MB |
| Loaded | GPU 15,279 ded / 180 shared MB; RAM free 12.4 GB | GPU 15,114 ded / 100 shared MB; RAM free 12.5 GB |
| After pass 1 | GPU 15,426 / 185 MB; RAM 12.3 GB | GPU 15,136 / 116 MB; RAM 12.4 GB |
| After pass 2 | GPU 15,426 / 185 MB; RAM 12.3 GB | GPU 15,136 / 116 MB; RAM 12.4 GB |
| Discards | **none** | **none** |

No run was discarded; machine state never degraded
on either side. Both models genuinely resident in
VRAM (shared usage stayed at noise level throughout,
vs 13,538 MB in the distressed run that produced
the fake ~51 "ceiling").

## Numbers -- decode (server-reported tok/s)

### ROCm (vendor server)

| Pass | code | math | story | chat | Mean |
|---|---|---|---|---|---|
| warmup | 141.69 | -- | -- | -- | -- |
| 1 | 144.00 | 143.94 | 144.03 | 143.94 | **143.98** |
| 2 | 141.95 | 143.89 | 143.95 | 144.10 | **143.47** |

**Grand mean decode: 143.72 tok/s** (300 tokens per
generation). Reproduces tonight's earlier clean
baseline (143.13 / 143.89) almost exactly.

### Vulkan (official b12843 server)

| Pass | code | math | story | chat | Mean |
|---|---|---|---|---|---|
| warmup | 166.08 | -- | -- | -- | -- |
| 1 | 194.85 | 194.73 | 194.56 | 194.88 | **194.75** |
| 2 | 192.31 | 194.66 | 194.76 | 194.73 | **194.12** |

**Grand mean decode: 194.44 tok/s.**

### The comparison, three ways

| Pair | Numbers | Gap |
|---|---|---|
| Unmatched (the original claim) | 200.63 bench vs ~143 server | ~57 |
| Tool effect alone (Vulkan bench vs Vulkan server) | 200.63 vs 194.44 | ~6 |
| **Matched (this test)** | **194.44 Vulkan server vs 143.72 ROCm server** | **50.7 (Vulkan +35%)** |

## Prompt-eval (reported, with a noise warning)

Pass means of `prompt_per_second`: ROCm 608.4 /
790.6 (grand 699.5); Vulkan 429.0 / 712.1 (grand
570.6). These prompts are short (~35-60 tokens), so
prompt_per_second is dominated by fixed per-request
overheads and swings wildly per call (50.9 to 906.0
observed). Do not read a prefill winner into this
table. The load-bearing prefill measurement remains
the long-prompt one already on record (ROCm server,
~3,652-token prompt: 3,991.9 tok/s, vs Vulkan bench
pp4096 2,830.81) -- at long prompts the ROCm server
prefilled *faster*; at decode the Vulkan server is
faster. Both statements are now matched-tool within
their own phase.

## What this settles and what it doesn't

- Settled: ROCm serving of this model on this card
  is genuinely slower at decode than Vulkan serving
  -- ~143 vs ~194 under identical measurement. The
  earlier "untestable" framing is retired for the
  backend question (it still holds for the narrower
  hipBLASLt question: whether a generation-matched
  Tensile library would move the ROCm number cannot
  be tested with the files on this machine).
- Not settled: *why* ROCm decode trails -- GEMM
  kernel maturity on gfx1201 is the standing
  candidate (cf. the #16604 mis-pick and PrismML
  issue #49 noted in the rocBLASLt report), but
  nothing in this test isolates the cause.
- Practical: Cory's daily driver can serve the Q3
  at ~143 tok/s today through LM Studio's ROCm
  backend; a Vulkan llama-server (official build,
  now on disk) serves the same file at ~194. The
  choice between them is now a real, measured
  trade-off (LM Studio convenience vs +35% decode),
  not a guess.

## Housekeeping

- LM Studio verified empty before the test, at the
  gate for each side, and at the end; it never
  loaded a model.
- Both server trees killed after their side; final
  check: no llama-server processes, LM Studio
  running empty, RAM free 25.6 GB, GPU back at idle
  baseline (1,060 MB dedicated / 66 MB shared).
- Left on disk, deliberately: the official Vulkan
  build at `D:\YourProject\moe-arm2\vulkan-official\
  b12843\` and its zip beside it.
