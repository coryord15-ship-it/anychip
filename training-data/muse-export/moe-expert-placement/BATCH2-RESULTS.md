# Batch 2 -- Bob's RDNA4 List, Items #8, #21, #28

**Date:** Nov 29, 2026, ~1:16-2:01 AM EST
**Order (Cory):** run Batch 2 after Batch 1.
Subject throughout: the UD-Q3_K_XL
(`Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf`,
12.85 GiB, 30.53 B params) from LM Studio's models
folder. Instruments: official Vulkan b12843 at
`D:\YourProject\moe-arm2\vulkan-official\b12843\`
and, for item 8, Lemonade's ROCm build (below).
**Clean-machine gate enforced before every arm**
(LM Studio empty, RAM free > 8 GB, GPU shared
< 400 MB and dedicated < 2,500 MB pre-load; idle
baselines tonight: ~1,062 MB dedicated, ~81 MB
shared). Bench/server-reported timings only.
Noise floors on record (Batch 1): Vulkan bench
+-0.2%, ROCm server +-0.7%.

## Verdicts, one line each

1. **Current ROCm build (#8):** Lemonade b1391
   (ROCm 10.3) closes most of the decode gap --
   tg128 **174.39** vs the LM Studio engine's
   143.72 server figure (+21%) -- and *wins
   prefill outright* (pp4096 **4,548.92** vs
   Vulkan's 4,058.18, +12%), but it still trails
   Vulkan at decode (201.13) and **collapses at
   depth**: tg128 @ d8192 is **67.88** where
   Vulkan holds 166.12. Its package also ships
   the hipBLASLt library tree LM Studio's omits.
2. **n-gram speculative decoding (#21):** whole-
   file rename-and-return rewrites speed up
   **2.15-2.17x** at Cory's actual serving config
   (180 -> ~390 tok/s) and 2.51-2.53x at Bob's
   32K spec, with draft acceptance ~72-74%;
   ordinary chat is flat (0.99-1.00x), exactly
   as predicted. The largest single decode win
   measured on this box.
3. **Decode profile (#28):** at 5,161.8 us/token
   (193.73 tok/s) the token is **77.1% matmul**
   (experts 41.6%, dense 35.5%), 9.7% norms,
   5.8% attention, 3.2% routing/softmax; the ops
   account for 100% of the logged graph time --
   there is no hidden launch-gap bubble. The
   ~319 GB/s effective rate (~59% of the card's
   ~538 GB/s measured streaming, ~50% of the
   640 GB/s spec; corrected Nov 29 per the N1
   raw-log recheck) is lost *inside*
   the many small per-layer ops: the one big
   single dispatch, the LM head, streams at
   **616 GB/s**, ~96% of spec.

---

## Wait-for-idle (precondition)

Batch 2 was gated on the ~180 GB cleanup
(Downloads, Recycle Bin, Firecut renders)
finishing. Read-only probes of C:/D: free space:

| Probe (PC time) | C: free (GB) | D: free (GB) | Note |
|---|---|---|---|
| 01:16 | 44.47 | 610.54 | deletes still running |
| 01:22 | 79.64 | 610.54 | still rising |
| 01:27 | 206.90 | 668.73 | bin/Downloads/Firecut landed |
| 01:30 | 206.40 | 668.73 | |
| 01:35 | 206.398 | 668.728 | stable pair with 01:30 |

The 01:30 and 01:35 readings agree to ~4 MB with
no Joe Link job active, no llama processes, LM
Studio empty, GPU at idle baseline -- idle
condition met. (The cleanup agent's own reported
finals, C: 222.15 / D: 718.04 GB, never matched a
live reading at any probe; the live readings
above are what this batch gated on.)

## Item 1 -- #8: Lemonade ROCm build vs Vulkan b12843

Release resolution via the GitHub API: the
newest `llamacpp-rocm` release carrying the
gfx120X Windows asset and a `checksums.txt` is
**b1391 itself** (tag `b1391`, published
2026-11-28T14:25:14Z) -- the build Bob named,
not superseded at run time.

- Asset: `llama-b1391-windows-rocm-gfx120X-x64.zip`,
  697,732,840 bytes, downloaded to
  `D:\YourProject\moe-arm2\lemonade-b1391\`.
- SHA-256: `5c22df9024efe119c26a4d3ecda26d35ea046cde
  bee71a797cccfb681215abcf` -- **matches**
  `checksums.txt`.
- Build identity (`llama-bench --version`):
  `version: 1.1.0-dev (build 12837, commit
  3cadf644b)`, Clang 24.0.0; device line:
  `ROCm0: AMD Radeon RX 9070 XT (16304 MiB)`,
  gfx1201.
- **hipBLASLt check:** the extracted tree
  **contains** `hipblaslt\library\gfx1201\` with
  its TensileLibrary files (782 files in the
  tree carry TensileLibrary names, incl.
  `hipblasltExtOpLibrary_gfx1201.dat.zlib`).
  The library tree whose absence in LM Studio's
  package caused the "Cannot read
  TensileLibrary_lazy_gfx1201.dat" error exists
  in a current ROCm 10.3 build -- the omission
  is LM Studio packaging, not a ROCm limitation.

Protocol (identical both sides, alternating
fresh processes, Lemonade first in each pair):
`llama-bench -m <Q3> -ngl 99 -fa 1 -ctk q8_0
-ctv q8_0 -p 512,4096 -n 128 -d 0,8192 -r 5`.
Gate before the arm: PASS (LM empty, RAM free
19.1 GB, GPU 1,062/81 MB). Every process rc=0,
GPU back at idle after each, **zero discards**.

| Test | Lemonade b1391 (ROCm) | Vulkan b12843 | Pairs (L / V) |
|---|---|---|---|
| pp512 | **4,899.43** | 4,543.24 | 4898/4548, 4888/4542, 4912/4541 |
| pp4096 | **4,548.92** | 4,058.18 | 4551/4060, 4548/4057, 4548/4058 |
| tg128 | 174.39 | **201.13** | 174.3/201.2, 174.3/201.1, 174.6/201.1 |
| tg128 @ d8192 | 67.88 | **166.12** | 68.1/166.2, 68.1/166.1, 67.5/166.0 |

Against the standing baselines:

- **Decode, empty context:** 174.39 is +21.3%
  over the LM Studio vendor server's matched
  143.72 -- a current ROCm build recovers most
  of the old engine's decode deficit. It remains
  13.3% behind the Vulkan bench (201.13), a gap
  ~65x the +-0.2% noise floor: real.
- **Prefill:** the ROCm build *wins* -- pp4096
  +12.1%, pp512 +7.8% over the same-session
  Vulkan bench. (Tonight's b12843 pp4096,
  4,058.18, is itself far above the 2,830.81
  recorded earlier with the fork bench build;
  the same-session alternating comparison is
  the valid one.)
- **Depth:** at 8,192 tokens of context the
  ROCm build falls to 67.88 -- a 61% drop from
  its own empty-context rate -- where Vulkan
  gives up only 17% (166.12). Whatever serves
  long contexts on ROCm in this build pays for
  it in decode. (The LM Studio vendor server
  was never depth-tested in this bench
  protocol, so no claim is made about the old
  engine at depth.)

**Verdict:** a current ROCm build gets *close*
-- within 13% at decode, ahead at prefill -- but
it does not catch Vulkan for serving this
model, and its at-depth decode collapse makes
it the wrong choice for long-context work today.

## Item 2 -- #21: `--spec-type ngram-mod` for rewrites

Setup: b12843 `llama-server`, Q3 full GPU
(`-ngl 99 -fa 1 --jinja -t 12 -np 1`), fresh
server per arm, gate PASS before each start.
Workload: three constructed Python files,
server-tokenized at exactly **1,597 tokens**
each; prompts ask to rename a function family
and return the whole file (temp 0, max_tokens
2600). Control: one ordinary chat prompt
("Explain what a hash map is in two
sentences.", max_tokens 300). Timings from
each response's `timings` block; acceptance
from the server log's `draft acceptance`
lines (the response timings carry the same
`draft_n` / `draft_n_accepted` counts).

### Run 1 -- Bob's spec exactly: `-c 32768`, default (f16) KV

| Task | Base (tok/s) | ngram-mod (tok/s) | Speedup |
|---|---|---|---|
| process_batch -> run_batch | 119.38 | 302.45 | 2.53x |
| compute_totals -> aggregate_totals | 119.20 | 300.42 | 2.52x |
| render_report -> build_report | 119.35 | 299.31 | 2.51x |
| Control (chat) | 192.82 | 193.20 | 1.00x |

Draft acceptance (server log): **0.74479**
(1144/1536), **0.72062** (1153/1600),
**0.71688** (1147/1600); mean drafted length
~47-49 tokens.

Flag on this run: with f16 KV at 32K context,
both arms parked ~2.2-2.5 GB in GPU shared
memory -- the config does not fit beside a
12.85 GiB model on this card. The handicap is
identical in both arms, so the *ratio* is
measured cleanly, but the absolute base
(119 tok/s) is the degraded state, not Cory's
serving rate. Hence the rerun:

### Run 2 -- Cory's serving config: `-c 16384`, q8_0 KV

| Task | Base (tok/s) | ngram-mod (tok/s) | Speedup |
|---|---|---|---|
| process_batch -> run_batch | 180.47 | 391.60 | 2.17x |
| compute_totals -> aggregate_totals | 180.68 | 388.88 | 2.15x |
| render_report -> build_report | 180.66 | 388.22 | 2.15x |
| Control (chat) | 189.10 | 187.34 | 0.99x |

No shared-memory trip in either arm. Draft
acceptance is **identical to run 1 to the
token** (1144/1536, 1153/1600, 1147/1600) --
same drafts, same accepted tokens at temp 0;
the speculative path reproduces the base
model's output, only faster.

**Verdict:** on this box, n-gram speculation
turns whole-file rewrites from ~180 into
**~390 tok/s (2.15x)** at the configuration
Cory actually runs, and ~300 tok/s (2.5x) at
Bob's 32K spec. Ordinary chat gains nothing
(0.99-1.00x), as Bob's source predicted. The
factor is below the 4.3-6.6x Bob cited (RTX
5060 Ti, IQ3_M file) -- acceptance here is
~72-74% -- but it is still the largest single
decode win measured on this machine, and it
costs no VRAM and no output change.

## Item 3 -- #28: where the other half of decode goes

Method: `GGML_VK_PERF_LOGGER=1`, b12843
`llama-cli -m <Q3> -ngl 99 -fa 1 -t 12
-p "write a quicksort in C" -n 64`, gate PASS
before the run. Raw log (1,746 lines) saved at
`D:\YourProject\moe-arm2\vk_perf.txt`.

Log structure (measured, not assumed): 65
"Vulkan Timings" blocks. Blocks 0-1 are
prompt eval (27 op lines each; block 0 totals
1,312,400 us and contains first-use shader
compilation; block 1 totals 659,256 us).
Blocks 2-64 are **63 steady-state single-token
decode graphs** (23 op lines each, flash-attn
q n=1), block totals 5,115-5,192 us. The map
below aggregates the 63 decode blocks only.
(llama-cli's own "Generation: 74.6 t/s" UI
counter averages the ~2 s of prompt blocks
into the run and is not a decode rate.)

**Decode: 5,161.8 us/token -> 193.73 tok/s**
(context ~85 tokens deep; the un-logged bench
at depth 0 is 4,984 us/token). In every block,
the sum of op totals equals the block's
"Total time" (residual 0.13 us/token): the
logger's Total *is* its op sum, so inter-op
gaps are not separately visible in this
accounting -- and since the un-logged wall
rate is *faster* than the logged op sum, there
is no hidden wall-clock bubble outside the
ops. The missing bandwidth is inside the op
durations themselves.

Effective rate check: 1.645 GB of active
weights per token (exact census bytes; N1
recheck) / 5,161.8 us = **~319 GB/s**, ~59% of
the ~538 GB/s streaming rate measured on this
card, ~50% of the 640 GB/s spec (Bob's estimate
was ~300 GB/s, 56% -- confirmed). (First draft
said ~1.5 GB / ~291 GB/s from rounded bytes.)

### Top ops (per token, decode blocks)

| us/tok | Share | Op |
|---|---|---|
| 1,282.1 | 24.8% | MUL_MAT_ID_VEC q3_K m=768 n=8 k=2048 (expert gate/up) |
| 686.8 | 13.3% | MUL_MAT_ID_MUL MUL_MAT_ID_VEC q3_K m=2048 n=8 k=768 (expert down-proj) |
| 446.3 | 8.6% | MUL_MAT_VEC q4_K m=4096 n=1 k=2048 (dense) |
| 414.5 | 8.0% | MUL_MAT_VEC q6_K m=151936 n=1 k=2048 (LM head) |
| 366.4 | 7.1% | MUL_MAT_ADD MUL_MAT_VEC q4_K m=2048 n=1 k=4096 (dense) |
| 299.5 | 5.8% | FLASH_ATTN_EXT (q n=1) |
| 281.1 | 5.4% | RMS_NORM_MUL RMS_NORM(2048,1,1,1) |
| 178.3 | 3.5% | MUL_MAT_ID_MUL MUL_MAT_ID_VEC q4_K m=2048 n=8 k=768 |
| 168.2 | 3.3% | MUL_MAT_VEC f32 m=128 n=1 k=2048 (router) |
| 167.5 | 3.2% | TOPK_MOE_EARLY_SOFTMAX_NORM SOFT_MAX (routing) |
| 161.9 | 3.1% | MUL_MAT_VEC q4_K m=512 n=1 k=2048 (dense) |
| 134.2 | 2.6% | MUL_MAT_ADD MUL_MAT_VEC q6_K m=2048 n=1 k=4096 |
| 119.5 | 2.3% | RMS_NORM_MUL_ROPE_VIEW_SET_ROWS |
| 115.3 | 2.2% | MULTI_ADD ADD |
| 99.4 | 1.9% | RMS_NORM_MUL_ROPE |

(Labels corrected Nov 29 per the N1 raw-log
recheck: by the shape rule -- down-projection
k=768, gate/up k=2048 -- the first two rows'
parenthetical labels were swapped in the first
draft. The us/token values themselves all match
the raw aggregates.)

### Families (per token, decode blocks)

| us/tok | Share | Family |
|---|---|---|
| 2,147.2 | 41.6% | expert matmuls (MUL_MAT_ID*) |
| 1,830.4 | 35.5% | dense matmuls (MUL_MAT*) |
| 500.0 | 9.7% | norms (RMS_NORM*) |
| 299.5 | 5.8% | attention (FLASH_ATTN_EXT) |
| 167.5 | 3.2% | routing/softmax (TOPK/SOFT_MAX) |
| 158.6 | 3.1% | elementwise/other (ADD/GLU) |
| 58.6 | 1.1% | rows/plumbing (GET/SET_ROWS) |
| ~0 | ~0% | unaccounted |

### Reading the map

- **Matmuls are 77.1% of the token.** The
  expert matvecs alone are 41.6%, led by the
  q3_K gate/up at 24.8% of the whole token;
  the down-projection (k=768) totals 865.1 us
  (16.8%: q3_K 686.8 + q4_K 178.3), and the
  q3_K down-projection is the slowest expert
  op per byte (283 GB/s, N1 recheck). If
  anything is ever fused or re-kernelled for
  an upstream win, it is there -- not in
  routing. (Labels corrected Nov 29 per N1:
  the first draft had down and gate/up
  swapped.)
- **Routing/softmax is only 3.2%.** The
  "fusable small ops" hypothesis from Bob's
  item does not survive measurement for the
  router itself. The bigger small-op tax is
  **norms at 9.7%** (~500 us/token across
  RMS_NORM variants) -- many tiny dispatches,
  each reading a 2048-wide vector.
- **The LM head is innocent.** It is the one
  op whose byte count is unambiguous in the
  log: 151,936 x 2,048 Q6_K = 0.255 GB read in
  414.5 us = **616 GB/s**, ~96% of the card's
  640 GB/s spec rate (exact Q6_K block bytes;
  the first draft's 619 came from the nominal
  bits/element -- N1 recheck). A single large
  dispatch streams at full speed.
- **So the other half goes to dispatch
  granularity.** A token is **821 dispatches**
  (sum of the logger's count column across
  the 23 op lines in each decode block;
  corrected Nov 29 per the N1 recheck -- the
  first draft's "48 layers x ~23 dispatches"
  mistook the 23 op *lines* for a per-layer
  dispatch count); the per-layer expert and
  dense matvecs each read only a few MB per
  dispatch and run at a fraction of the
  streaming rate the head achieves. The time
  is inside real kernels doing real reads --
  just at small-op efficiency. (Per-op GB/s
  beyond the head is not claimed: the UD file
  mixes quants per layer, so exact byte
  counts per aggregated line can't be derived
  from the log alone.)
- Attention at this depth is 5.8% -- a
  shallow-context figure only; Batch 1 and
  item 1 above both show depth is where
  attention-side costs grow teeth.

**Verdict:** decode's missing half is not
launch gaps and not routing -- it is the
small-dispatch inefficiency of the matmul
stack itself, 77% of the token, with the
expert matvecs the single biggest block at
41.6%.

## Gate log (summary)

| Arm | Gate result |
|---|---|
| Idle precondition | two stable free-space readings 5 min apart; no jobs, no llama procs |
| #8 Lemonade bench | PASS (LM none, RAM 19.1, GPU 1,062/81) |
| #21 run 1, both arms | PASS x2 before each fresh server |
| #21 run 2, both arms | PASS x2 |
| #28 profile | PASS (LM none, RAM 20.0, GPU 1,062/81) |
| Final check | no llama procs; LM up, empty; GPU 1,062/81 |

Machine-state discards: none. Tooling
discards, all rerun clean: item 2 run 1's
absolute rates (arm-identical f16-KV spill --
reported as ratio, superseded for absolutes
by run 2); item 3's first two aggregations
(all-blocks and head-n selection -- both
contaminated by the prompt blocks; superseded
by the block-structure parse above); one
parse job that returned empty output and one
perf submission that died on a non-ASCII
character in its own source (the micro sign
in a regex) -- both fixed and rerun.

## Housekeeping / final state

- LM Studio was never loaded or reconfigured
  in this batch; final check confirms it
  running with **no models loaded** and the
  Batch 1 Q3 concrete config still in place.
- No llama-server/llama-cli processes remain;
  GPU back at idle baseline (**1,062 MB
  dedicated / 81 MB shared**), RAM free
  19.9 GB.
- Left on disk, deliberately: the Lemonade
  build at `D:\YourProject\moe-arm2\
  lemonade-b1391\` (zip + checksums.txt +
  extracted `build\`), and the raw perf log
  at `D:\YourProject\moe-arm2\vk_perf.txt`.
- Jobs: `20261129-011623-batch2-idleprobe1`,
  `...-012210-batch2-idleprobe2`,
  `...-012701-batch2-idleprobe3`,
  `...-013006-batch2-idleprobe4`,
  `...-013515-batch2-idleprobe6`,
  `...-013618-batch2-lemonade`,
  `...-014222-batch2-ngram`,
  `...-014522-batch2-ngram2`,
  `...-014725-batch2-perf` (syntax error,
  superseded), `...-014936-batch2-perf2`,
  `...-015149-batch2-perf-recon`,
  `...-015258-batch2-perf-parse` (empty
  output, superseded), `...-015511-batch2-
  perf-parse2`, `...-015645-batch2-perf-parse3`,
  `...-015807-batch2-perf-blocks`,
  `...-015929-batch2-perf-parse4`,
  `...-020058-batch2-finalcheck`.
  ("failed" labels are the known Joe Link
  v1.0 meta-save bug unless noted; outputs
  complete.)
