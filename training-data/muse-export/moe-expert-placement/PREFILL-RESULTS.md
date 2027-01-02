# MoE Placement Test -- Step 3: Prefill on Both Layouts

**Date:** Nov 28, 2026, ~10:56-11:12 PM EST
**Addition ordered by Cory** during the Step 2 run.
**Question:** decode is only half of real use. How fast
does each layout *read a prompt* (prefill), and does the
split layout's bulk CPU->GPU expert-copy cost -- the one
llama.cpp pays when a large batch makes it copy expert
weights to the GPU -- show up at 4096 tokens?

## Setup

Tool: fork `llama-bench` (build ad46ff9, Vulkan, RX 9070
XT) -- the only bench binary on the PC. Both configs:
`-fa 1 -ctk q8_0 -ctv q8_0 -b 2048`, ubatch swept
`-ub 512,1024,2048`, `-p 512,4096`, `-n 0` (prefill
only), `-r 5`. +- figures are the bench's own spreads.

- **Config A -- Q3_K_XL full GPU:**
  `llama-bench -m <UD-Q3_K_XL.gguf> -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -b 2048 -ub <ub> -p 512,4096 -n 0 -r 5`
- **Config B -- Q4_K_M, Arm B split** (dense on GPU +
  expert stacks of layers 15-47 on GPU, experts of
  layers 0-14 on CPU, ~13.2 GB GPU budget, the Arm 2
  winner):
  `llama-bench -m <Q4_K_M.gguf> -ngl 99 -ot blk\.(0|1|2|3|4|5|6|7|8|9|10|11|12|13|14)\.ffn_(gate|up|down)_exps\.weight=CPU -fa 1 -ctk q8_0 -ctv q8_0 -b 2048 -ub <ub> -p 512,4096 -n 0 -r 5`

GPU memory sampled throughout via Windows counters
(dedicated / shared).

## Config A -- Q3 full GPU (clean rerun)

| ubatch | pp512 (tok/s) | pp4096 (tok/s) |
|---|---|---|
| 512 | 3380.59 +- 14.01 | 2787.71 +- 8.29 |
| 1024 | 3357.21 +- 22.23 | 3215.52 +- 5.77 |
| 2048 | 3363.70 +- 19.31 | 3362.00 +- 2.15 |

Peak dedicated **15,021 MB**; shared stayed <= 92 MB at
ub 512/1024 and peaked 1,303 MB transiently at ub 2048
-- no spill pattern. Cross-check: the ub512 row matches
Step 2's bench of the same file (3452.76 / 2830.81)
within a few percent.

**Discarded first attempt, for the record:** Config A
first ran in the job that also ran Config B, starting
seconds after the ROCm battery job's server was killed.
Its idle baseline read **14,913 MB dedicated** (a
leftover allocation not yet reclaimed), the model spilled
(shared peak 15,607 MB), the ub512 invocation crashed
(rc 0xC0000409 after 227 s), and the surviving rows
(pp4096: 1619.25 / 2165.57) are contamination, not
measurements. The rerun above gated on a verified idle
baseline (1,060 MB) before loading. Only the rerun is
reported.

## Config B -- Q4 Arm B split

| ubatch | pp512 (tok/s) | pp4096 (tok/s) |
|---|---|---|
| 512 | 559.45 +- 97.37 | 653.05 +- 10.22 |
| 1024 | 689.06 +- 329.77 | 1537.48 +- 13.37 |
| 2048 | 753.77 +- 155.63 | 2013.43 +- 96.10 |

Peak dedicated **14,534 MB** (consistent with the
~13.2 GB GPU-resident budget + KV/compute), peak shared
**13,337 MB** -- the expected signature of this layout:
the CPU-resident expert stacks and the mmap'd file are
host memory the GPU maps, not a spill of GPU-resident
data. Config B ran after Config A's processes had all
exited, and its memory signature is self-consistent;
its numbers stand as measured.

## Reading

- **The expert-copy cost is real, and it lives at
  pp4096 exactly as predicted.** At ub512 the split
  prefills a 4096-token prompt at **653 tok/s -- 23% of
  the full-GPU config's 2788**. Each 512-token ubatch
  makes llama.cpp bulk-copy the CPU experts it needs;
  at that batch size the copies, not the math, are the
  bottleneck.
- **Bigger ubatches amortize the copies but never erase
  them.** Split pp4096 climbs 653 -> 1537 -> 2013
  (3.1x) as ub goes 512 -> 1024 -> 2048, because the
  same expert copies serve 4x the tokens. At ub2048 the
  split still reaches only **60%** of full-GPU pp4096
  (2013 vs 3362).
- The full-GPU config also gains from ubatch at 4096
  (2788 -> 3362, +21%) -- ordinary batching efficiency,
  no copies involved. Its pp512 is flat (~3360-3381)
  at every ub, as expected when a 512-token prompt is a
  single ubatch either way.
- The split's pp512 is both slow (559-754, i.e. ~5x
  under full-GPU) and unstable (+- spreads of 97-330
  vs +- 14-22 full-GPU): short prompts on the split are
  copy-bound and jittery. For interactive coding use --
  long prompt, short answer -- this is the split's
  worst case, and it is the common case.
- Prefill completes the Step 2 picture: full-GPU
  residency wins decode by 4.3x over the best split
  (200.63 vs 46.50) and prefill by 1.7-4.3x depending
  on prompt size and ubatch. There is no measured
  regime tonight where the split beats the fitted Q3.

## Housekeeping

- LM Studio verified empty before the runs; all bench
  processes exited cleanly in the reported runs; final
  state: GPU counters at idle baseline (1,060 / 66 MB),
  RAM free 25.8-25.9 GB.
- Jobs: `20261128-224934-q3-prefill` (Config B + the
  discarded Config A attempt),
  `20261128-230217-harvest-greps` (recovered the full
  table from the job's output file),
  `20261128-230639-prefill-a-rerun` (Config A, clean).
