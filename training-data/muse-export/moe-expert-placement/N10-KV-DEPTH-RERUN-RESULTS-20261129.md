# N10 -- f16 vs q8_0 KV depth sweep, rerun on b12843 (Nov 29, 2026)

Bob review #15, section 2 (N10): the overnight KV sweep that the
daily-driver recommendation rests on was measured on the fork
build. This reruns the identical sweep on the official Vulkan
b12843 build.

Method: one fresh llama-bench process per (config, depth) on
`D:\YourProject\moe-arm2\vulkan-official\b12843\llama-bench.exe`,
Qwen3-Coder-30B-A3B-Instruct UD-Q3_K_XL, `-ngl 99 -fa 1
-p 512 -n 128 -d <depth> -r 5 -ctk <X> -ctv <X>` (Bob's command,
with -r 5 in place of the overnight -r 3). Dedicated/shared GPU
memory sampled continuously during every run; spill trip line
1,500 MB peak shared, same as overnight. Clean-machine gate
passed before the session and before every arm (RAM free
~20.4-20.5 GB, GPU idle 624/83 MB, LM Studio empty, no llama
processes). All 8 runs rc=0, first attempt, zero discards.
Job: Joe Link 20261129-130942-n10-kv-depth (the agent's
"failed" label is the known v1.0 WinError 5 meta-save bug;
the run's own output is complete and ends "N10 KV DEPTH DONE").

## b12843 results

### tg128 (decode, tok/s)

| depth | f16/f16 | q8_0/q8_0 |
|---|---|---|
| 0 | **213.66** +/- 1.92 | 201.06 +/- 1.98 |
| 8192 | 164.17 +/- 1.39 | 166.15 +/- 1.15 |
| 16384 | 135.09 +/- 0.47 | **146.06** +/- 1.00 |
| 32768 | 34.45 * | **118.48** +/- 1.15 |

(* = spill row, peak shared over the 1,500 MB trip line.)

### peak shared GPU memory (MB)

| depth | f16/f16 | q8_0/q8_0 |
|---|---|---|
| 0 | 88 | 88 |
| 8192 | 876 | 516 |
| 16384 | 1,140 | 932 |
| 32768 | 2,509 * | 1,156 |

Peak dedicated at the deep rows: f16 15,684 MB @16K and
15,887 MB @32K; q8_0 14,977 MB @16K and 15,841 MB @32K
(card total 16,304 MiB -- essentially full in all deep rows).

### pp512 at depth (tok/s, for the record)

| depth | f16/f16 | q8_0/q8_0 |
|---|---|---|
| 0 | 4,619.15 | 4,532.67 |
| 8192 | 2,880.81 | 2,802.75 |
| 16384 | 2,076.27 | 1,988.36 |
| 32768 | 763.51 | 1,252.68 |

## Side-by-side vs the overnight fork build (BATCH1-RESULTS item 3, -r 3)

### tg128: fork -> b12843

| depth | f16 fork | f16 b12843 | q8_0 fork | q8_0 b12843 |
|---|---|---|---|---|
| 0 | 212.94 | 213.66 | 199.96 | 201.06 |
| 8192 | 162.03 | 164.17 | 163.20 | 166.15 |
| 16384 | 55.01 * | **135.09** | 130.73 | **146.06** |
| 32768 | 20.76 * | 34.45 * | 45.96 * | **118.48** |

### peak shared (MB): fork -> b12843

| depth | f16 fork | f16 b12843 | q8_0 fork | q8_0 b12843 |
|---|---|---|---|---|
| 0 | 84 | 88 | ~66-100 | 88 |
| 8192 | 860 | 876 | 500 | 516 |
| 16384 | 1,989 * | 1,140 | 1,246 | 932 |
| 32768 | 3,500 * | 2,509 * | 2,119 * | 1,156 |

## What holds and what doesn't

- **Depths 0 and 8K reproduce almost exactly.** f16's
  empty-context edge is real on both builds (+6.3% at depth 0
  here: 213.66 vs 201.06), and by 8K the two configs are tied
  (164.17 vs 166.15). No per-token unpack penalty for q8_0 on
  this head-dim-128 model -- same conclusion as overnight.
- **The 16K story changes.** On the fork, f16 stopped fitting
  between 8K and 16K (shared 1,989 MB, collapse to 55.01). On
  b12843 f16 *does* fit at 16K (shared 1,140 MB, dedicated
  15,684 of 16,304 MiB) and holds 135.09. The fork's fit point
  was a fork property, not a hardware law: on b12843 f16 stops
  fitting one step later, between 16K and 32K.
- **At 16K, q8_0 is outright faster on b12843** (146.06 vs
  f16's 135.09) -- the fork had q8_0 ahead at 16K only because
  f16 had fallen off the cliff.
- **32K diverges the most.** The fork spilled everything
  (q8_0 45.96 at 2,119 MB shared). On b12843 q8_0 holds
  118.48 with shared at 1,156 MB -- under the trip line, no
  collapse -- while f16 collapses to 34.45 (2,509 MB shared).
  Allocation behavior at the edge differs between the builds;
  the official build packs the card tighter.
- **Prefill at depth is ~2x faster on b12843 than the fork**
  (e.g. q8_0 @16K pp512 1,988.36 vs 1,013.70; f16 @8K
  2,880.81 vs 1,328.90), while depth-0 prefill matches
  (~4.5-4.6K on both). The fork's deep-prefill penalty does
  not carry over.

## Verdict

**The fork-build conclusion stands on b12843, and stronger:
q8_0 KV stays the default at ctx 16384.** On the official
build it is not merely the only config that survives 16K --
it beats f16 head-to-head at 16K (146.06 vs 135.09) and is
the only config that survives 32K at all (118.48 vs 34.45).
What does *not* carry over from the fork measurement is the
mechanism: f16's fit point on b12843 is between 16K and 32K,
not between 8K and 16K, and the fork's deep-depth prefill and
spill numbers were fork-specific.

PC left clean: final gate PASS (RAM free 20.48 GB, GPU
624/83 MB, no llama processes, LM Studio empty).
