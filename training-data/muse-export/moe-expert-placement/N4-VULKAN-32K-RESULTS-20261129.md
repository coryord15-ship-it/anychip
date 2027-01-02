# N4 — Can Vulkan keep its speed at 32K? (Nov 29, 2026)

**Verdict: NO WIN under Bob's condition — the 32K crown stays with Lemonade.** All three
Vulkan variants completed at depth 32768 and all three crushed the speed leg
(116–119 tok/s vs Lemonade's 86.54), but all three failed the memory leg by the
same margin: peak shared GPU memory ~1.13–1.16 GB against Bob's < 250 MB line.
Shrinking the V cache did not remove the shared allocation — it only lowered
dedicated usage. The shared chunk looks fixed-size, not KV-sized.

Bob's win condition (review #14 §5 N4): peak shared < 250 MB **and** tg at 32K
depth > 86.5 tok/s.

## Results (official Vulkan b12843 llama-bench, Q3_K_XL, -ngl 99 -fa 1, -p 0 -n 128 -d 32768 -r 3)

| Variant | Completed | tg128 @ 32K depth | Peak shared | Peak dedicated | Win? |
|---|---|---|---|---|---|
| A: -ctk q8_0 -ctv q4_0 | yes, rc 0 | **118.82 ± 1.35** | 1,156.3 MB | 15,425.3 MB | no — shared |
| B: -ctk q8_0 -ctv q5_1 | yes, rc 0 | **115.98 ± 1.44** | 1,156.2 MB | 15,568.7 MB | no — shared |
| C: -ctk q8_0 -ctv q8_0, -ub 256 | yes, rc 0 | **117.12 ± 1.73** | 1,132.0 MB | 15,695.3 MB | no — shared |
| Lemonade b1391 ROCm (bar, from depth sweep) | yes | 86.54 | fits (no spill) | — | title holder |

## Reading

- **Speed leg: won decisively, all three.** Even the slowest variant (B, q5_1)
  beats Lemonade's 32K figure by +34%; variant A by +37%. If shared memory were
  free, Vulkan would own 32K outright. Variant A (q4_0 V cache) is also the
  fastest of the three — the smaller V cache costs nothing in decode speed here.
- **Memory leg: failed identically, all three.** Peak shared is 1,156 / 1,156 /
  1,132 MB across three very different V-cache sizes (q4_0 ≈ half the bytes of
  q8_0), while peak dedicated moves in the expected direction (15,425 → 15,569
  → 15,695 MB). A KV-driven spill would shrink with the V cache; this one
  doesn't. The ~1.1 GB shared allocation appears to be a fixed chunk that lands
  in shared memory once 32K pressure crosses the line, independent of KV type.
  E6's IQ3 32K run peaked at 1,210.8 MB shared — same neighborhood, different
  model file — which supports the fixed-allocation read.
- **Not the old collapse.** Unlike the depth-sweep spill behavior that motivated
  the kill-on-spill protocol, generation speed held at 116–119 tok/s with the
  shared allocation present — no Lemonade-style in-process collapse and no
  cliff. This is a "fits with an asterisk" state, not a failure to run: the
  asterisk is ~1.15 GB of shared memory Bob's rule disallows.
- **Recipe consequence:** the standing recommendation is unchanged — context
  beyond 16K (up to 32K) stays on Lemonade b1391/b1392 ROCm
  (`llama-server -c 32768 -ctk q8_0 -ctv q8_0 -fa 1`). N4 does not move it.
  If a future rule tolerates ~1.2 GB shared, variant A (q8_0 K / q4_0 V) is
  the fastest measured 32K configuration on the box at 118.82 tok/s.

## Protocol

- Same bench/depth protocol as the earlier vk-depth jobs: fresh llama-bench
  process per arm, `-d 32768` prompt-depth fill, tg128 read from the JSON row
  (n_prompt 0, n_gen 128, n_depth 32768), GPU Adapter Memory counters sampled
  every ~2 s for the whole run; peak shared is the run maximum (load included),
  same accounting as the depth sweep and E6.
- No kill-on-spill this time, by design: N4 needed the actual tg and peak
  shared for spilling variants, not an abort mark.
- Clean-machine gate passed before every arm on attempt 1 (RAM free
  20.4–20.5 GB, GPU 623.9 MB dedicated / ~83 MB shared, no llama processes).
  Job `20261129-130541-n4-vulkan-32k` via Joe Link, exit 0.
- Final gate PASS: RAM free 20.39 GB, GPU back at idle baseline
  (623.9 / 82.9 MB), no llama processes. PC left clean.
