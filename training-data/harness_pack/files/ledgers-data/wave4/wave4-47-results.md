# AnyChip wave 4 — #47 Loss-tail grading (Dec 31, 2026)

**Verdict: RAN (chunk granularity) — the shipped Q3_K_M's loss vs the Q4_K_M baseline is a broad, uniform degradation, NOT a concentrated tail: mean PPL ratio 1.58×, worst-segment ratio 1.41×. The damage is everywhere, slightly LESS concentrated in the tail than in the mean.** Raw: PC ~/wave4-results-s2c/results.jsonl (phase p47). Method: the doors calib text repeated ×5, cut into 8 segments of 2600 chars, llama-perplexity -c 256 --chunks 1 per segment, both models on identical segments. Q4_K_M ran at -ngl 30 (16.9 GB file, partial offload — placement affects speed, not the loss values); Q3_K_M at -ngl 99.

| Segment | Q4_K_M PPL | Q3_K_M PPL | Ratio |
|---|---|---|---|
| 0 | 1.032 | 1.120 | 1.09 |
| 1 | 2.708 | 4.730 | 1.75 |
| 2 | 3.674 | 5.515 | 1.50 |
| 3 | 1.064 | 1.512 | 1.42 |
| 4 | 7.160 | 10.103 | 1.41 |
| 5 | 1.339 | 1.410 | 1.05 |
| 6 | 1.461 | 2.565 | 1.76 |
| 7 | 3.047 | 7.050 | 2.31 |
| **Mean / median / worst** | **2.686 / 2.085 / 7.160** | **4.250 / 3.647 / 10.103** | **1.58 / 1.75 / 1.41** |

Whole-file aggregates from the first attempt agree (Q4 2.200 vs Q3 3.525 on the unrepeated text).

## Scope honesty
- This grades the two RUNNABLE Glimmer builds (Q4_K_M baseline vs the Particle Q3_K_M running build). The quantizer program's recipe shadow is a 29.6 GB Q8 exam container with no packed reader — it cannot be run, so a recipe loss-tail does not exist to measure; that remains the standing caveat on every shadow number.
- Granularity is 256-token segments, not per-token: the kept llama.cpp binaries expose per-chunk perplexity, not per-token loss dumps. Within that granularity, "the tail eats the damage" is falsified for this quant — the median segment degrades MORE (1.75×) than the worst segment (1.41×).
