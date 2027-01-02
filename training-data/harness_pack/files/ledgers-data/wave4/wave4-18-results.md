# AnyChip wave 4 — #18 Transpose / leading-dimension grade (Dec 31, 2026)

**Verdict: RAN / FINDING — the same logical GEMM costs up to 2.85× depending on which layout you hand the library; padded leading dimensions are a non-event.** Raw: PC ~/wave4-results-g1/results.jsonl (mode tmi + 34p, stock ROCm 7.2.4, RX 9070 XT).

## Orientation spread (pick time, same logical GEMM, 4 layouts)
- bf16 2048×512×2048: NT best 0.033 ms; TT pick 0.095 ms — **2.85× spread** (fp16 same shape: 2.84×).
- bf16 1024×256×4096: TN best, NN worst — 1.61× (fp16 1.35×). TN being the strong orientation matches the standing 9070 finding.
- Small shapes (≤512³): spread ≤1.15× — orientation only starts to matter at mid sizes.

The library tunes each layout separately and does NOT equalize them: choosing the layout is worth up to ~2.9× on mid shapes, and the "obvious" layout (NN) is the worst one at 1024×256×4096.

## Padded leading dimensions (34p, pads 0/1/8/128)
No systematic effect. Pick times within ±10% (noise) at pads 8/128; isolated ~+15–20% at pad=1 on single shapes (bf16 TN 512³ 0.0079→0.0094 ms; bf16 NT 256×1024×1024 0.0102→0.0117 ms). No LD cliff — padding a leading dimension is safe, odd pads occasionally cost a few percent.
