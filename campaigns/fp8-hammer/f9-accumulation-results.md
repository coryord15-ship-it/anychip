# F9 — Accumulation precision: results (Dec 31, 2026)

112/112 cells, 0 errors. NT orientation; native full-K vs K-split into
{2, 8, 32} chunks with partials accumulated in FP32 or rounded through
FP16 after every chunk add. Raw: PC `~/fp8-hammer/results/f9.jsonl`.

## Verdict

- **Native FP8 GEMM accumulation is exact** under the house dyadic
  regime: rel-L2 0.0 at all 8 shapes, both formats (the kernels
  accumulate in FP32; nothing is lost that the stored inputs contain).
- **FP32 split accumulation is also exact** (0.0 at ×2/×8/×32) — but it
  is pure cost: 1.0–1.2× native time at ×2, 1.2–2.4× at ×8, 2.3–5.8×
  at ×32. Splitting K to "help" accuracy buys nothing on this stack.
- **FP16-rounded partial accumulation is the only configuration that
  loses accuracy**, and the loss is priced: rel-L2 ≈ 0.0004–0.0006 at
  ×2 chunks, 0.0011–0.0015 at ×8, 0.0034–0.0054 at ×32 — roughly
  1.6×10⁻⁴ per chunk boundary, growing linearly with chunk count, and
  **identical for e4m3 and e5m2** (it is the accumulator's precision,
  not the input format's, that sets it). Worst cell: 0.00542
  (64×64×262144, ×32) — still an order below the SUSPECT line.

Standing conclusion for the format question: on gfx1201 the FP32
accumulation underneath FP8 is free and exact; any design that trades
it away for split/reduced accumulation pays time or accuracy for
nothing.
