# FP8 Hammer — verdicts (Dec 31, 2026)

Cory's order (~4:15 PM ET): "get super experimental in fp8," "hammer
it — 2000 different fp8 tests." RX 9070 XT (gfx1201), Linux, stock
ROCm 7.2.4, hipBLASLt direct + torch 2.11 `_scaled_mm` lanes. 5700 XT
excluded by Cory's scoping. Nothing posted anywhere.

## True executed count: 1,990 tests

| family | designed | executed |
|---|---|---|
| F1 pick hunting | 480 | 480 |
| F2 NN gap census | 320 | 320 |
| F3 long-K crossover | ≤150 | 114 |
| F4 scale modes | 192 | 192 |
| F5 real-model shapes | 200 | 200 |
| F6 role splits | 96 | 96 |
| F7 hostile inputs | 96 | 96 |
| F8 wave-5 flavors | 380 | 380 |
| F9 accumulation | 112 | 112 |
| **total** | **2,026** | **1,990** |

The 36-cell shortfall is F3's refinement allowance: the crossover
brackets closed with 36 of ≤72 refinement cells, and no filler cells
were run to chase the round number — per the order's own honesty
rule. Every executed cell carries a correctness check against an
FP32/FP64 reference over the stored inputs.

## The headlines

**Worst FP8 pick: 6.01×** — e5m2 TT at 1×6656×4096 (a Glimmer
decode-row shape). The 17× FP16 species does NOT bite FP8 in this
grid. FP8's pick disease is a TT-orientation / decode-row species:
TT is the worst orientation in both formats (means 1.39 / 1.52), 16
of 27 cells above 2× are TT, and the pick is best-of-8 in only 27% of
cells. At *real* model shapes (F5) picks are benign — worst 1.66×,
mean ~1.09, zero cells above 2× — and the format peaks at **330 TF**
(e4m3 TN, 512×4096×6656).

**NN gap map: there is no gap.** All 320 census cells — every
orientation × format × shape, including K ∈ {1…1000} and ragged
M/N — return heuristic candidates and every first pick runs. The
planned "no fast FP8 NN kernel" GitHub framing is **dead by
measurement** and must not be posted as an absence claim. What
survives is performance-only: NN's F1 worst pick is 2.02× with a
mid-pack mean; TT, not NN, is FP8's problem orientation.

**Long-K crossover: there isn't one — there's a mid-K valley.** On
the hipBLASLt NT lane, FP8's lead over BF16 *grows* with K (6.0× at
128×128, K=524288; no flip up to K=1M at any geometry). The
FP8-below-BF16 region is at short/mid K in small geometries: deepest
**0.80× at 256×256, K=2048**; 0.96–0.99 at 512×512, K≈4096–5120;
parity (0.97–1.00) below K≈3072 at 128×128. Wave-4 #8's 0.78 pair
matches the valley's depth — same phenomenon, mis-located by its
endpoints. Any GitHub draft should carry the valley map, not the
long-K framing.

**Scale-mode verdict: granularity buys ~nothing; emulation costs a
fortune.** Per-tensor = per-row = block-32 = block-128 on GEMM error
(identical to 3 decimals on all four distributions, outlier channel
included). Emulated block scaling runs 4–17× slower than native.
Format choice (e4m3 vs e5m2, ~2× error) matters; scale-mode choice,
on this evidence, does not.

## The rest, one line each

- **F6 role splits:** mixed e4m3×e5m2 runs natively; error follows
  the worse operand symmetrically (0.037 / 0.059 / 0.074) — the
  split buys range insurance only, at a precision price.
- **F7 hostile inputs:** the #44 FP16 input-fragility (long-K hangs,
  denormal garbage) **does not exist in FP8** — no hangs, worst
  rel-L2 1.6×10⁻⁴, denormals exact.
- **F8 primes:** pick quality degrades off the round grid (mean 1.52
  vs 1.26; worst 5.75×). **LD+1:** picks never flip, taxes up to
  +72%. **Batch:** no B=139,776 cliff in FP8 (pick constant to
  B=200,000). **Workspace flips 0/64, cold/warm drift 0/32** — both
  diseases absent in FP8. **Degenerate:** M=0/N=0 refused cleanly;
  everything else runs; no crashes.
- **F9 accumulation:** native FP8 accumulation is exact; FP32 splits
  are exact but slower; FP16-rounded partials are the only lossy
  path (≤0.0054 at 32 chunks). FP32 accumulation under FP8 is free —
  trading it away buys nothing.

## Draft-material consequences (for the parent / Cory)

1. The NN-absence draft premise is retired. A performance-framed FP8
   draft would have to lead with TT/decode-row picks (6.01×) — a
   different, smaller claim than the one planned.
2. The long-K draft premise is reframed by F3: the postable claim is
   the mid-K valley map (exact geometries/K, both formats), which
   also reconciles wave-4 #8 instead of contradicting it.
3. Strongest single postable FP8 item: the F1 TT worst-pick cell
   (6.01×, exact shape, both formats' TT means) — same species as
   #18669's subject, smaller magnitude, honest framing available.
