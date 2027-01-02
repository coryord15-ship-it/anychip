# AnyChip Card 6 — GPU split-fp32 + accumulation check (RX 9070 XT)

Job: `anychip-gpu-split-accum-9070`, done, exit 0. Device verified by
enumerated name in-job. Full data: `results-splitacc.json`.
Harness note: during local smoke-testing, the first accum design used
GLSL packHalf2x16/unpackHalf2x16 for fp16 rounding — measured to be a
**no-op on llvmpipe** (300.012 returned unrounded). The shipped shader
rounds via explicit bit manipulation (RN-even), verified locally to
diverge from the fp32 path exactly as fp16 accumulation should.

## Split-fp32 (3xBF16) on GPU

- Representation: for fp32 inputs the 3-piece bf16 split is **exact**
  (rel RMS 0.0 in fp64 — 8+8+8 mantissa bits cover fp32's 24; batch 1's
  3.5e-09 figure was for fp64 inputs).
- Dot error vs fp64 anchor (k=8192): 1.26e-06 — pure fp32 accumulation
  noise, identical against the reconstructed-weights anchor.
- Throughput (batched dot 1024×4096×8): **split3 94.6 Gelem/s vs plain
  fp32 108.7 Gelem/s** — the 3-stream split runs at 87% of the fp32
  rate on this path, while reading its components as three fp32 streams
  (a harness bandwidth artifact; packed as true bf16 the streams would
  total 48 bits/element vs fp32's 32). The compute shape — three
  partial sums, fp32 accumulators — is what was measured.

## Accumulation precision on GPU (fp16 inputs, k=65,536 sequential dots)

| accumulator | dot_rel_rms | worst trial |
|---|---|---|
| fp32 | 3.65e-06 | 3.2e-05 |
| fp16 (rounded every add) | 0.0341 | 0.136 |

Batch 1's CPU pair at k=8192: fp32-acc 9.6e-07, fp16-acc 0.0130.

## Verdict

**Batch 1's rule is confirmed on GPU: accumulate in fp32 or better.**
An fp16 accumulator costs ~4 orders of magnitude of dot accuracy
(~9,300× here, ~13,500× on CPU) on both architectures. And the split
scheme graduates from CPU emulation to hardware: 3xBF16 split-fp32 is
exact for fp32 weights and runs at 87% of native fp32 speed on a naive
path — a real candidate wherever fp32 fidelity is needed on bf16-rate
hardware.
