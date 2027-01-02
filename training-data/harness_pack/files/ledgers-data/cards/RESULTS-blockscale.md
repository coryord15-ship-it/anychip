# AnyChip card 13 — block-scaled fp4, shader-graded (Dec 26, 2026)

Job `20261226-0907xx-anychip-blockscale-fp4-shader`, exit 0, on the
RX 9070 XT. Real tensor: `blk.10.ffn_gate_exps.weight`, 4,199,936
Q4_K weights (same extraction as batch A). Raw:
`results-blockscale.json`.

## Registered prediction — CONFIRMED

Sim predicted shader e2m1 / block 32 / ideal scale = **0.08–0.13**
rel RMS. Shader measured **0.0996**. And the agreement is total:
shader and sim element rel RMS are identical to 4 decimals on all
12 configs, dot rel RMS identical to ~1e-7, decode near-mismatches
**0** everywhere. The sim's blocked path is proven — no divergence
to investigate.

## Full table (element rel RMS / dot rel RMS, shader)

| config | elem | dot |
|---|---|---|
| e2m1 b32 ideal | **0.0996** | 0.0676 |
| e2m1 b32 e8m0 | 0.1194 | 0.0667 |
| e2m1 b64 ideal | 0.1062 | 0.0537 |
| e2m1 b64 e8m0 | 0.1245 | 0.0691 |
| e2m1 b128 ideal | 0.1116 | 0.0784 |
| e2m1 b128 e8m0 | 0.1319 | 0.0505 |
| e1m2 b32 ideal | 0.2148 | 0.0854 |
| e1m2 b32 e8m0 | 0.3100 | 0.1348 |
| e1m2 b64 ideal | 0.2390 | 0.1017 |
| e1m2 b64 e8m0 | 0.3443 | 0.1034 |
| e1m2 b128 ideal | 0.2654 | 0.1483 |
| e1m2 b128 e8m0 | 0.3690 | 0.1238 |

Full-tensor numbers track the 20,480-value sample grades closely
(e2m1/b32 ideal: 0.0996 vs sample 0.1007) — the sample was
representative.

## Reading

- Block scales rescue fp4 from the bare collapse (0.999 → 0.0996),
  exactly as the sim said. e2m1 beats e1m2 everywhere — e1m2's extra
  exponent range is wasted on weights; its coarser mantissa costs.
- Block size is a mild lever (b32→b128 costs ~+0.012); the MX-style
  e8m0 scale costs ~+0.02 over the ideal fp32 scale at b32.
- Honest standing: blocked e2m1 (0.0996 elem / 0.0676 dot) still
  loses on accuracy to bare fp8_e4m3 (batch A dot grade 0.0294).
  Blocked fp4 is a **capacity** play — half the bits of fp8 — not an
  accuracy win. Combined with card 12 (fp4 LUT path runs 160–174
  Gelem/s), the fp4 story is now complete: fast and half-size, at
  ~3.4× e4m3's element error.

NOT CHECKED: NVFP4-style fp8 (e4m3) micro-scales on top of e8m0;
per-channel (row) scales; accuracy at b16; dot grade with quantized
activations (activations here were fp32, per the sim convention).
