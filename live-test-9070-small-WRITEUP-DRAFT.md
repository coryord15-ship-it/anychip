# DRAFT — for Cory's review before anything is posted. Nothing here is published yet.

# Live test, first block: eight candidate number formats in a real model on an RX 9070 XT

**What this is.** The capability campaign measured eight candidate data types (five block-scaled formats from the ecosystem, two house types built for this project, and one dark-horse 16-bit float layout) as raw matrix math. This test asks the harder question: what happens when a real language model's weights are actually stored in each format? A format that survives this earns the campaign's top rung — **Authenticated**. One that doesn't is marked FAILED, with the numbers shown either way.

**Method.** A ~3B-parameter bf16 model. Exactly its 252 projection matrices (`model.layers.* *_proj.weight`; the output head is never touched) were replaced by a quantize→dequantize image of themselves in the candidate format — the same damage, applied the same way, for every candidate. Each damaged model then sat a fixed exam: perplexity over a 3,396-word corpus (~4,700 tokens), plus an 8-prompt battery generated greedily, scored by mean per-token agreement with the undamaged model's own generations. The whole model stayed resident on the card (peak 6.9 GiB of 16 GiB) — no spill to system RAM, by rule. Carrier: FP16 matmul. Same-session, same-bed comparisons only.

**Stack.** ROCm 7.2.4, Ubuntu 24.04.5, RX 9070 XT (gfx1201), Ryzen 9 9900X3D host. Baseline (undamaged) perplexity: **16.916**.

## Results

| Candidate | Verdict | Perplexity | Δ vs baseline | Token agreement |
|---|---|---|---|---|
| f16_e4m11 | **AUTHENTICATED** | 16.914 | −0.01% | **100%** |
| blk_int8el_b16 | **AUTHENTICATED** | 16.884 | −0.19% | 95.3% |
| B8-X2 (house) | **AUTHENTICATED** | 16.984 | +0.40% | 93.5% |
| B8-X1 (house) | **AUTHENTICATED** | 16.846 | −0.42% | 79.0% |
| blk_f8_e4m3_b32 | **AUTHENTICATED** | 16.742 | −1.03% | 74.6% |
| blk_int4el_b16 | FAILED | 17.808 | +5.27% | 11.0% |
| B4-X1 (house) | FAILED | 18.213 | +7.67% | 21.4% |
| F4-X1 (house) | FAILED | 9,664,448 | +57,130,687% | 0.0% |

## What it means

- **f16_e4m11 is effectively lossless at this size** — a 16-bit float with an 11-bit mantissa and a 4-bit exponent matched the undamaged model's every generated token. It saves no space; what it proves is that the exponent bits it gives up were not carrying information this model needed.
- **The 8-bit class is solid.** The INT8 block format leads on agreement (95.3%); the house type B8-X2 is right behind it (93.5%). B8-X1 and the FP8 block format pass on perplexity but their generations wander more — perplexity alone would have hidden that difference, which is why the exam reports both numbers.
- **The 4-bit class fails as a class on this bed** — both the ecosystem INT4 block format and the house B4-X1.
- **F4-X1 collapsed completely** (perplexity ~9.7 million, zero agreement) — consistent with its matrix-level behavior on real weights, now confirmed in a living model rather than inferred from one.

## Honest limits

This is one block of a running campaign: one device (RX 9070 XT), one bed (~3B, fully resident). Still to come: the same exam on an RX 5700 XT and on the CPU, a ~10 GB bed on the 9070 XT and CPU, and a spillover test — a 35B model split across devices, where these formats have to survive not fitting. Verdicts above are final for this block; the campaign's per-device champion is named only when every block is in.

*Part of the AMD tools project: measuring what consumer and older AMD hardware can actually do for local AI — every number in this write-up was measured on the hardware named, in the session named, and the failures are published alongside the passes.*
