# AnyChip wave 4 — #12 Glimmer transfer grade (Dec 31, 2026)

**Verdict: RAN — the Q8-roundtrip fragility ranking transfers from Glimmer to Qwen4 with Spearman ρ ≈ 0.77 on shared classes; the fragile tail (attn_k / attn_v / attn_output) is the same in both models, absolute levels differ.** Raw: PC ~/wave4-results-t/results.jsonl (Glimmer, from the kept sensitivity-map.json, 417 tensors) + ~/wave4-results-t2/results.jsonl (Qwen4, 58 tensors sampled from qwen4-f16.gguf at layers 0/1/20/40, 256-row samples, local Q8_0 roundtrip). No model load.

## Class-mean Q8_0 roundtrip rel-L2
Glimmer (ascending): attn_gate 0.00545, ffn_gate 0.00545, ffn_up 0.00548, attn_q 0.00552, ffn_down 0.00554, output 0.00555, attn_output 0.00558, attn_k 0.00590, attn_v 0.00607.
Qwen4 (ascending): ffn_down_shexp 0.00187, attn_q 0.00199, ffn_down 0.00201, ffn_up 0.00210, ffn_up_shexp 0.00227, ffn_gate_shexp 0.00229, other 0.00251, ffn_up_exps 0.00350, ffn_gate_exps 0.00357, ffn_down_exps 0.00550, attn_output 0.00649, attn_v 0.00891, attn_k 0.00897.

## Rank transfer (6 shared classes)
ffn_up (0,2), attn_q (1,0), ffn_down (2,1), attn_output (3,3), attn_k (4,5), attn_v (5,4) → Σd²=8, **ρ = 0.771**. The ordering is broadly preserved; the extremes agree exactly (attention k/v are the fragile tail in both).

## Differences that matter
- Qwen4's routed-expert FFN tensors (ffn_*_exps, 0.0035–0.0055) are markedly more fragile than its shared-expert twins (0.0019–0.0023) — a class Glimmer (dense) doesn't have.
- Absolute fragility is model-specific: Qwen4's k/v (0.0089) run ~1.5× Glimmer's (0.0059–0.0061) while its dense FFN runs ~2.7× lower. A protection budget sized on Glimmer would under-protect Qwen4's attention projections and over-protect its FFN.

## Bottom line
Sensitivity rankings are worth transferring as a PRIOR (which classes to protect first), not as a budget. Per-model measurement stays necessary for the numbers — same conclusion the quantizer program reached from the other direction.
