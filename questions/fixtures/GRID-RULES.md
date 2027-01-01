# GRID-RULES (FIXTURE DATA)

This file is **FIXTURE DATA**. It records the designed tag counts
from the Phase 12 order and a deterministic family mapping used
only while the real GRID-RULES.md is uncommitted.

When a real `GRID-RULES.md` is committed, the loader prefers that
file and ignores this mapping.

## Tag counts (designed)

| Tag | Count | Meaning |
| --- | --- | --- |
| CORE | 1430 | Carried to every applicable numeric format |
| ROLE | 250 | Weights / activations / KV / accum roles |
| SCALEQ | 103 | Scale selection and scale storage |
| HOME | 87 | FP8 campaign home only (format-only) |
| FLOATSPEC | 82 | NaN / Inf / subnormal / encoding |
| BLOCK | 48 | Block-scale anatomy |

Total: 2000.

## Fixture mapping (not the real GRID-RULES)

Applied in catalog order:

1. ROLE — every SERVE, ATTN, and MOE question (90+100+60 = 250)
2. FLOATSPEC — first 82 FMT questions
3. HOME — every MULTI question, then the first 27 EMUL questions (60+27 = 87)
4. SCALEQ — first 103 SCALE questions
5. BLOCK — first 48 SPARSE questions
6. CORE — every remaining question (1430)

## Applicability modes

- `as-is` — ask the home-format wording
- `adapt` — ask with an adaptation note
- `format-only` — HOME questions on fp8_e4m3 / fp8_e5m2 only

Posits and LNS: accuracy families only.
Non-GEMM types do not receive GEMM scheduler cells.
