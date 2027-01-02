# F6 — Role splits (mixed FP8 formats): results (Dec 31, 2026)

96/96 cells, 0 refusals. Torch `_scaled_mm` lane; combos
{A,B} ∈ {e4m3, e5m2}² × 8 shapes × {gaussian, outlier-channel,
student-t}. Raw: PC `~/fp8-hammer/results/f6.jsonl`.

## Verdict: mixed formats run; the error follows the worse operand

- **The stack accepts mixed-format GEMMs natively** — e4m3×e5m2 and
  e5m2×e4m3 both execute in `_scaled_mm` with no refusal and no
  fallback path taken, in all 96 cells.
- **Error is symmetric and set by the weaker side** (GEMM rel-L2,
  means over shapes): pure e4m3 **0.0374**, mixed **0.0588–0.0590**
  (identical in both directions — which operand carries e5m2 does
  not matter), pure e5m2 **0.0743**.
- So the role-split pitch — "e4m3 for weights, e5m2 for activations,
  get precision *and* range" — prices out honestly: mixing buys back
  ~20% of e5m2's error penalty versus going all-e5m2, and pays +58%
  versus all-e4m3. Unless a specific tensor genuinely needs e5m2's
  exponent range (none of these three distributions made it bind —
  including the ×30 outlier channel), the split imports the worse
  format's error for nothing. Precision is a both-operands property.
