# FP8-2000 MOE family — session-9 addition (1 cell)

Vehicle: jobs/train_moe2c.py (#1426 v2; v1's allocation was degenerate —
the first-ranked expert took the whole budget — and its experts were
distribution-identical, so the sensitivity ranking was noise; superseded).
Raw: train_moe2.jsonl (last #1426 row governs).

- **#1426 allocate adapters by heat, not by sensitivity.** Heterogeneous
  fixture experts (solo FP8 damages now genuinely spread), rank-16 total
  budget spread 8/4/2/2 over each rule's top 4: sensitivity-ranked
  allocation recovers 2.86% of heat-weighted damage; heat-ranked recovers
  5.34% — ~1.9× more. Two effects stack: solo cast damage varies far
  less across experts than heat does (15×), so the weighted objective is
  heat-dominated; and per-expert adapters recover little anywhere in
  this fixture (cf. ATTN #1337: FP8 error is hard to correct post-hoc).
  If adapter rank is scarce, spend it where the tokens are.

## Capture-stream legs (fp8cap3 router-logit streams on Qwen4, jobs/capture9.py + cap9_analyse.py)

Method: the prefill stream writer dumped every `ffn_moe_logits` tensor
(256 experts × token rows, per layer) for ten prompt classes; each row
was cast to E4M3FN at a per-row amax scale and the top-8 set compared.
Flip rate below is the ROW rate (any of the 8 slots changes); the
slot-level view from session 5's #412 (26.6% of slots) is the
complementary number — the two are consistent.

- **#1382 — routing flips are the norm at row level: 0.78–0.91 of token
  rows change at least one expert.** Per corpus: gen 0.905, repet
  0.900, code 0.893, math 0.869, zh 0.827, fr 0.810, de 0.798, ja 0.793,
  ru 0.781 (9,984–10,047 rows for the English classes, 4,563–6,357 for
  the language prompts). FP8 on router logits does not preserve the
  chosen set for any individual token; it preserves the distribution
  (see #1416).
- **#1398 — flips do NOT concentrate in a few layers.** Per-layer row
  rates stay in a narrow band within every corpus (e.g. code 0.81–0.95
  across all 39 layers, math 0.78–0.96, repet 0.82–0.96); the softest
  layers (late layers on the language corpora, down to ~0.52–0.60) are
  corpus-dependent, not a fixed weak set. There is no small set of
  routers whose protection buys most of the stability — protection
  would have to be all-or-nothing.
- **#1399 — expert specialisation survives.** Token-cluster purity of
  the routed experts: 0.2292 (BF16 routing) vs 0.2266 (FP8 routing) —
  a 1% relative move. The flips swap near-tied experts at cluster
  boundaries; the clusters themselves do not dissolve.
- **#1409 — the premise inverts: code-heavy experts are LESS
  flip-damaged than general-heavy experts.** On the code capture,
  flip-involvements per routed row: code-share top-quartile experts
  0.4705 vs bottom-quartile (general) experts 0.7743. Rarer tokens do
  not mean poorer router scales here — the code experts' routing
  margins are wider.
- **#1410 — multilingual routing flips LESS, with no language-specific
  blowout.** Row flip rates by language: ru 0.781, ja 0.793, de 0.798,
  fr 0.810, zh 0.827 — all below every English class (0.869–0.905).
  Damage splits evenly; no language's tokens get bounced between
  language-specific experts at an exceptional rate.
- **#1416 — FP8 does not flatten routing.** Routing entropy per corpus
  (nats, mean over layers): BF16 5.30–5.40, FP8 within 0.01 of BF16 in
  every corpus (largest move: repet 5.300 → 5.292, a slight SHARPENING).
  Tokens are not spread more thinly; the same concentration lands on
  slightly different experts.
- **#1432 — per-expert damage rankings persist across corpora,
  moderately.** Spearman rank correlation of per-expert flip counts:
  language-vs-language pairs 0.54–0.84 (de/fr 0.839), English-class
  pairs 0.30–0.58 (code/math 0.561, gen/repet 0.583, code/gen 0.484).
  A damage map measured once is a usable prior on new text — strongest
  within a language family, weakest across unlike English classes —
  but it is a prior, not a constant: up to ~half the ranking reshuffles
  between code and generated text.
