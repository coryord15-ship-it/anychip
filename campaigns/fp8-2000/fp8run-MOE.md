# FP8-2000 MOE family — session-8 results (fast lane: 19 of 25 cells measured)

Vehicles: jobs/moe_vm1.py (expert-weight fixture: 64 experts, Zipf popularity,
per-expert kurtosis 3–16) + jobs/moe_pc1.py (real router captures: the exact
layer-24 logits save [256 tokens × 256 experts] and per-layer moe-logits
reservoirs). Two constructions were discarded and repaired before verdicts
(#1402's first accumulator never requantised partials; #1403–1405's first MLP
redrew random weights on every call — both disclosed, repaired runs only below).
One pre-registered expectation (#1428's note) was itself wrong and is corrected
by the measurement.

## Headlines

- **Routing flips are cosmetic at the load level** (layer 24, exact): FP8 router
  logits flip 19.1% of top-8 slots, yet capacity drops are 1,230 (BF16) vs 1,200
  (FP8), overflow experts 54 vs 54, max load 110 vs 111, load CV 2.1625 vs 2.1636,
  dropless token totals identical (#1391/#1392/#1393/#1421). The flips are swaps
  between near-tied experts; every load statistic is invariant.
- **The combine's accumulation precision matters more than its products** (#1402,
  repaired): FP8 products accumulated in BF16 cost 0.0264; the same products
  accumulated step-wise in FP8 cost 0.0783, and accumulation ORDER alone moves the
  result by 0.0772 — absorption in the running sum, the ACCUM family's mechanism
  appearing inside the MoE combine.
- **A ×4-wrong expert scale is nearly silent — everywhere** (#1428): corrupted
  expert damage 0.0269 vs clean experts 0.0265; global mean 0.0265; detection
  ratio 1.01. On e4m3's logarithmic grid a ×4 scale error costs ~2 mantissa steps,
  so neither a global check nor a routing-aware probe can see it — because at this
  magnitude there is almost nothing to see. (The job's pre-written note claiming
  16× dilution was wrong; the measurement replaces it.)
- **Kurtosis-assigned formats lose** (#1429): giving high-kurtosis experts e5m2
  costs 0.0528 on those experts vs 0.0265 for uniform e4m3 (overall 0.0396 vs
  0.0265). Range is not what heavy-tailed experts lack — amax-fitted e4m3 already
  covers it; mantissa is what they need.
- **Per-expert scales buy nothing when experts share a distribution family**
  (#1383): per-expert 0.026492 vs shared 0.026492 — 64× the metadata for zero
  measured gain. Cold-expert scale risk is real but tail-only: median cold expert
  is fine (#1385: +2% at 172 tokens), a bad draw costs 0.0390 vs 0.0265 (#1418),
  and shrinking the estimate toward the global scale insures exactly that tail
  (0.0267).
- **Gate values are the fragile part of routing** (#1400): with the expert SET
  frozen to the BF16 choices, FP8 gate values alone distort the mixture weights
  by 0.0725 — the set survives, the mix doesn't.

## Per-cell verdicts

- #1385 cold fragility: estimated-scale damage tracks true-scale damage within
  ~2% down to ~170 tokens/expert in the median; the failure mode is the tail
  draw, handled under #1418.
- #1389 dispatch vs weights: a wash (0.0265 vs 0.0266).
- #1390 combine FP8 and small experts: individual small contributions are
  mangled, but tier sums are recovered at 0.98–1.06× in every gate tier including
  the smallest (0–0.03) — error cancellation across ~1,400 terms; nothing is
  "lost entirely" in aggregate. (Tier share-of-total figures are meaningless
  under sign cancellation and are not reported.)
- #1394 bias response: NOT swallowed — a +0.5 bias on the 32 coldest experts
  gains them +293 assignments in BF16 and +496 in FP8. The FP8 figure mixes true
  bias response with noise churn (19.1% flip rate), so the honest verdict is:
  bias adjustments survive FP8 and are, if anything, amplified by boundary churn.
- #1403 projections: up 0.0273, gate 0.0272, down 0.0265 — no projection is
  special inside an expert.
- #1404 gating branch ≈ value branch (0.0272 vs 0.0273): no extra saturation
  from SiLU self-gating.
- #1405 down projection sits at the expert average (0.0265 vs 0.0270): neither
  the activation-shaped-protection nor the outlier-failure story shows.
- #1406 outlier profiles differ materially across experts: top-0.1% energy share
  spans 1.2%–8.7% (7.1× spread) — one global outlier rule does not fit all.
- #1408 merging similar experts before quantisation: no gain (0.02649 merged vs
  0.02648 separate).
- #1416/#1382/#1398/#1399/#1409/#1432 — NOT RUN, left QUEUED with ledger notes:
  these need per-token router rows at every layer. The act2 moe-logits
  reservoirs were validated in-job and are NOT row-preserving (row peakedness
  0.020 vs shuffled control 0.021) — per-token top-8 statistics computed from
  them would be fabricated. The exact layer-24 save carries the single-layer
  answers where a cell could use them (#1391–1394, #1421). These six cells need
  a row-preserving capture run (standard remainder, session 9+).
