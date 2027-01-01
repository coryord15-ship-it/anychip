# FP8-2000 ATTN family — session-8 results (fast lane, 51 cells)

Vehicles: (a) multi-head fixture (8 heads, per-head temperature 0.5–12, sink token,
fixed outlier channels in K and V; damage = rel-L2 of attention output vs the
float64 reference) — jobs/attn_vm1.py + attn_vm1b.py; (b) Qwen4 cache reservoirs
(cache_r/cache_s matrices, positions arbitrary — disclosed) — jobs/attn_pc1.py;
(c) #1375 torch SDPA probe on GPU.

## Headlines

- **Store probabilities, not scores** (#1284/#1285): FP8 scores alone damage 0.0886 —
  worse than quantising Q, K and V together (0.0710). FP8 probabilities: 0.0223.
  Scores are the worst tensor in the block to store in FP8.
- **Damage composes in quadrature, not additively** (#1282/#1360): Q+K pair 0.0617
  vs solos summing to 0.0862; Q + KV both 0.0710 vs quadrature prediction 0.0715,
  additive 0.0969. Independent error sources — error budgets should use root-sum-square.
- **Sharp heads take the damage** (#1357/#1359): solo damage rises monotonically as
  head entropy falls (corr −0.94); the sharpest head (entropy 0.97) takes 0.110 vs
  0.026 for the flattest. Per-head entropy itself is FP8-invariant to 3 decimals.
- **QK-norm is a big win** (#1314): normalising Q/K rows before quantisation cuts
  damage 0.0710 → 0.0282.
- **Protecting outlier key channels beats protecting the sink** (#1330 vs #1296):
  3 of 64 key channels in BF16: 0.0629 → 0.0368 (−42%) for 4.7% extra bytes; sink
  token in BF16: 0.0629 → 0.0601 (−4.5%) for 0.8% bytes. Sink mass itself is
  FP8-stable (0.02371 vs 0.02379, #1297).
- **Clipping key outliers before quantisation is catastrophic** (#1315): clip-K at
  p99 → 0.447 (the outlier channels are structural signal here); clip-Q is a wash
  (0.0655 vs 0.0629). Softcapping scores also hurts monotonically (#1310: cap 5 →
  0.444, cap 20 → 0.147, uncapped 0.0886).
- **No FP8 SDPA path exists in this torch build** (#1375): SDPA rejects FP8 inputs
  outright ("mul_cuda not implemented for Float8_e4m3fn"); manual FP8 attention
  error 0.0443 vs BF16 SDPA 0.0035. FP8 attention here is manual or nothing.
- **Real-cache granularity is nearly free of surprises** (#1290/#1291/#1306):
  per-head scales buy 1.2% over per-tensor on real cache_r; per-token 0.0238 and
  per-channel 0.0244 vs per-tensor 0.0266; per-block (paged) 0.0262. The granularity
  ladder that mattered for weights buys ~nothing on cache tensors — consistent with
  the Hammer's GEMM finding.
- **Cache damage is flat across depth, position and time** (#1295/#1334/#1329):
  per-layer KV cast error 0.022–0.028 with no depth trend; per-window damage
  constant 0.0263–0.0266; a W0-fitted scale at W7 costs 0.0277 vs 0.0263 own-scale
  (+5%). Prefill vs decode damage equal (#1320: 0.0629 vs 0.0607).

## Per-cell verdicts

- #1282 pair sub-additive (above). #1283 K+V: top-8 key match 0.963, output cos
  0.9976 — ranking preserved, direction mildly corrupted, as the idea's split predicts.
- #1286 FP8 denominator: damage 0.0264, no position bias (tertiles 0.0289/0.0267/0.0266).
- #1287 running max from FP8 scores costs exactly the scores-only damage (0.0886);
  the max operation itself adds nothing.
- #1288 FP8 rescale factors in tiled attention: error grows with tile count and
  saturates (4 tiles 0.0058, 16 → 0.0070, 64 → 0.0074); exact rescale ≈ 0.
- #1305 RoPE pair fragility: flat across pairs (first 0.0307, last 0.0240, trend ~0) —
  no frequency-dependent fragility.
- #1309 sampling temperature: argmax flip 12.5% at every temperature (the flip is set
  by the score perturbation, not the temperature); TV distance falls with temperature
  (0.0273 → 0.0149).
- #1311 (repaired construction — first run compared against the unbiased reference
  and is discarded): distance bias survives FP8 scores intact; biased-FP8 vs
  biased-exact 0.0798 at slope 0.01, 0.0888 at 0.001, vs 0.0886 unbiased.
- #1312 entropy: FP8 probabilities change entropy by <0.03% at every context length
  (32/128/256) — no entropy collapse.
- #1313 head protection by measured solo damage: protecting the 2 worst heads cuts
  total damage 0.0710 → 0.0610; 4 heads → 0.0499. Solo damages span 0.0035–0.0157.
- #1316 static cross-domain scale: identical to per-sequence in this fixture (the
  calibration heads contained the global amax — disclosed; the CALIB family's drift
  cells carry the general answer).
- #1317 eviction scoring from FP8 attention: keep-set agreement 0.992.
- #1325 code vs prose KV damage on real caches: 0.0259 vs 0.0263 — domain-free.
- #1327 format split: e4m3 keys + e4m3 values best (0.0629); e5m2 keys cost 0.107;
  e5m2 values 0.0762; both e5m2 0.1154. Keys want mantissa more than values do.
- #1328 cache-append rounding: RNE reaches its one-shot drift (0.0264) immediately
  and stays; SR sits at 0.0376 from step 8 on — SR is worse for cache writes and
  neither compounds (both are idempotent-class; cf. CONV idempotence).
- #1331 rotation: spreading outliers with an orthogonal rotation helps modestly
  (0.0567 vs 0.0629).
- #1332 difficulty migration Q→K: hurts slightly (0.0757 vs 0.0710) in this fixture.
- #1333 top-16 key agreement from FP8 scores: 0.950.
- #1335 (repaired — first run's "masked" arm was never masked): padding keys that
  set the shared amax cost nothing measurable (0.05223 shared vs 0.05218 masked).
- #1336 requantising the whole cache 32× = quantising once (0.0629 both) — idempotent.
- #1342 value damage decomposition: norm error 0.0053, direction error 4.0e-4 —
  values err in magnitude, not direction.
- #1343 query damage: top-8 match 0.973, median score scale ratio 0.9991 — queries
  perturb ranking slightly and rescale ~nothing.
- #1344 attention maps: overlap 0.975, rank correlation 0.9992 — maps survive.
- #1350 reload double-quantisation: identical (idempotent), as #1336.
- #1354 window refresh: refreshing a window zeroes its own cast damage by
  construction; the older windows' share stays at the FP8 level (0.0264 mean) —
  refresh policy is about the refreshed window only.
- #1356 low-temperature (positional-like) heads are the most robust solo (0.0033,
  0.0052) — but see #1357: at matched construction the sharpest QUERY-side head
  takes the most; the two cells measure different solo paths (K/V-only vs Q/K/V).
- #1358 per-head vs per-layer score scales: 0.2872 vs 0.2893 — a wash (absolute
  level is fixture-specific: raw scores stored at temperature up to 12).
- #1363 asymmetric KV: keys hurt more than values here (K-only 0.0522 vs V-only
  0.0286) — the fixture's keys carry the outlier channels; the MIXED family's
  needle-fixture result (values carry retrieval error) is the complementary case:
  which side matters depends on where the outliers live.
- #1371 output-side FP8 (after the output projection) is cheaper than inside-score
  FP8 (0.0267 vs 0.0632).
- #1372/#1373 no single head dominates the damage: worst solo head 0.0387, all-heads
  0.0286; the dominant-norm head holds 53.8% of output energy but its solo damage
  (0.0309) is ordinary.
