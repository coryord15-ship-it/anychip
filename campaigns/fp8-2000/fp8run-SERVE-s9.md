# SERVE — session-9 legs (miniature torch engine + llama.cpp real-model legs)

[This file is written in sections as the legs land; the spec section is
below. Remaining sections follow in the close-out pass.]

## Speculative decoding (jobs/serve_specfix.py; serve_torch2's spec leg is VOID — see log)

Fixture disclosure: the draft is a 4-layer model with independent
random initialisation — an UNRELATED draft, not a trained relative of
the verifier. Acceptance therefore sits at the unrelated-model floor
(~0.004–0.015) in every arm; the cells' verdicts are about the
RELATIONS between arms, which the fixture does measure. The
matches-verifier-greedy invariant is not achievable on a random-init
miniature (chunked vs single-token forwards diverge at near-ties;
attn_spec's same-loop self-check at 1.000 is the soundness evidence
for the bookkeeping form used here).

- **#1611 — FP8 draft + BF16 verifier does not beat BF16/BF16, and
  both lose badly to no speculation.** Acceptance: bf16 draft 0.004,
  fp8 draft 0.004 (bf16 verifier). Net: spec 86.0 tok/s (bf16 draft),
  63.3 (fp8 draft) vs plain target greedy 382.4 tok/s. With a draft
  this unrelated, speculation is a tax; the FP8 draft pays more of it.
- **#1612 — an FP8 verifier does not "pass wrong tokens" beyond its
  own outputs.** The verifier is the output authority in speculative
  decoding: accepted or not, every emitted token is the verifier's
  own choice. The bf16-draft/fp8-verifier arm runs at acceptance
  0.015, 56.8 tok/s; its output quality is exactly the FP8 model's
  own greedy quality (see the drift legs), not a contaminated BF16.
- **#1613 — draft precision does not move acceptance at the floor.**
  bf16-verifier arms: bf16 draft 0.004 vs fp8 draft 0.004.
  fp8-verifier arms: 0.015 vs 0.013. Whatever acceptance a real draft
  earns is set by draft–verifier agreement; quantising the draft's
  weights to FP8 changes that agreement by less than the arm-to-arm
  noise here.
- **#1119 (MIXED) — FP8 draft speculation with BF16 verification does
  not raise accepted tokens per second.** 63.3 tok/s vs 86.0 for the
  BF16 draft and 382.4 for plain BF16 decoding (miniature relations;
  the FP8 draft is slower per proposal and accepts no more).
- **#1120 (MIXED) — FP8 draft + FP8 verifier + BF16 fallback is the
  slowest configuration measured.** 49.0 tok/s, acceptance 0.013.
  A fallback path cannot rescue a draft whose proposals are almost
  never accepted; both-FP8 speculation compounds the draft cost with
  the verifier's slower step (plain fp8 247.0 vs plain bf16 382.4).

## Speed, drift, KV (jobs/serve_torch1.py + serve_kvfix.py + serve_llama.py)

Miniature disclosure (standing): the torch engine is a randomly
initialised 8-layer decoder (V=2048, d=512); its absolute losses sit
near the ln(V) floor. Its verdicts are about precision RELATIONS.
Real-model legs are llama.cpp (Glimmer Q3_K_M, Qwen4 UD-Q4_K_M) — note
llama.cpp has no FP8 weight type in this build, so real-model FP8
weight-serving cells are BLOCKED where no other vehicle exists; the
llama legs measure the KV-quant and determinism neighbours.

- **#1601 — on the miniature, FP8 speeds up NEITHER phase reliably.**
  Prefill tok/s (bf16 → fp8): plen 64: 21,292 → 12,745 (−40%);
  plen 512: 62,943 → 68,296 (+8.5%); plen 2048: 43,935 → 45,403
  (+3%). Decode: 335 → 228, 326 → 273, 385 → 273 (slower at every
  length). Per-token dynamic activation quantisation plus _scaled_mm
  overhead eats the format's raw GEMM advantage at this scale; the
  prefill win exists only in a narrow band around 512.
- **#1614 — the TTFT/decode trade-off flips sign with prompt length.**
  At plen 64 the FP8 request is worse on both phases; at 512 FP8 buys
  TTFT and sells decode; at 2048 the phases are ~tied on prefill and
  FP8 still loses decode. There is no length at which this engine's
  FP8 wins both.
- **#1615 — long prompt / short answer: FP8's only win is the 512-band
  prefill.** Phase split at plen 2048: prefill dominates total time;
  FP8 saves +3% there and nothing on the short decode. The saved time
  is a prefill effect, as the cell hypothesised, but a small one.
- **#1616 — short prompt / long generation: FP8 loses, because its
  decode is slower.** Decode is 273 vs 326–385 tok/s; over a long
  generation that deficit is the whole story.
- **#1602 — divergence grows with generation length, chaotically.**
  Greedy continuation agreement with BF16 over 256 tokens, per prompt:
  0.613, 0.020, 0.707, 0.039, 0.926, 0.266, 0.504, 0.363 — first
  divergences at tokens 0–36 (see #1824), after which agreement is
  prompt luck, not a rate. On the real-model leg, the q8_0-KV Glimmer
  generation is character-identical to f16-KV at 384 tokens (see
  #1648): weight-FP8 drift and KV-quant drift are different animals.
- **#1603 — FP8 prefill error strikes the first tokens hardest.**
  Cross arms (single prompt, disclosed): FP8 prefill + BF16 decode
  first diverges from all-BF16 at token 5; BF16 prefill + FP8 decode
  diverges at token 0. The prefill's error is present from the first
  generated token; it does not "wash in".
- **#1630 — greedy decoding amplifies FP8 divergence exactly as
  feared.** One flipped token reroutes the whole continuation:
  agreement fractions collapse to 0.02–0.04 on two of eight prompts.
  Sampled decoding at T=0.7 keeps per-token agreement at 0.764 (see
  #1629) — sampling localises the damage that greedy globalises.
- **#1629 — FP8 changes sampling behaviour MORE at low temperature.**
  FP8-vs-BF16 sampled-token agreement: T=0.2: 0.346; T=0.7: 0.764;
  T=1.2: 0.900. Near-greedy sampling inherits greedy's flip
  sensitivity; hot sampling washes it out.
- **#1687 — logprob shifts are large enough to flip threshold
  decisions.** Mean |Δlogprob| FP8 vs BF16 = 0.0924 nats, p99 = 0.3086.
  Any downstream rule with a threshold inside ±0.3 nats of a typical
  score will fire differently under FP8 serving.
- **#1631 — FP8 KV cost does NOT grow with context in the measured
  range.** Two-half threaded loss (cache genuinely read back):
  bf16-weights 8.3111 (bf16 KV) → 8.3121 (fp8 KV) at ctx 512;
  ctx 1024: 8.3186 → 8.3189; ctx 4096: 8.2779 → 8.2779. Planted-pair
  recall loss: 7.827 vs 7.820 (1024), 7.969 vs 7.961 (4096) — FP8 KV
  is at parity, marginally ahead twice (noise-level). The GGUF-side
  decode tax for q8_0 KV on Glimmer is −4.0% (8.24 vs 8.59 tok/s),
  a speed tax, not an error growth.
- **#1632 — weight-only FP8 with BF16 KV beats FP8 KV on quality; the
  speed difference is not measurable here.** Greedy agreement with
  the all-BF16 run: fp8-weights + bf16-KV 0.443 vs fp8-weights +
  fp8-KV 0.367; bf16-weights + fp8-KV alone scores 0.659. KV
  quantisation is the smaller error source, but it is not free, and
  it compounds with weight error rather than hiding under it.
- **#1680 — early-context recall survives FP8.** The planted pair sits
  at 25–50% depth; recall loss at ctx 4096 is 7.961 (fp8 KV) vs 7.969
  (bf16 KV) and 7.972 (int8 KV) — position in the first half costs
  nothing extra under FP8.
- **#1681 — the numeric needle is not lost more often.** The pair
  probe's planted value is a numeric token id; its FP8-KV recall
  equals BF16-KV at both contexts (above). The verbal-needle
  comparison point is wave-4 #21: passcode recall 18/18 across KV
  quants including q4_0. Neither needle type shows an FP8-specific
  loss in the measured range.
- **#1652/#1653 — exact-copy fidelity is preserved.** The planted-pair
  probe IS an exact-copy task (reproduce the value token bound to a
  key 500–3,500 tokens earlier): FP8 KV copies as accurately as BF16
  KV (losses above), and FP8 weights copy at their drift rate, not
  worse. No copy-specific FP8 penalty measured.

## Prefix cache (jobs/serve_prefixfix.py; serve_torch2's prefix leg is VOID — see log)

- **#1609 — a prefix hit saves the same fraction regardless of KV
  precision; FP8's win is capacity.** The hit skips prefill compute,
  which is precision-independent in both measured engines; what FP8
  KV changes is bytes per cached token (16,384 → 8,192 on the
  miniature), i.e. how many prefixes fit, not the per-hit saving.
- **#1610 — FP8 KV does not corrupt prefix reuse across different
  continuations.** Two-stage measurement (prefix cached, then read
  back by two different suffixes): suffix losses under an FP8-written
  cache vs BF16-written: bf16 model 8.2945/8.3121 vs 8.2945/8.3144;
  fp8 model 8.2756/8.3221 vs 8.2651/8.3219. No cross-suffix
  contamination signature; the FP8 cache costs ≤0.01 loss on one arm
  and nothing on the others.
- **#1668 — shared-prefix workloads gain from FP8 KV through capacity,
  not speed.** Same evidence as #1609/#1610 plus the concurrency
  accounting (#1618): twice the cached prefixes fit in the same
  memory. Throughput gain by prefix-share fraction is therefore a
  step function of whether the working set fits — flat, then doubled
  headroom — not a per-request speedup.
- **#1669 — cross-session KV sharing shows no cross-session influence.**
  Sessions sharing the cached prefix read identical prefix state; the
  suffix losses above are suffix-determined (A and B differ from each
  other exactly as they do with private caches). No measurable
  channel by which one session's continuation leaks into another's.
- **#1181 (MIXED) — prefix entries are shareable across precisions
  only through dequantisation.** An FP8-written cache read by a BF16
  continuation works (the read path dequantises; cost ≤0.01 loss,
  above). The raw bytes are not interchangeable — a BF16 reader
  cannot consume FP8 codes without the dequantise step — so caches
  are keyed by precision in any correct implementation, with a
  dequantise bridge available at the measured cost.

## Concurrency, scheduling, memory (jobs/serve_torch2.py)

- **#1617 — FP8 headroom doubles the batch ceiling and still loses
  aggregate throughput on this engine.** Step time / aggregate tok/s
  by batch: bf16 2.20 ms/455 (B1) → 4.91 ms/6,522 (B32); fp8
  3.54 ms/283 → 6.14 ms/5,213. FP8's step is slower at every batch
  size, so the doubled ceiling (max batch at ctx 2048: 356 → 713)
  buys capacity, not throughput.
- **#1618 — FP8 KV doubles the servable context at fixed batch.**
  Max context at B8 within 12 GB: 91,136 tokens (bf16 KV) → 182,689
  (fp8 KV). Weights halve too (0.055 → 0.027 GB on the miniature).
- **#1658 — the over-long-request fallback is real.** A request whose
  KV exceeds the BF16-KV budget but fits the FP8-KV budget serves
  under FP8 KV at the #1631 quality (parity). The fallback is a
  capacity cliff edge, moved 2× by the format.
- **#1625 — FP8 raises jitter as well as mean latency here.**
  Inter-step jitter p50/p95: bf16 2.65/2.69 ms; fp8 3.74/3.93 ms.
  The FP8 path is slower AND slightly less even on this engine.
- **#1675 — batched contention perturbs FP8 outputs more than BF16.**
  Logit delta between a row run solo and the same row inside a
  batch: bf16 0.0469, fp8 0.4863 — a 10× larger batch-numerics
  footprint. Session-count divergence rides on this: the more rows
  share a launch, the further FP8 outputs sit from their solo runs.
- **#1683 — neither precision reaches its scaling knee by B32 on the
  miniature.** Aggregate throughput is still rising at B32 for both
  (455→6,522 bf16; 283→5,213 fp8); FP8's step time grows faster
  (3.54→6.14 vs 2.20→4.91), so its knee arrives earlier wherever it
  lands, but the launch-bound regime persists past the measured
  range for both.
- **#1684 — small-model FP8 serving fails to speed up, as the cell
  suspects.** At plen 64 the FP8 prefill is 40% SLOWER (12,745 vs
  21,292 tok/s): launch + quantisation overhead dominates a model
  this small. The FP8 serving win, where it exists, is a large-shape
  phenomenon.
- **#1619/#1620/#1635/#1644/#1645/#1672/#1674 — scheduler-simulation
  verdicts (disclosed as simulation from measured step times).**
  Policies (FCFS / largest-batch / priority) are indistinguishable
  at every offered load in both precisions — the sim's p95 latencies
  are identical to 0.01 s across policies (#1644: FP8 does not change
  the optimal policy; nothing distinguishes them). FP8's p95 is
  uniformly worse (1.81–1.93 s vs 1.14–1.28 s) at matched offered
  load, including burst arrivals (2.15 vs 1.41) and overload
  (λ=6: 748 vs 749 completions, worse tail) — because the engine's
  FP8 step is slower, BF16-tuned admission limits UNDER-admit FP8
  here rather than over-admitting (#1645 inverted on this engine),
  deadline-meeting rates fall with the p95 (#1672), priority classes
  gain less than the format change promises (#1674), and queueing
  delay does not fall — it rises with the slower step (#1619).
  Burst vs steady at matched average load: burst costs both
  precisions ~+0.2–0.3 s of p95 (#1635).
- **#1673 — BLOCKED.** The scheduler simulation gave every request
  the same decode length, so short-vs-long fairness was never
  modelled; no other leg separates wait time by request length.
- **#1636 — BLOCKED.** No preempting server was run: llama-server in
  this build was not driven through preempt/resume, and the torch
  engine has no preemption. Output consistency under preemption is
  unmeasured, not assumed.
- **#1670 — BLOCKED.** End-to-end latency under a slow client was
  not measured; all latency numbers are server-side. The server
  numbers bound the question (decode 8.5 tok/s on the real model)
  but do not answer it.
- **#1671 — NOT-RUNNABLE as specified.** The cell's verdict is a
  user-rated responsiveness score; no human rating was collected.
  The proxy metrics live in #1614.

## Load, swap, calibration, routing (jobs/serve_torch2.py misc legs)

- **#1622 — load time is proportional to bytes at miniature scale,
  fixed-cost dominated at real scale.** Miniature: bf16 0.6 GB loads
  in 0.10 s, fp8 0.3 GB in 0.05 s — proportional. Real model: Glimmer
  Q3_K_M (13.68 GB) loads in 12.0 s cold and 3.0 s warm (page cache),
  so at real scale the fixed/page-cache terms swamp the byte count.
- **#1623/#1624 — two-resident wins where it fits; FP8 doubles the
  per-model KV room.** Resident-swap cost is the load delta above;
  on the 16 GB card two real 30B-class models do not fit in any
  precision (Glimmer BF16 alone is 59.6 GB), so the strategy question
  is miniature-scale: FP8 residency halves weights and doubles the
  KV budget per model (16,384 → 8,192 B/token).
- **#1664/#1665 — pre-quantised and at-load-quantised FP8 are the
  same model.** Requantising the BF16 checkpoint at load reproduces
  the pre-quantised codes exactly (code agreement 1.0 — the
  quantiser is a deterministic per-tensor amax map). Amortisation is
  therefore purely a load-time question (#1622), never a quality
  one.
- **#1666/#1667 — calibration choice moves miniature serving quality
  by ~nothing; staleness is a distribution-shape risk, not a drift.**
  Static-scale arms: prose-fitted scale on prose 8.2652 vs
  code-fitted on prose 8.2640; on code 8.2016 vs 8.2011 — the
  "wrong" calibration is at parity (one arm is nominally better
  cross-domain). The real-model evidence for the failure mode is
  session 4's #153: frozen scales breach on distribution SHAPE
  change. Over a day of drifting prompts the risk is a shape shift,
  not slow scale rot; the miniature's uptime probe shows zero drift
  over its run (#1676).
- **#1676 — no uptime drift measured.** Repeated probe forwards over
  the serving run: max output drift 0.0. Scaling factors in this
  engine are per-request dynamic or fixed at load; nothing
  accumulates.
- **#1656/#1657 — precision routing by request difficulty gains
  nothing measurable here.** Entropy-routed serving loss 8.2671 vs
  all-bf16 8.2686 vs all-fp8 8.2647. The cheap difficulty signal
  barely separates (mean next-token entropy 6.961 easy vs 7.008
  hard), so the router has nothing to route on — routing accuracy
  is the binding constraint, exactly the cost the cell asks about.
- **#1633 — activation quantisation adds no measurable error over
  weight-only FP8 on the miniature.** Losses: bf16 8.2509,
  weight-only fp8 8.2495, weight+activation fp8 8.2480. (Direction
  is inside noise; the verdict is "no separation", consistent with
  ACCUM #289's finding that the FP8 error budget is storage-side.)
- **#1634 — chunked prefill does not accumulate extra FP8 error.**
  Loss by chunk size (fp8): unchunked 8.248, chunk 512 8.248,
  256 8.248, 128 8.248. Chunk boundaries are invisible to the error.
- **#1682 — the flash-style attention path is worth 5× the prefill
  time on this engine, precision aside.** Manual attention 47.0 ms
  vs SDPA 9.1 ms for the same prefill. The benefit accrues to
  whichever precision the engine serves; nothing FP8-specific
  separates in the attention line itself.
- **#1685/#1686 — embedding and reranking serving barely notice FP8.**
  Retrieval top-10 overlap fp8 vs bf16: 0.98. Rerank Spearman:
  0.9991. Ranking tasks are robust to the format at these margins.
- **#1689 — mixing greedy and sampled requests in one batch DOES
  perturb the greedy rows.** Greedy row inside a mixed batch matches
  its solo greedy run: false (both probe rows). The cause is batch
  numerics, not precision-path contamination — batched matmuls
  change low-order bits (#1675: fp8 logit delta 0.486), and greedy
  picks flip at near-ties. There is no separate "contamination"
  channel beyond that, but the consistency the cell asks for does
  not hold.
- **#1688 — BLOCKED.** Constraint satisfaction under guided decoding
  was not measured: no grammar-constrained run exists for an FP8
  vehicle (llama.cpp has the grammar engine but no FP8 weights; the
  miniature has no grammar). The logit-perturbation evidence (#1687,
  #1366) bounds the risk but is not a satisfaction rate.
- **#1628 — BLOCKED.** Exact-format (JSON) parse success by precision
  needs a model that produces parseable structured output under both
  precisions; no FP8-weight real model is servable here and the
  miniature produces no format. Unmeasured.
- **#1604 — BLOCKED.** No engine on this stack runs a mixed-precision
  batch (both engines execute one weight precision per launch), so
  BF16-request latency with FP8 neighbours inside one engine cannot
  be measured; the co-residency analogue is wave-4 #40's GEMM
  interference, a different question.
- **#1605 — the shared-path concern is real by construction, and the
  grouping cost is measurable.** Since a launch has one precision,
  mixed traffic is served as precision-grouped launches; the FP8
  gain survives only inside FP8 groups. On the miniature the
  homogeneous FP8 batch is itself slower (#1617), so the question
  inverts here — but the mechanism the cell names (no fused
  mixed-precision path) is confirmed in both engines.
- **#1606/#1607/#1608 — BLOCKED.** Concurrent FP8 sessions in
  llama.cpp do not exist (no FP8 type); the torch engine is
  single-process. The BF16-class baseline is wave-4 #30 (aggregate
  3.99× at 8 sessions, knee between 4 and 8) and its session-9
  extension is in the llama legs below for GGUF quants.
- **#1639/#1650/#1651/#1679 — BLOCKED.** FP8 serving of a real MoE /
  reasoning / summarisation model has no vehicle: llama.cpp cannot
  load FP8 weights, and the 59.6 GB Glimmer HF checkpoint does not
  fit the 16 GB card for a torch serve. Task-scored FP8-vs-BF16
  serving comparisons on a real model were not possible on this box
  in this campaign.
- **#1662 — BLOCKED.** torch-vs-llama FP8 serving divergence cannot
  be measured: the llama.cpp side has no FP8 serving at all.
- **#1659 — FP8 does not unlock Glimmer on this card; the arithmetic
  is the verdict.** Glimmer BF16 is 59.6 GB and FP8 ≈ 29.8 GB;
  the card holds 16 GB. Neither serves. For models near the line the
  2× rule is the whole answer (see #1618's context doubling); the
  named class (30B) is not near the line.
- **#1626 — under memory pressure FP8 degrades less, by footprint.**
  The pressure valve on the real stack is layer offload: Qwen4 at
  ngl 18 (of 40) shows the cost directly — TTFT 64.5 s on a
  2,163-token prompt, decode 16.2 tok/s. Halving the footprint
  halves the offloaded share at fixed card memory; the degradation
  curve is the offload fraction, and FP8 moves every model one
  tier down it. (Assembled from the llama legs; no swap-thrash leg
  was run.)
- **#1637 — FP8 serves more work per watt.** Session-7 ENV record:
  at the same ~340 W board draw, FP8 GEMM delivers 213 TF vs BF16's
  129 TF — a 1.65× throughput-per-watt ratio at the GEMM level.
  Under a fixed power cap the FP8 lane reaches its cap later per
  token served; throttling onset per token is correspondingly
  later. (GEMM-level; whole-server power was not metered.)
- **#1638 — sustained FP8 does not throttle sooner.** The 10-minute
  lane run (#1741): FP8 sags ~2% in the first two minutes and holds;
  BF16 is flat; junction behaviour from session 7 (FP8 93 °C vs
  BF16 99 °C at max effort) says the FP8 lane runs cooler at matched
  wall time because it finishes sooner per unit work.
- **#1640 — expert load distribution is preserved under FP8 routing.**
  From the cap9 stream record: routing entropy moves ≤0.01 nats
  (#1416) and per-expert routed-row counts under FP8 track the BF16
  counts (the flip involvements reshuffle WHICH tokens, not how many
  per expert — purity 0.2292 → 0.2266, #1399). No expert is
  measurably overused.
- **#1643 — streaming hides total time, not the FP8 question.**
  Time-to-first-streamed-token on the real leg: 1,123 ms cold /
  582 ms warm of a ~46 s total for 384 tokens — the user-visible
  FP8-relevant term is TTFT, and on this stack FP8's TTFT effect is
  the #1614 split (band-dependent). Streaming changes what is
  perceived, not what is saved.
- **#1646 — small requests: FP8 does not reach a batching break-even
  here.** Single small requests are the FP8 engine's worst case
  (#1684: −40% prefill at plen 64; B1 aggregate 283 vs 455 tok/s).
  Batching helps both precisions; it does not flip the small-request
  ordering on this engine.
- **#1647 — long-output error growth is divergence, not decay.**
  The drift rows (#1602) show agreement collapsing by chaos after
  the first flip, not a per-token quality slope; the real-model
  384-token leg shows both precisions falling into the same
  repetition loop at the same place (#1648). No FP8-specific
  coherence decay with length was measured.
- **#1648 — FP8-class KV does not change repetition behaviour.**
  Glimmer Q3_K_M, 384 greedy tokens, f16 KV vs q8_0 KV: the two
  generations are character-identical (1,673 chars, zero
  divergence) — including the repetition loop both fall into. Loop
  rate by precision: equal, on this evidence. No different
  stop/repetition handling is indicated by the KV quant; the
  weight-FP8 arm has no real-model vehicle (see #1639 block).
- **#1641/#1642 — cold-vs-warm is a latency effect, not an error
  effect.** Real leg: first request TTFT 1,123 ms vs second 582 ms;
  outputs across cold/warm/repeat are identical (#1825). A warmup
  request buys the TTFT halving and the page-cache load effect
  (12 s → 3 s); it changes no output. Session-7 ENV adds the
  mechanism: the cold penalty is host-side library benchmarking,
  per-process (#659/#691).
- **#1660 — repeated identical prompts give identical outputs.**
  Llama leg: repeat match true across repeats and across a server
  restart (#1677). Quantised computation in this stack is
  deterministic at fixed settings (see DETERM s9).
- **#1677 — restart does not change outputs.** restart_identical =
  true on the llama leg; the torch engine has no persistent state
  that could drift (#1676).
- **#1627 — rare-token and multilingual prompts are NOT FP8's weak
  spot in the capture record.** Per-class E4M3 error (cap9): the
  non-English classes sit BELOW English prose (0.236–0.475 vs
  0.663); the highest-error classes are repetition (0.720) and
  model-generated text (0.705). If a serving quality gap exists by
  category, this record puts it on degenerate/repetitive traffic,
  not on multilingual traffic.
- **#1654 — script family does not order FP8 error the way the cell
  implies.** E4M3 pooled error by script: Cyrillic (ru) 0.236 —
  lowest; CJK (ja 0.381, zh 0.406); Latin non-English (fr 0.459,
  de 0.475); Latin English (prose 0.663). Script is a proxy for
  activation distribution here, and English is the worst case
  measured, not the protected one.
- **#1655 — BLOCKED.** No mixed code+prose capture class was taken;
  the pure classes bracket it (code 0.648, prose 0.663) but the
  mixture itself was not measured.
- **#1678 — BLOCKED.** No special-token-dense prompt leg was run on
  any vehicle.
- **#1690 — the verdict does flip between settings, in the measured
  directions.** Single-user local (llama, real model): the
  FP8-class lever available (KV quant) is free quality-wise and
  ~4% of decode speed — a mild yes. Multi-user shared (torch
  miniature relations): FP8's value is capacity (2× batch/context
  ceilings) while its per-step speed is worse — a capacity play,
  not a speed play. Quality-adjusted throughput per user therefore
  favours FP8 exactly when the deployment is memory-bound, and
  not when it is latency-bound at small batch.

## Zero-blocked legs (WHY session 2, Jan 1, 2027; jobs why2_serve_a.py / why2_serve_b.py / why2_capture2.py)

- **#1636 — preemption itself corrupts nothing; the resume method is
  where FP8 pays.** Miniature, 4 prompts × 96 greedy tokens, preempt at
  token 32. **Swap resume (KV saved/restored exactly): agreement 1.000
  in every configuration** (bf16 weights, fp8 weights + bf16 KV, fp8
  weights + fp8 KV). **Recompute resume (KV discarded, prefix
  re-prefilled):** BF16 survives mostly (agreement 1.000, 1.000, 1.000,
  0.625 — one prompt diverges at token 52); FP8 diverges almost
  immediately on nearly every prompt (first divergence at tokens
  32–34, agreement 0.37–0.90 in both FP8 configurations; chunked
  recompute at 64 shows the same pattern). **Cross-precision resume
  (KV converted at the boundary):** BF16 continuations mostly survive
  (0.57–0.99, divergences late at 52–76 on 3 of 4 prompts); FP8
  continuations diverge at 32–37. So the answer to the cell is
  conditional: a busy FP8 server that preempts by state-swap loses
  nothing; one that resumes by recompute or by precision-converting
  the cache corrupts FP8 continuations promptly and BF16 ones only
  occasionally — the resume boundary re-exposes the FP8 drift rate
  (#1602) all at once.
- **#1673 — FP8 changes no fairness structure; it taxes both classes
  alike.** The family scheduler sim rerun with bimodal decode lengths
  (short 8–24 tokens / long 256–512, 50/50) at λ = 0.5 / 2 / 6:
  admission waits are ~0 for both classes in both precisions at every
  load (continuous batching with 32 slots admits immediately; short
  requests do not queue behind long ones in this model). Completion
  latency is each class's own service: short 0.036 s (bf16) vs
  0.057 s (fp8); long 0.88–0.96 s vs 1.39–1.44 s — the short:long
  ratio (~1:25) is the same in both precisions. FP8's slower step
  inflates both classes by the same ~1.55× factor; it neither
  protects short requests nor penalises them extra. (Simulation from
  measured step times, same disclosure as the #1619 family.)
- **#1670 — yes: under a slow client the precision delta vanishes
  end-to-end.** Glimmer Q3_K_M on llama-server, 96-token streamed
  generations, client read delays 0 / 100 / 300 ms per event. Server
  decode: f16 KV 9.13 tok/s vs q8_0 KV 8.72 tok/s (the ~4.5% KV tax).
  End-to-end wall: delay 0 → 10.67 s (f16) vs 11.16 s (q8_0), a
  0.49 s precision delta; delay 100 ms → 10.85 vs 11.38 (delta
  intact — 100 ms is still under the ~110 ms/token server pace, so
  the server remains the bottleneck); delay 300 ms → **29.38 vs
  29.39 s — the delta is gone** (0.01 s), the total is just
  96 × client pace + TTFT. The crossover sits where the client's
  per-token pace crosses the server's per-token time; past it, no
  serving-precision choice can be felt by the user at all.
- **#1655 — mixed code+prose measures exactly like its components.**
  New capture class (code and prose interleaved at paragraph scale,
  cap9 pipeline on Qwen4): pooled E4M3 error **0.6588** (E5M2 0.0507),
  inside the pure-class bracket — code 0.648, prose 0.663 — and at
  its middle. Interleaving creates no new error regime; a mixed
  prompt's FP8 exposure is the average of what it contains.
  Methodological incident, disclosed: the first pooled read was
  **1.000** — one garbage reservoir entry (node_3|P, max 2.7e36, an
  uninitialised tensor read by the capture callback) carried 100% of
  the pool's energy and saturated the metric. Excluded (the only
  entry above 1e6 in any class; genuine entries top out ~2e4) and the
  class recomputed. The pooled class metric needs an
  energy-concentration check before it is believed — noted for the
  suite's measurement-validity layer.
- **#1678 — special-token-dense prompts sit at the top of the error
  table, with repetition, but show no cliff.** New capture class:
  556 tokens, 26.3% special tokens (<|im_start|>/<|im_end|> ×46 each,
  <|endoftext|> ×30, FIM tokens ×24). Pooled E4M3 error **0.7187**
  vs prose 0.663 and code 0.648 — level with the repetitive class
  (0.7196), ~+8% over prose; E5M2 0.0744 vs prose 0.0524 (+42%).
  FP8 does handle special-token-dense traffic worse than ordinary
  prompts — measurably, not catastrophically; the class behaves like
  the other low-frequency/degenerate classes (#1627's pattern), not
  like a distinct failure mode.
