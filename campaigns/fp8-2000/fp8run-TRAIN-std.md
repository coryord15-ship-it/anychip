# FP8-2000 TRAIN family — session-8 standard remainder (79 of 105 cells)

Vehicles: jobs/train_sim1.py / train_sim2.py / train_sim3.py (numpy miniature
training loop: 2-layer MLP, 8-class Gaussian mixture with label noise,
switchable FP8 points, all quantisation via the verified bulk quantiser) +
jobs/train_gpu1.py (GPU step timing). **All loss numbers are miniature-scale
evidence** — the loop is a mechanism probe, not a model. Several pre-written
notes were wrong against their own numbers (#1503, #1528/#1529, #1540,
#1576/#1577) and are corrected here. #1580 flipped BLOCKED (Unsloth not on
this box). 25 cells stay QUEUED with annotations (stateful-harness and
model-fine-tune work).

## Headlines

- **Adam's second moment cannot live in FP8** (#1495/#1496): first moment in
  FP8 is free (0.3026 vs BF16 0.3041); second moment in per-tensor FP8
  DIVERGES (NaN), and per-channel FP8 still diverges (final loss 24.0 vs
  0.30). v enters every step size through a square root; quantising it
  per-tensor rounds small v's to zero and explodes the step. This is the
  single hardest failure in the TRAIN family.
- **Pure FP8 master weights tie short runs and lose long ones** (#1497/
  #1498): 1,200 steps 0.3029 vs 0.3041 (tie); 3,600 steps 0.3038 vs 0.2901 —
  the FP8-master curve plateaus ~0.30 while FP32 keeps descending. The
  mechanism is update swamping (MOE #1395: sub-0.1-step updates round away
  52% of the time). **Stochastic rounding is the fix** (#1502/#1503/#1504):
  SR storage beats RNE at every LR tested, most at low LR (0.295 vs 1.42 at
  lr 0.002, where RNE storage effectively stops learning), and keeps
  improving on long runs where RNE is stuck (0.2955 vs 0.3038).
- **There is no native FP8 training path on this stack, and the emulation
  loses** (#1536/#1537/#1538, GPU): _scaled_mm has no autograd (ERR #789);
  the straight-through emulated step (cast every operand per step + BF16
  twin for gradients) runs 0.57×/0.51×/0.13× the BF16 step at widths
  1024/2048/4096 — the disadvantage grows with width because the B-operand
  cast/transpose path hits the FP8 repack pathology (LANE #1803). Any FP8
  training-speed claim for this box today is a claim about an emulation
  that is slower than BF16.
- **Almost everything else is below the miniature's noise floor** — and that
  is itself the family-level finding. Forward-vs-backward placement (#1491:
  fwd +0.0027, bwd −0.0036), both-points compounding (#1492: no
  super-additivity), gradient format e4m3-vs-e5m2 (#1493: tie), batch size
  (#1521), optimizer choice (#1547), eps (#1548), width (#1570: FP8-forward
  marginally BETTER at all widths — regularisation-level noise), LoRA
  adapters (#1523: +0.002; #1524 mirror +0.001; #1526 grads tie), loss-path
  precision (#1566: free), calibration of the trained model (#1572: ECE
  0.0342 vs 0.0350) — all within noise of BF16. At miniature scale, FP8
  training is benign except where storage swamping or Adam-v is involved.
- **Weight averaging across independent FP8 runs fails for symmetry
  reasons, not grid reasons** (#1576/#1577, corrected): averaged loss 0.813
  vs individuals 0.286/0.292 — the two runs sit in different hidden-unit
  permutation basins; the pre-written grid explanation was wrong. The
  same-trajectory averaging question was not measured.
- **LoRA merged weights diverge even when quality doesn't** (#1527): the
  merged model after FP8-stored adapter training differs from the
  BF16-stored one by 0.203 relative — same loss (0.3279 vs 0.3259),
  different weights. Rank does not monotonically compensate (#1525: rank 2
  0.574, rank 8 0.328, rank 32 0.391).

## Selected per-cell verdicts

- #1508 embedding gradients: per-element error equals dense gradients
  (0.0265); untouched rows stay exact. Sparsity is not the problem; shared
  scales on bursty rows are (cf. MODEL #1456).
- #1528/#1529 weight decay (corrected): FP32+decay norm 9.63; FP8-RNE 10.84
  (decay under-applied — sub-step shrinkage vanishes); FP8-SR 11.30 — SR
  restores per-weight shrinkage in expectation but its variance inflates
  the global norm past even RNE. Neither reproduces FP32 decay.
- #1540/#1541 gradient averaging (corrected): the comparison is dominated
  by sampling noise (single-rank error 0.97 vs a 2048-sample reference is
  mostly the 512-sample estimate itself); quantisation noise is not the
  binding term at these sizes. Communication-only FP8 inherits that
  reading: its cost is small next to ordinary sampling noise.
- #1549/#1550 gradient bias: mean error −2.4e-6 against mean |g| 2.2e-3;
  error correlates 0.18 with gradient magnitude (proportional noise);
  52.1% of errors point toward zero — ordinary rounding shrinkage, no
  directional push.
- #1551 granularity in training: per-channel forward weights 0.0161 vs
  per-tensor 0.0255.
- #1583/#1584 activation storage: FP8-stored activations cost gradient
  error 0.0135–0.0141, about half the weight-storage figure (0.0285) —
  activations are the cheaper thing to store in FP8.
- #1499/#1500/#1501 loss scaling: gradient amax is stable within ~2.4×
  (p5–p95) at a trained point with drift ratio 1.39; overflow share is 0 at
  loss scales 100–1000 and 0.29% at 10,000 — clipping does hide overflow
  by construction. #1507/#1518/#1519 assembled from the SCALE/CALIB record.
- #1510/#1511/#1568/#1569 phase structure: the forward-FP8 gap is set by
  step 200 (0.0031) and persists (0.0042 at 2,400) — an early-set
  asymptote, not a late-training creation and not closed by longer runs.
- #1543/#1542 serving after FP8 training: serve errors 0.0289 (FP8-trained)
  vs 0.0297 (BF16-trained) — FP8 training neither hardens nor softens
  weights for FP8 serving. #1599/#1600: FP8-trained minimum is marginally
  sharper (1.36e-4 vs 1.15e-4) but serving survival is equal — sharpness
  at this scale does not predict it (n=2, stated weak).
- #1533 activation outliers do not grow over training (amax/p99 1.94 →
  1.91 → 2.01). #1597: weight quantisation error is a fixed function of
  the weights — perfectly correlated across steps until weights cross grid
  boundaries; gradient errors decorrelate per batch. #1598: ±2% scale
  jitter does not decorrelate usefully (0.3157 vs 0.3029 — slightly worse).
- #1561 (assembled from MOE #1417/#1391): keeping the router exact recovers
  ~all routing-side damage at inference; the training analogue inherits
  that asymmetry. #1564 (assembled from ATTN #1284/#1285): scores-before-
  softmax is the expensive place in training too — same fixture ordering.
- #1539/#1581/#1582 memory accounting: FP8 states cut static footprint
  from ~16 to ~9–10 bytes/param; a 7B still does not fit 16 GB (~35 GB
  even with FP8 optimizer states); at the sizes that do fit, activation
  memory becomes the binding limit.
- #1587/#1588 nulls: no loss spikes or sudden degradations occurred in any
  miniature run, including lr 0.06–0.08 arms — spike-prediction and
  validation-frequency questions have no events to work with at this scale.
