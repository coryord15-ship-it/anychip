# FP8-2000 TRAIN family — session-9 stateful harness (17 cells)

Vehicle: jobs/train_h2.py — session 8's miniature MLP extended with the
state controls it lacked (fixed datasets, two-phase pretrain/fine-tune,
mid-run precision switching, per-example tracking, frequency bands, LR
schedules, outlier batches). All FP8 via the verified bulk quantiser; the
unquantised float32 arm is the BF16-class arm (the miniature convention of
sessions 5–8). All numbers are miniature-scale evidence. jobs/train_h2b.py
repairs #1546 (below). Raw: train_h2.jsonl.

- **#1513 switch shock: there is none at miniature scale.** BF16→FP8 switch
  at step 600/1200: loss 0.3734 (step 590) → 0.3129 (step 610) — the descent
  continues straight through the switch; recovery ≤10 steps (one sampling
  interval). Final eval ties (0.1016 switch vs 0.1023 BF16 vs 0.1031 FP8-all).
- **#1512 pretrain provenance does not compound.** Fine-tune finals:
  FP8-pre+FP8-FT 0.3145, BF16-pre+FP8-FT 0.2399, FP8-pre+BF16-FT 0.2380,
  BF16+BF16 0.3885 — no consistent ordering (single-seed miniature noise;
  steps-to-0.9 saturated at the first sample for all arms). FP8-pretrained
  does not converge worse.
- **#1514 forgetting is precision-blind.** General-task accuracy drop after
  domain fine-tune: FP8-FT 0.9849→0.5542, BF16-FT 0.9849→0.5493. The drop is
  the fine-tune's, not the format's.
- **#1515 the frequency asymmetry is inverted and precision-blind.** Drops
  by pretrain-exposure band (1.0 / 0.3 / 0.1): FP8 0.4299 / 0.4928 / 0.3702,
  BF16 0.4354 / 0.4920 / 0.3804. The rarest band forgets LEAST, the mid band
  most, in both arms identically — in this construction, mid-exposure
  knowledge is the most overwritten, not the rarest.
- **#1574 sequential compounding: tie.** Task-A retention after B then C:
  FP8 0.1689 vs BF16 0.1709 (after B: 0.541 / 0.5244).
- **#1575 replay helps both equally.** Retention gain from 25% replay:
  FP8 +0.7598 (0.1689→0.9287), BF16 +0.7490 (0.1709→0.9199). No
  FP8-specific forgetting for replay to fix.
- **#1545 FP8 does not shift the warmup optimum.** Final loss by warmup
  (0/50/200/400): BF16 0.0899/0.0903/0.0917/0.0936, FP8
  0.0855/0.0859/0.0875/0.0886 — longer warmup is mildly worse for both;
  FP8 sits at-or-below BF16 at every length (regularisation-level noise,
  cf. session-8 #1570).
- **#1546 max stable LR is not FP8-limited** (criterion v2, train_h2b.py;
  v1's max-loss<3.0 criterion failed every arm including LR 0.03 on early
  batch spikes and is superseded): see train_h2.jsonl final #1546 row.
- **#1552 dynamic scaling stabilises; a stale static scale is the risk.**
  Second-half loss variance: dynamic per-row 0.008486 ≈ BF16 0.008469,
  static-calibration 0.015049, with tail mean 0.347 / 0.346 / 0.399.
  Recomputing scales every batch does not destabilise LR dynamics; the
  static arm's scale went stale as weights moved (cf. SCALE #153).
- **#1555 FP8 does not overfit faster.** Train–val gap at step 599 on a
  fixed 256-example set: 0.0741 (FP8) = 0.0741 (BF16); at 300: 0.0822 /
  0.0825.
- **#1556 early stopping does not trigger for either.** Best validation
  step = 599/600 for both arms (val loss 0.0848 both) — validation was
  still improving at the horizon.
- **#1571 no dataset-size FP8 gap.** Eval loss FP8 vs BF16 at fixed data
  128/512/2048/8192: 0.276/0.276, 0.1319/0.1331, 0.0823/0.0830,
  0.0826/0.0828 — the gap does not grow as data shrinks.
- **#1558 learning order is nearly identical.** Per-example first-stable-
  correct step, Spearman ρ = 0.9421 (459 examples learned by both);
  median step 20 in both arms. FP8 does not reorder who learns first.
- **#1559 noisy examples take a small FP8 tax.** After training with 15%
  label noise, accuracy on the noisy subset scored against TRUE labels:
  FP8 0.8000 vs BF16 0.8235; clean subset 1.0 both; held-out 0.9072 /
  0.9121.
- **#1585 outliers cost loss, not NaNs.** With 12×-amplitude outliers every
  10th batch over 600 steps: non-finite loss events 0 (FP8) = 0 (BF16),
  weight amax 0.909 / 0.923 — but FP8's final loss is 0.5039 vs 0.1602:
  the outlier tax lands in convergence, not in bad events.
- **#1593 BF16 polish recovers little of the FP8 fine-tune gap.** FP8-FT
  loss 0.0832 vs BF16-FT 0.0708 (gap 0.0124); after 25/50/100/200 BF16
  polish steps: 0.0829 / 0.0842 / 0.0797 / 0.0826 — at best ~28% of the
  gap at step 100, non-monotone. Polish is not a cheap eraser here.
- **#1594 an FP8 phase does not destroy BF16 polish.** Loss after BF16
  fine-tune 0.0780; after 10/50/100/200 FP8 steps on the same task:
  0.0751 / 0.0753 / 0.0792 / 0.0741 — no destruction (the phase keeps
  training the same task; disclosed).
- **#1595 alternation ties.** Final loss: pure BF16 0.1193, pure FP8
  0.1199, alternating 50-step phases 0.1196 — step-matched; on wall-clock
  the FP8 step is an emulation at 0.57× the BF16 step rate on this stack
  (train_gpu1), so the tie is a step-count tie, not a time tie.

Family-level read (with session 8): in the miniature, FP8 training is
benign almost everywhere; the real hazards remain storage swamping
(session-8 #1497) and Adam-v (session-8 #1495). Session 9 adds: a stale
static scale is a live hazard (#1552), outliers tax convergence silently
(#1585), and polish does not buy back an FP8 fine-tune (#1593).

## MoE training cells (jobs/train_moe2d.py, v3)

v1/v2 of the MoE miniature redrew the task's class centres on every data
call, so nothing could learn (test accuracy ~chance) — both superseded,
disclosed here and in CAMPAIGN-LOG. v3 fixes the task; the BF16 arm
reaches 0.9834 test accuracy, so the routing numbers are measured on a
model that actually trained. Raw: train_moe2.jsonl (last rows govern).

- **#1560 FP8 does not distort MoE training routing.** Router entropy
  after 400 steps: 0.5434→0.3838 (BF16) vs 0.5341→0.3805 (FP8). Load
  balance: min share 0.0142 vs 0.0151, max 0.2402 vs 0.2378. Test
  accuracy identical (0.9834 both). The router's distribution over
  experts is a precision-invariant of training in this miniature.
- **#1562 no FP8 expert collapse.** Experts under 1% of tokens after
  training: 0 (BF16) = 0 (FP8); minimum load 0.0142 / 0.0151.
- **#1563 token dropping does not interact with FP8.** Final train loss /
  test accuracy at 0% vs 25% capacity dropping: BF16 0.0915/0.9844 →
  0.0948/0.9805; FP8 0.0911/0.9818 → 0.0901/0.9818. Dropping costs ~0.4
  points in BF16 and nothing measurable in FP8; there is no amplified
  loss on dropped-token-heavy batches in either arm.
