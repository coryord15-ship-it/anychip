# FP8-2000 CALIB family — session-8 standard remainder (6 of 10 cells)

Vehicles: jobs/calib_std1.py (PC: training-drift simulations + real-capture
transfer/staleness) and jobs/calib_1066fix.py (per-class staleness repair —
the first #1066 run pooled all tensor classes into one amax and produced a
0.80-error artifact; discarded, repaired run below).

- #1044 staleness during training: at a random-walk drift of σ=0.002/step,
  frozen scales cost 0.02643 → 0.02650 over 1,000 steps while fresh scales sit
  at 0.02641–0.02647. Training drift at this rate is a non-issue for scales.
- #1045 checkpoint survival: total. Scales fitted at checkpoint 0 applied to
  checkpoint-9 weights err 0.026465 vs 0.026470 for the final checkpoint's own
  scales — indistinguishable.
- #1048 transfer: within-model layer→layer transfer penalty 1.37×; cross-model
  (Glimmer→Qwen4) 4.87×. Proximity matters. (Same-family different-size arm
  unavailable — only two models are captured; within-model transfer is the
  same-family proxy, disclosed.)
- #1066 staleness on real data (repaired): class-specific and NOT progressive.
  ffn_up's prompt-phase scale costs a constant ~1.7× (0.043–0.055 vs own
  0.026) at every generation window — a prompt-vs-generation phase offset, not
  drift. attn_out and norm classes show no staleness penalty at all
  (age-0 scale ≈ own scale, 0.0265, all 8 windows). Scales do not "go stale"
  over this run's horizon; one class is born offset.
- #1078 end-to-end calibration: no win. Independent per-layer calibration
  0.12685 vs self-consistent end-to-end 0.12697 over a 6-layer chain — the
  compounding the cell hypothesises does not materialise at this depth.
- #1088 teacher→student scales: Glimmer's per-layer amax profile (adjusted by
  the global amax ratio) calibrates Qwen4 at 0.02798 vs 0.02642 own — a 5.9%
  penalty. Teacher calibration is viable.

Left QUEUED with ledger notes: #1035 (math calibration), #1036 (multilingual
mix), #1065 (language proportions), #1086 (model-generated calibration text) —
all four need prompt-class captures that do not exist (the same capture run
that INPUT #927–#929 needs).
