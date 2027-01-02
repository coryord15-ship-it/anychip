# Repo-ready corrected entries — profiles/gfx1201.json substrate (settlement, Jan 1, 2027)

**Status: PREPARED, NOT COMMITTED.** These entries supersede the
uncommitted working-tree edits currently in
`~/workspace/anychip-repo/profiles/gfx1201.json` — in particular,
the held edits' correction text quotes "sclk 2,200 MHz flat" as
battery session 1's stamped condition; that stamp was the iGPU's
clock (settlement finding, BATTERY-LOG.md settlement section) and
must not land. The single correction commit should take its text
from this file. Basis for every figure: TOPS = instructions/s ×
MACs_per_instruction × 2, MACs = dense-equivalent tile span
(iu4 wmma 8,192; iu8 wmma 4,096; f16 wmma 4,096; swmmac 16x16x32
8,192 effective; swmmac iu4 16x16x64 16,384 effective). Sparse =
effective (full-span) unless marked kept.

Boundary shared by all settlement figures: device gfx1201
(RX 9070 XT, PCI 0000:03:00.0), ROCm 7.2.4 (HIP 7.2.53211,
clang 22.0.0git roc-7.2.4), driver in-tree amdgpu, kernel
7.0.0-56-generic, perflevel pinned high, sclk stamped from the
device's own hwmon (card1/hwmon7) at median 2,516 MHz for the
chain rigs and 2,523 MHz for the GEMM loops, date 2027-01-01,
jobs 20270101-125937-settle-rig / 20270101-130054-settle-clock /
20270101-130144-settle-fp16gemm / 20270101-130211-settle-fp16confirm,
upstream_lock = upstream.lock.json (ROCm 7.2.4, /opt/rocm-7.2.4).
Clock-scaled peaks at 2,516/2,970 = 0.847: FP16 165.2 TF,
IU8 329.5 TOPS, IU4 659.9 TOPS (sparse ceilings 2×).

## substrate.iu4_wmma (replacement entry)

```json
"iu4_wmma": {
  "status": "native-substrate",
  "measured_tops": 185.2,
  "correction": "CORRECTION (Jan 1, 2027; verified by battery session 1, settled by the settlement session): the originally recorded 370.4 TOPS carried a 2x MAC-count error - the WHY session-1 rig printed 16,384 MACs for the K=32 IU4 WMMA; the correct count is 8,192 (ops = 2 x 8,192 = 16,384 per instruction). The Gops/s underneath were sound (11.30); 185.2 TOPS is the same session value at the correct count, NOT a re-measurement, and its clock is UNSTAMPED (the WHY sessions recorded no clock state). STAMP CORRECTION: battery session 1's comparison condition was reported as 'pinned-high, sclk 2,200 MHz flat' - that sampling read card3 (the iGPU, PCI 0000:7f:00.0); the 9070 XT's own sclk under these loads is median 2,516 MHz (settlement attribution, card1/PCI 0000:03:00.0). Settlement re-measurement at stamped clocks: 305.1 TOPS at the WHY config (960 waves, single dependent chain), best 374.2 TOPS (3,072 waves, 8 independent chains) = 56.7% of the clock-scaled peak (659.9 TOPS at 2,516/2,970 of the 779 TOPS boost peak).",
  "instruction": "v_wmma_i32_16x16x32_iu4",
  "builtin": "__builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12",
  "correctness": "exact on constant-fill checks, signed and unsigned arms (WHY-PHASE-LOG, added item INT4)",
  "settlement": {
    "why_config_960w_1chain_tops": 305.1,
    "best_config_tops": 374.2,
    "best_config": "3072 waves x 8 independent accumulator chains, register-resident",
    "pct_of_clock_scaled_peak": 56.7,
    "clock_scaled_peak_tops": 659.9,
    "sclk_mhz_median_stamped": 2516
  },
  "boundary": {
    "device": "gfx1201 (RX 9070 XT)",
    "rocm": "7.2.4",
    "driver": "in-tree amdgpu (kernel 7.0.0-56-generic)",
    "clang": "22.0.0git roc-7.2.4",
    "shape": "16x16x32 WMMA tile (register-resident issue-rate bound)",
    "layout": "wave32",
    "accumulator": "int32",
    "clock": "WHY figure UNSTAMPED; settlement figures stamped sclk median 2,516 MHz, perflevel pinned high",
    "date": "2027-01-01",
    "job_id": "WHY: 20270101-105949/110002/110011-why-int4-main; settlement: 20270101-125937-settle-rig, 20270101-130054-settle-clock",
    "upstream_lock": "upstream.lock.json (ROCm 7.2.4, /opt/rocm-7.2.4)"
  }
}
```

## substrate.iu8_wmma (replacement entry)

```json
"iu8_wmma": {
  "status": "native-substrate",
  "measured_tops": 93.1,
  "correction": "CORRECTION (Jan 1, 2027; verified by battery session 1, settled by the settlement session): the originally recorded 186.1 TOPS carried a 2x MAC-count error - the WHY rig used 8,192x2 ops for the K=16 IU8 WMMA; the correct count is 4,096 MACs (8,192 ops per instruction). The Gops/s underneath were sound (11.36); 93.1 TOPS is the same session value at the correct count, NOT a re-measurement, clock UNSTAMPED. STAMP CORRECTION as in iu4_wmma (session 1's '2,200 MHz' was the iGPU; the 9070 runs these loads at sclk median 2,516 MHz). Settlement re-measurement at stamped clocks: 162.7 TOPS at the WHY config (960 waves, single dependent chain), best 186.9 TOPS (3,072 waves, 8 independent chains) = 56.7% of the clock-scaled peak (329.5 TOPS at 2,516/2,970 of the 389 TOPS boost peak). Note: the settlement best (186.9) and session 1's occupancy figure (186.1) are numerically near the WHY log's erroneous 186.1 by coincidence - different quantities (22.8 Gops/s x 8,192 ops vs 11.36 Gops/s x 16,384 ops).",
  "instruction": "v_wmma_i32_16x16x16_iu8",
  "note": "Same rig family as iu4_wmma. Library-exposed via the int8 cell above.",
  "settlement": {
    "why_config_960w_1chain_tops": 162.7,
    "best_config_tops": 186.9,
    "best_config": "3072 waves x 8 independent accumulator chains, register-resident",
    "pct_of_clock_scaled_peak": 56.7,
    "clock_scaled_peak_tops": 329.5,
    "sclk_mhz_median_stamped": 2516
  },
  "boundary": {
    "device": "gfx1201 (RX 9070 XT)",
    "rocm": "7.2.4",
    "driver": "in-tree amdgpu (kernel 7.0.0-56-generic)",
    "clang": "22.0.0git roc-7.2.4",
    "shape": "16x16x16 WMMA tile (register-resident issue-rate bound)",
    "layout": "wave32",
    "accumulator": "int32",
    "clock": "WHY figure UNSTAMPED; settlement figures stamped sclk median 2,516 MHz, perflevel pinned high",
    "date": "2027-01-01",
    "job_id": "WHY: 20270101-105949/110002/110011-why-int4-main; settlement: 20270101-125937-settle-rig, 20270101-130054-settle-clock",
    "upstream_lock": "upstream.lock.json (ROCm 7.2.4, /opt/rocm-7.2.4)"
  }
}
```

## substrate.swmmac_2_4_sparse (replacement entry)

```json
"swmmac_2_4_sparse": {
  "status": "native-substrate",
  "note": "First probed spellings (__builtin_amdgcn_swmma_*_w32_gfx12 family) are NOT accepted by ROCm 7.2.4 clang (WHY session 1, capped - later shown to be a probe artifact: the sweep read the host pass). With the exact signatures supplied by Grok (relayed by Cory Jan 1, 2027, 11:05 AM ET), WHY session 2 CONFIRMED all 11 swmmac variants on gfx1201 (f16/bf16/iu8/iu4/fp8/bf8 forms). Compiler-accepted: YES (correct spellings). Library-exposed: no BLAS path in the record. Rates below are EFFECTIVE TOPS (dense-equivalent span; kept-only is half). Settlement (Jan 1, 2027): at matched rig conditions sparse issues at the dense arms' rate - the effective advantage is the 2:4 span factor, and feedback-matched sparse/dense ratios sit at or under the span ceiling (iu8 1.80-1.98x of a 2.0x ceiling; iu4 K=64 1.82-1.92x; iu4 K=32 0.96-1.03x at equal span; f16 1.95-1.97x). Ratios above the ceiling in earlier records trace to the dense integer rig's second accumulator-feedback add (a rig property, measured: removing it lifts dense integer issue 27-37% to parity).",
  "measured_eff_tops": {
    "f16_16x16x32":  {"why_session_unstamped": 97.3,  "settlement_960w_1chain": 170.5},
    "iu8_16x16x32":  {"why_session_unstamped": 211.5, "settlement_960w_1chain": 371.9},
    "iu4_16x16x32":  {"why_session_unstamped": 236.3, "settlement_960w_1chain": 403.0},
    "iu4_16x16x64":  {"why_session_unstamped": 416.1, "settlement_960w_1chain": 759.9},
    "fp8_fp8_16x16x32": {"why_session_unstamped": 192.8, "why_status": "SUPERSEDED - the session's 11.77 Gops/s does not reproduce (20.5-20.8 in both battery rigs)", "settlement_960w_1chain": 336.6},
    "fp8_bf8_16x16x32": {"settlement_960w_1chain": 339.3},
    "bf8_fp8_16x16x32": {"settlement_960w_1chain": 337.4},
    "bf8_bf8_16x16x32": {"settlement_960w_1chain": 345.2}
  },
  "boundary": {
    "device": "gfx1201 (RX 9070 XT)",
    "rocm": "7.2.4",
    "driver": "in-tree amdgpu (kernel 7.0.0-56-generic)",
    "clang": "22.0.0git roc-7.2.4",
    "shape": "16x16x32 / 16x16x64 sparse WMMA tiles (register-resident issue-rate bound)",
    "layout": "wave32",
    "accumulator": "int32 / float32 by variant",
    "clock": "WHY figures UNSTAMPED; settlement figures stamped sclk median 2,516 MHz, perflevel pinned high",
    "date": "2027-01-01",
    "job_id": "WHY session 2 swmma jobs (see WHY-PHASE-LOG); settlement: 20270101-125937-settle-rig, 20270101-130054-settle-clock",
    "upstream_lock": "upstream.lock.json (ROCm 7.2.4, /opt/rocm-7.2.4)"
  }
}
```

## fp16 cell — proposed evidence amendment (value unchanged)

The cell's `measured: 35.99` stands (it is the grid protocol's
2048^3 TT stock-pick figure and its boundary already says so).
Append to the cell's `evidence` string:

```
SETTLEMENT ADDENDUM (Jan 1, 2027): orientation sweep by the torch lane at 2048^3 (pinned high, randn, event-timed loops, sclk ~2,523 MHz during loops) reads NN 110.64 TF, NT 111.71, TN 108.46, TT 38.25 - the TT arm confirms this cell's band and provenance (TT stock pick), the NN arm confirms the torch-gate band noted above. At 4096^3 NN the same method reads 135.41 TF; battery session 1's census figure for that shape (100.84 TF) does not reproduce under this method and is flagged for the Layer-1 tail recheck (the census record stores ms + tflops only).
```

## Dense-F16 substrate note (for the correction commit's message, or a roster note)

No repo substrate entry exists for dense F16 WMMA today; the
settled figures, if entered, are: builtin
`__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12` (F32
accumulate) and `__builtin_amdgcn_wmma_f16_16x16x16_f16_w32_gfx12`
(F16 accumulate); WHY session (unstamped, F32-acc): 49.9 TF;
settlement (stamped 2,516 MHz): (960 waves, 1 chain) F32-acc
86.6 / F16-acc 82.7 TF; (3,072 waves, 4 chains) F32-acc 108.5 /
F16-acc 104.5 TF = 65.7% / 63.3% of the clock-scaled peak
(165.2 TF). Accumulate flavor is not the gap to the 195 TF boost
spec.

---

## Follow-up addendum (Jan 1, 2027, settlement follow-up session)

The entries above were committed in adc0954 and then updated by
the follow-up commit, which:

- adds `"measurement_class": "rig-measured"` to all three
  substrate entries (iu4_wmma, iu8_wmma, swmmac_2_4_sparse):
  chain-rig issue rates, not library figures and not a silicon
  ceiling (the follow-up's LDS-fed attempt peaked at 102.3 TF
  vs the torch lane's 135.41 TF library figure — see
  BATTERY-LOG.md, settlement follow-up, point 2);
- adds a `settlement.feedback_matched_fb1` block to iu4_wmma
  and iu8_wmma restating the dense percentages on the
  single-feedback (FB1) rig at its best config, stamped
  sclk median 2,535 MHz: **IU4 482.5 TOPS = 72.6% of the
  clock-scaled peak (664.9); IU8 240.3 TOPS = 72.4% (332.0)**.
  The 56.7% figures in the `settlement` blocks remain as the
  two-feedback-add rig's values, now labelled as such.
