# Hand-run harness pack — for the AnyChip engine executor wrap

Assembled by Joe (Muse) on Cory's rig history, Jan 1, 2027.
Everything here was run BY HAND before the engine existed. The ledgers
under ledgers-data/ are hand-run records: real measurements, but
UNVERIFIED-by-engine — the engine should re-run and diff against them.
Literal /home paths were scrubbed to ~ in these copies. No model
weights, no credentials.

## census-and-layouts/ — the P0 scripts
- s1_census_torch.py — the pinned census source: 4096^3 torch lane,
  clocks pinned high, 3 warmup + median of 7, torch._scaled_mm for
  FP8 e4m3/e5m2 (236 / 203-210 TF hand numbers), torch._int_mm for
  INT8 (235.9 TOPS). Also TF32 no-path probe and FNUZ cast probes.
- s2_recheck4096.py — the settlement recheck that produced FP16 NN
  135.41 at 4096^3 (200-iter loop in one event pair, per-arm sclk
  window stamps). Its header documents the census method gap.
- s3_ntwhy.py — the NT WHY-owed follow-up (queueing overlap past the
  cache boundary).
- s1_timing_rerun.py — data-dependent timing leg rerun.
- NOTE: the 2048^3 FP16 orientation sweep (NN 110.64 / NT 111.71 /
  TN 108.46 / TT 38.25, pinned high, randn, event-timed loops, sclk
  ~2,523 MHz) — its standalone script has NOT been located yet; the
  method and numbers are recorded verbatim in
  ledgers-data/SETTLEMENT-gfx1201-substrate-entries.md (addendum)
  and BATTERY-LOG.md Point 3. Still hunting; will follow as a
  second drop when found.

## isa-probes/ — HIP intrinsic rigs (WMMA / SWMMAC / INT4)
followup_isa.py, followup_isa2.py (builtin exposure probes),
followup_rig.py / followup_rig2.py (chain rigs, FB1 arms),
s1_verify_rig.py (the verification rig behind the settlement).

## blas-pick/ — BLAS pick lane
top5pick/ — the top-5 pick tool (wave 4, #46). wave3 results file
carries the pickwatch-era data; the frozen 176-shape panel method
is described in the wave logs under ledgers-data/.

## fp8-hammer/ — FP8 Hammer (1,990 tests, Dec 31)
Family scripts + harness + verdicts markdown. Cell-level raw data
(cells/) not included (size); verdicts summarize it.

## zero-blocked/ — the 8 unblocking harnesses (C1-C8)
Vulkan FP8 shader harness, fake-quant FP8 inference harness,
vehicle models, fine-tune vehicle, mixed-precision batch, the C6
manifest work, iGPU lanes, FP8 GGUF type work. Built so nothing in
the 2,000-ideas ledger stays BLOCKED; feed the engine's codec /
emulation layer from these instead of rewriting.

## vulkan/ — Vulkan/RADV lane
fp16w.comp, fp8w.comp (battery shaders), coopmat_probe.c,
vk_lab.c / vk_lab5.c, ggml_mm_test.cpp, igpu_host_fixed.c,
batchA/ (Vulkan Batch A scripts, Dec 26).

## memory-system/ — memory / clocks / CPU placement
s1_cliff_timing.py (Infinity Cache cliff + data-dependent timing),
x3d_*.py (9900X3D CCD placement, card 16), assembled_pstate_*.py
(power_state_hold probe series, card 19), winners.py /
test_winners.py (card 11, winners into code).

## ledgers-data/ — results as data (hand-run, UNVERIFIED-by-engine)
BATTERY-LOG.md (sessions 1-5 + settlement), SETTLEMENT entry file,
VALIDITY.md, WAVE2-LOG.md, WAVE4-LOG.md, FP8-HAMMER-VERDICTS.md,
WHY-PHASE-LOG.md (35 mechanism hunts), FP8-2000-LEDGER.md +
CAMPAIGN-LOG.md, cards/ (the December RESULTS-*.md experiment
cards), wave4/ (per-item wave-4 results).
