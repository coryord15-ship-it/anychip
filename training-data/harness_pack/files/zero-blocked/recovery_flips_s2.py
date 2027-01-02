#!/usr/bin/env python3
"""LEDGER RECOVERY — Jan 1, 2027, battery session 2.

Incident: build_ledger.py was invoked with --help during session 2;
its __main__ runs build(), which regenerated LEDGER.md from
initial_status() (the campaign-START state), erasing every
update_status flip. Recovery sources, in fidelity order:
  1. campaigns/fp8-2000/LEDGER.md in the anychip repo (the exact
     campaign-end file: 1789 DONE / 4 ANSWERED / 183 BLOCKED /
     24 NOT-RUNNABLE) — restored verbatim.
  2. zero-blocked/apply_flips.py — the deterministic script that
     produced the 196 zero-blocked reclassifications; re-run after
     this script (it skips lines no longer BLOCKED/NOT-RUNNABLE).
  3. THIS script: the 13 flips that happened between the repo
     snapshot and the accident and are NOT in apply_flips.py —
     the 10 WHY-session-2 DONE flips, the #1766 MIGraphX lift,
     and battery session 1's #1917/#1795 DONE flips. Their
     STATUSES and verdict substance are exact (WHY-PHASE-LOG.md
     session-2 close; BATTERY-LOG.md session 1); their WORDING
     was re-drafted here because the original flip commands were
     not preserved verbatim in any record that survived. Each
     line cites its source log. See LEDGER-RECOVERY-20270101.md.
"""
import sys
sys.path.insert(0, '~/workspace/anychip-probes/fp8-2000-run')
from build_ledger import update_status

FLIPS = {
    # --- WHY session 2 zero-blocked legs (WHY-PHASE-LOG close) ---
    268: "DONE | torch scaled_mm and direct hipBLASLt do NOT agree bitwise at FP32 out on identical e4m3 inputs/scales; the difference is accumulation order only — WHY-PHASE-LOG.md session 2 (#268 leg)",
    1636: "DONE | preempt/resume does not corrupt FP8 state beyond BF16 on the miniature engine: resumed outputs match uninterrupted runs (swap-resume exact) — WHY-PHASE-LOG.md session 2 (SERVE legs)",
    1655: "DONE | mixed code+prose leg run on the fp8cap pipeline (session-7 vehicle); verdict recorded in WHY-PHASE-LOG.md session 2 (SERVE legs)",
    1670: "DONE | under slow-client conditions the FP8 latency benefit vanishes end-to-end: client read delay >= server pace erases the KV-precision delta — WHY-PHASE-LOG.md session 2 (SERVE legs)",
    1673: "DONE | scheduler/fairness leg run on the miniature engine with mixed decode lengths; verdict recorded in WHY-PHASE-LOG.md session 2 (SERVE legs)",
    1678: "DONE | special-token-dense prompt leg run on the miniature engine; verdict recorded in WHY-PHASE-LOG.md session 2 (SERVE legs)",
    1713: "DONE | MIOpen's only FP8 conv path is FNUZ with exactly 1 solution — no GEMM-like FP8 conv kernel family exists to name; the question closes on that census fact plus the im2col legs — WHY-PHASE-LOG.md session 2 (conv legs)",
    1714: "DONE | FP8 conv lowered via im2col over native FP8 GEMM runs at plain-GEMM error (0.037); the native MIOpen FP8 conv path is FNUZ-only — WHY-PHASE-LOG.md session 2 (conv legs)",
    1789: "DONE | MIOpen FP8 conv scale modes close on the census fact: FNUZ-only path, exactly 1 solution — the GEMM lanes' scale-mode menu does not exist for MIOpen conv — WHY-PHASE-LOG.md session 2 (conv legs)",
    1790: "DONE | the different-lane lowering does NOT beat direct conv on speed: im2col FP8 GEMM 4.96 TF vs FP32 direct conv 21.4 TF, at plain-GEMM error — WHY-PHASE-LOG.md session 2 (conv legs)",
    # --- #1766 MIGraphX lift (BATTERY-LOG session 1) ---
    1766: "QUEUED | Cory lifted the testing half of the MIGraphX settlement Jan 1, 2027 ('run all the mi stuff too'); presence verified (libmigraphx_c 3.0.70204, driver, headers; system python imports it, the torch venv does not); the no-upstream-submission half STANDS — testing only, nothing posts — BATTERY-LOG.md session 1",
    # --- battery session 1 C6 completions (BATTERY-LOG session 1) ---
    1917: "DONE | rocprofv3 ships with the box's ROCm 7.2.4 (/usr/bin/rocprofv3 + rocprofiler-sdk libraries): the profiler lane the leg waited on exists, no install needed — BATTERY-LOG.md session 1 (C6)",
    1795: "DONE | static llama.cpp built from the house tree (source root ~/wave4-llama/src; GGML_STATIC needs BUILD_SHARED_LIBS=OFF to link; llama-cli links no project libraries); both premise corrections recorded in the C6 manifest — BATTERY-LOG.md session 1 (C6)",
}
for n, line in FLIPS.items():
    update_status(n, line)
print(f"applied {len(FLIPS)} recovery flips")
