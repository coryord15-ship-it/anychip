# AnyChip wave 2 — master log (#34–#40)

Cory picked all seven probes Dec 31, 2026, ~6:22–6:28 AM ET and ordered them run, rolled into AnyChip proper. Plan: ~/workspace/anychip-inventions/PROBES-WAVE2-PLAN.md. Queue: ~/workspace/anychip-inventions/QUEUE.md. Tracked item goal_b53cee665bc4 (run program) — CLOSED Dec 31, 2026 on completion.

## Chronology (Dec 31, 2026, ET)

- ~8:05 AM — Harness build + smoke (wave2_bench.cpp / run_wave2.py; PC packet dir + VM masters ~/workspace/nt-validation/packet/). Smoke caught the known bad pick on the baseline stack (40.79×) and a real workspace flip. Record: wave2-smoke.md.
- 8:30–8:45 AM — **Job A** (job 20261231-083040-wave2-joba2; 887 s; results on PC wave2-results-20261231-083040/, 303 rows). #34/#37/#36/#35 all ran. Record: wave2-joba-results.md. (Delivery miss: results sat until Cory asked at 10:46 AM — owned to him.)
- ~10:53 AM — **Jobs B/C/D** ran back-to-back (~4 min PC time after ~25 min recon). Records: wave2-jobb-results.md, wave2-jobc-results.md, wave2-jobd-results.md; raw data on PC in wave2b/c/d-results-20261231-*/ dirs.
- 11:00 AM — **Cory's posting rule for the wave: the 5700 info (#39) is NOT posted anywhere; the rest may be posted where significant.** Significant non-5700 findings went onto the AI & Chip Findings Board (entries 10–15). The #39 hold is also written on wave2-jobc-results.md.
- 11:09 AM — **Cory clarified: the 5700 info CAN go on our personal board, just not GitHub.** #39 added to the board as entry 16; the rule on wave2-jobc-results.md corrected to match.
- 11:02 AM — GitHub home decided: one new issue in ROCm/rocm-libraries for the picker findings, after verification.
- 11:03 AM — **Cory: "Before we post anything verify them fully. All of them."** Full verification run launched (kill-the-claim protocol: both solutions correctness-checked, three stacks incl. stock ROCm 7.2.4, random-input rerun for #35). Deliverable: wave2-verification.md (pending).
- 11:04 AM — Cory: log and record everything. This file opened; the verification run carries the same instruction (full outputs kept, environments recorded, verdicts written back into the per-probe files and QUEUE.md).

## Verdicts as measured (pre-verification)

- **#34 Worst-pick hunt:** 11 shapes ≥2×, headlines 17.28× / 17.15× / 8.69× (tiny-output long-K, PR build). Best = best of 8 heuristic candidates.
- **#35 Error-vs-K:** BF16 rel-L2 flat ~0.0013–0.0020, K 1K→1M. FP16/FP32 exactly 0 under dyadic inputs — caveat recorded everywhere the claim appears.
- **#36 Determinism:** 21 shapes × 1,000 runs, 1 bit pattern, 0 diffs.
- **#37 Workspace flips:** 13 of 62 shapes; FP32 TN K=16384 family flips wholesale at ≥4 MiB workspace.
- **#38 Batch cliff:** tiny NN knee B≈4,096, tuned entry at B=139,776 → 0.0025 µs/GEMM; mid BF16 knee at B=16 (59.9 TF) then worse per GEMM (28.9 TF at B=256).
- **#39 5700 XT long-K:** ROCm 7.2.4 ships no gfx1010 BLAS (hipBLASLt gfx1201-only, rocBLAS aborts); seed install FP32 flat 0.74 TF; BF16 9/19 shapes no path. Fix set was off this boot; set + recorded before measuring. **POSTING HOLD — Cory, Dec 31.**
- **#40 Interference:** long-K pair aggregate 0.53× (physics limit); prefill pair 1.06×; mid+mid 0.97×.

## Related Dec 31 records

- PR #16616 re-validation comment posted 6:10 AM (8252310937); #18474 round-2 follow-up posted 8:10 AM (8254890928); workaround validation run 8:21 AM (0 wrong in 1,329,336 products). **Techlm77 workaround reply: drafted, HELD by Cory's tap Dec 31, 10:56 AM** — text in ~/workspace/contribution-scout-20261227/REPRO-18474.md.
- Findings Board entries 10–15 carry the wave's significant non-5700 results (public snapshot shows them only after Cory re-publishes).
- 11:12 AM — **Cory: run all five new ideas (#41–#45) before we post anything.** Folded into the verification run's work list; the GitHub slate now waits on verification + all five probes.
