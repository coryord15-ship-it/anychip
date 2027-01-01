# Sentinel re-run set

Defined Jan 1, 2027. Purpose: ROCm and the libraries rewrite kernel
tables under us (PR #16616's tables changed three times in a week),
so every verdict in this repo is pinned to its stack version
(`upstream.lock.json`) and this small fixed set is re-run on **every**
ROCm / rocm-libraries / driver upgrade. A sentinel that moves marks
every verdict that shares its mechanism as STALE until re-graded —
it does not silently update them.

Each sentinel: the check, the pinned expectation (Jan 1, 2027,
ROCm 7.2.4, gfx1201 unless stated), and the source record.

| # | Check | Pinned expectation | Source |
|---|---|---|---|
| S1 | FP8 orientation census spot cells (hipBLASLt, e4m3): NN / TN / NT / TT at 2048³ | Candidates returned and first pick runs in **all four** orientations; TN ≈ 119.8 TF class, NN slower but present | Hammer F2; profile correction |
| S2 | IU4 WMMA direct-builtin probe: compile `__builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12`, check disassembly, constant-fill correctness | Compiles; `v_wmma_i32_16x16x32_iu4` present; correctness exact; IU4 ≈ 370 TOPS class (issue-rate bound) | WHY-PHASE-LOG, added item INT4 |
| S3 | Worst-pick shape FP16 NN 4×4×65536: pick vs best-of-candidates | Pick is **not** the best candidate; gap in the 17–25× band (bench-construction dependent) | Wave 2 #34; WHY W2 |
| S4 | FP32 NN batch cliff: sweep B through 139,776 | Pick/algo-hash changes at exactly B=139,776 | Wave 2 #38; WHY W4 |
| S5 | Workspace eligibility: the W3 flip panel at ws = 0 vs ws ≥ 4 MiB | Picks differ; every flip rung equals the winner's declared workspace | WHY W3; wave 3 pickwatch |
| S6 | torch FP8 transpose wall: `.t().contiguous()` at 4096² vs clone copy | Transpose stays ~two orders below copy bandwidth (no transpose kernel on this path) | WHY W23 |
| S7 | FP8 mid-K valley spot cell: 256×256×2048 NT, FP8 pick vs BF16 | FP8 pick ratio ≈ 0.80×; best-of-top-8 ≈ 0.85×; TN orientation sane at the same shape | Hammer F3; WHY W6 |
| S8 | power_state_hold quick leg: 70 s burn, sustained clocks vs spec max (any reader) | All three devices HOLDS; no P2 signature | power_state_hold_grades.json |
| S9 | Registry/grid integrity: `grid_progress.py` + registry validation | Counts match README; validator clean | dtype_registry.json |

Rules: sentinels run before any new campaign work on a new stack;
results are appended to this file with date + stack version, never
overwritten; a moved sentinel gets its dependent verdicts listed by
name in the same entry.

The machine-readable form of this set is `campaigns/sentinel-set.json`.
`anychip regress --a <run> --b <run>` diffs two recorded runs of the
set (or `--full` results). `battery_scheduler.py --sentinel-set` runs
the nine checks first on a new stack.
