# 9070 XT (gfx1201) — Forced Bypass Plan Until AMD's Fix Lands

Written Dec 10, 2026, at Cory's request. The upstream report already exists:
ROCm/rocm-libraries issue **#16604**. AMD reproduced the mis-pick (Dec 2,
assignee stsokolo), found the root cause in the hipBLASLt GridBased selection
table for gfx1201 (rows M=128–1024 carry no N entry above 1024; 44 entries
point at weak MT16 kernels), and validated a fix path — PR #16497, then
PR #16616 minus 46 boxes; 23,145 tests passed, 0 failed. **Still not merged.**
This plan is how we force the correct picks ourselves in the meantime, the
same side-prefix approach that worked for the 5700 XT's rocBLAS fix (R1).

## The bypass

1. **Screen the shipped kernels.** For each band size (M = 512, 640, 768,
   896, 1024 at N=K=2048, FP16 — the LLM-shaped GEMMs), time every shipped
   hipBLASLt algorithm the library offers for that shape and record the true
   winner. (The generated-kernel road is closed: best generated shape was
   23–30 TF across the band, below the stock picks everywhere.)
2. **Verify the winners numerically — CLOSED Dec 11, ~00:00 EST.** Each winner's output is checked
   against a reference computed on the 5700 XT plus a CPU float64 anchor —
   the card being tested never grades its own homework (cross-card rule).
   November's exact-grid check found default and fastest bit-for-bit
   identical, so this is expected to pass, but it gets re-proven on this
   stack before anything ships. **Result: all 15 shapes pass.** Winner error
   vs the CPU anchor matches the default's at every shape (0.03–0.04%,
   normal half-precision rounding); six winners bit-for-bit identical to the
   default's output. The 5700 witness needed the R1 from-source rocBLAS
   (stock rocBLAS aborts on gfx1010) and, with the full-precision call,
   matched the 9070 error level at every shape.
3. **Build the corrected pick table — DONE Dec 11, ~02:20 EST.** A selection/logic file for gfx1201
   that maps each screened shape to its verified winner, covering the band
   rows the stock table leaves empty or points at weak kernels.
   **Result:** the full sweep (128 shapes, Dec 10) found 14 shapes where the
   shipped winner beats the stock pick by ≥1.2×. The governing file is
   `TensileLibrary_HH_HH_HA_Bias_SAV_UA_Type_HH_HPA_Contraction_l_Ailk_Bljk_Cijk_Dijk_gfx1201.dat`;
   its table literally stops at N=1024 for the small-M rows — AMD's stated
   root cause, confirmed in the data. Thirteen entries were added to that
   file's Matching table in the side copy. One winner (M=128 @ 2048) lives
   in the no-bias sibling file; pointing the bias file's table at it
   **segfaults the library on load** (cross-file references are not
   allowed), so that entry went into its home file's own table instead.
   Final gate: all 14 shapes proven individually — under the override the
   default pick is exactly the verified winner at every one, and the
   healthy control (M=2048 @ 4096) is untouched (same pick, 157 TF both
   ways). The full-sweep no-regression validation closed via warm-pass
   re-tests: every apparent regression was a cold-clock artifact — warm,
   all compared shapes match or beat stock (see step 5's footnote for
   the sweep tool's own late-run death).
4. **Install it as a side override, stock install untouched.** The corrected
   table goes in a side library directory (the R1 pattern:
   ~/rocblas-gfx1010-install), and the library path is pointed at it.
   Nothing in /opt/rocm is modified; removing the path override restores
   stock behavior exactly. Reversible in one step.
   *Table surgery PROVEN Dec 11, 02:13 EST (jobs proof-tool/proof2):* with
   one entry added, a default call at M=1024 @ 2048 picked the winner
   (id a04f0100…) instead of the stock slow pick, ~2.4–3× faster in
   back-to-back short runs (absolute numbers climb with clock warm-up;
   the sweep's sustained figures are 45.6 → 159.2 TF). The msgpack
   repack of the .dat loads cleanly in hipBLASLt.
   *Hook PROVEN Dec 11, 00:11 EST (job libpath-sanity):* hipBLASLt honors
   the environment setting `HIPBLASLT_TENSILE_LIBPATH`, which points the
   library at a side folder holding its pick sheet and routines — AMD's own
   source calls it "the documented, sanctioned workflow." Sanity check: an
   *unmodified* copy of /opt/rocm/lib/hipblaslt/library in the side folder
   behaves like stock at M=128 N=K=2048 — stock default 29.80 TF / best
   55.63 vs side-copy default 32.23 / best 56.53, same winner (idx 52,
   id a34f0100…) and same top 3. Mechanism proven; the remaining work is
   editing the picks inside our copy (step 3) and proving one shape
   lands on the winner (step 5).
5. **Prove it live, no app changes — CLOSED Dec 11, ~05:21 EST.** Default
   calls land on the verified winners at all 14 shapes (step 3's final
   gate). Real workloads, honestly: llama.cpp (Q4_K 0.5B, gfx1201 HIP
   build) runs identically with the override on or off — its quantized
   kernels mostly bypass hipBLASLt, so it's a clean no-regression smoke
   pass, not a gain demo. PyTorch 2.14.1+rocm7.2 DOES call hipBLASLt,
   but with the operands swapped (the library sees M=2048, N=1024, NN,
   ~76 MB workspace) — governed by a different table file this pass did
   not sweep; torch measures ~86 TF at the worst shape both ways
   (better than the 45.6 hole, short of the ~150 best). Same disease,
   second file; extending the sweep to the NN layout is a follow-on
   awaiting Cory's call. One open footnote: the full candidate sweep
   dies at shape 117/128 under the override after ~50 min of sustained
   load (both attempts, same spot; the shape itself and all 425 of its
   candidates pass in isolation, files byte-faithful, no OOM or GPU
   reset logged) — a long-run tool/box stability note, not a table
   defect; real apps make default calls, they don't time 425 candidates.
6. **Retire it when AMD ships the fix.** When a released ROCm carries
   #16497/#16616 (or equivalent), retest the stock table at the band sizes.
   If stock matches the winners, drop the override and note it in the
   record. Until then the override stays and any ROCm upgrade gets the
   band re-screened before the override is trusted again.

7. **Package it as an install (Cory's addition, Dec 10) — DONE Dec 11,
   ~05:21 EST.** Built on the box at ~/hipblaslt-bypass-gfx1201/ plus
   ~/hipblaslt-bypass-gfx1201.tar.gz (50,629 B): the two corrected .dat
   files, install.sh (copies to ~/hipblaslt-override/library, prints the
   env var), uninstall.sh (removes the side copy), and a README stating
   the measured gains, the verification method, and the honest scope
   (the PyTorch transposed-layout caveat included). No stock files are
   modified. Cory decides if and when it gets shared, and with whom.

## Rules that bind this work

- Nothing public in Cory's name without the draft shown and his send
  approval (venue rule) — including any update comment on #16604.
- Every run follows the documentation standard: script snapshotted, full
  output saved, clocks/power logged, result entered in the record same run.
- The stock ROCm install is never edited in place.
