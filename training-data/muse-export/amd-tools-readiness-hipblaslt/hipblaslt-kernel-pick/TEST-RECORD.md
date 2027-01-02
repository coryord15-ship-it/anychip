# hipblaslt-kernel-pick — Test Record

## What was verified Dec 11, 2026 (sources: memory/2026-12-11.md, 9070XT-Bypass-Plan.md)

All of the following ran on the Linux box (RX 9070 XT, gfx1201, ROCm 7.2.4)
and is the record this tool is built on. Nothing below was re-run for this
polish pass.

- **Full sweep, Dec 10:** all 128 shapes (M 128–8192 step 128 at N=K=2048
  and N=K=4096), 425 candidates each, zero failures. 14 shapes where the
  shipped winner beats the stock pick by ≥1.2×. Worst: M=1024 @ 2048,
  stock 45.6 → best 159.2 TF (3.5×).
- **Winner verification, Dec 11 ~00:00:** all 15 shapes pass — winner error
  vs the CPU float64 anchor matches the default's at every shape (0.03–
  0.04%, normal FP16 rounding); six winners bit-for-bit identical to the
  default. Cross-card witness: the 5700 XT (R1 from-source rocBLAS) matched
  the 9070 error level at every shape.
- **Hook proof, Dec 11 00:11 (job libpath-sanity):** an UNMODIFIED copy of
  the hipBLASLt library dir at ~/hipblaslt-override, loaded via
  HIPBLASLT_TENSILE_LIBPATH, behaves exactly like stock (M=128 @ 2048:
  same 425 candidates, same winner idx=52, speeds within run noise).
- **Table surgery proof, Dec 11 02:13 (jobs proof-tool/proof2):** one entry
  added → M=1024 @ 2048 picks the winner (a04f0100…) instead of the stock
  slow pick (a4500100…), ~2.4–3× faster back-to-back.
- **Final gate, Dec 11 ~02:20 (job table-fix128):** ALL 14 fixed shapes
  under the override land exactly on their verified winner ids; healthy
  control 2048@4096 untouched (9e4f0100…, 157.06 TF).
- **Sustained re-check + warm-pass correction (jobs sweep-override2,
  sweep-diag, warm-pass):** warm, all compared shapes match or beat stock.
  1024@2048: 45.6 → 150.5 TF sustained; 1024@4096: 83.5 → 168.4 TF;
  3712@2048: 70.3 → 145.0 TF. Lesson recorded: first-timing-in-a-fresh-
  process reads roughly half of warm speed; never compare cold vs warm.
- **Real workloads, Dec 11 ~05:00:** llama.cpp stock vs override a
  statistical wash, no regression; PyTorch 2.14.1+rocm7.2 calls hipBLASLt
  heavily but transposed (M=2048/N=1024, NN) — override does not move it
  (86.43 vs 84.67 TF at the worst shape). Different table file; second
  sweep awaits Cory's call.
- **Package, Dec 11 05:21 (job package):** ~/hipblaslt-bypass-gfx1201/ +
  ~/hipblaslt-bypass-gfx1201.tar.gz (50,629 B): two corrected .dat files,
  install.sh, uninstall.sh, README. No stock /opt/rocm files modified.

## What this polished tool verified (this pass, Dec 11 evening, no GPU)

- `kernel_pick.py --list` and per-shape `--shape` output checked against
  the table above: all 14 winner ids, stock/best TF figures, and the
  control (9e4f0100…, 157 TF) match the Dec 11 record exactly. (See
  self-check results below.)
- `apply.sh --dry-run` / `remove.sh --dry-run` logic reviewed: pre-flight
  refuses when the stock dir or the side copy is absent, and verifies stock
  checksums against the recorded baseline when one exists. On this VM
  (no ROCm) both correctly refuse with "stock dir missing" — the honest
  outcome off the box.
- `verify/expected.json` cross-checked field by field against the Dec 11
  record (winner ids, solution numbers, stock/best TF, sustained override
  TF where recorded). Pass criteria: pick must match exactly; override
  warm TF must be ≥ stock TF (128@2048 pick-only, documented wash).

## Re-bench — Dec 11, ~19:53–20:00 (Cory's word given; Q-tip down, restored after)

Box-side state first: the tool is installed on the box at
~/tools/hipblaslt-kernel-pick/ (all five files), `apply.sh --dry-run`
passes its pre-flight there (stock dir present, side copy present with
both corrected .dat files, nothing changed), and `kernel_pick.py`
inspect output matches the record. The proof tool lives at
~/joe-link/gap-probe/proof1201 (pass it via `--proof-tool`).

Three runs, all self-restoring (Q-tip healthy again after each):

1. **Run 1 aborted at its own probe gate, correctly.** The real proof
   tool prints `defaultTF=121.99`, not the `121.99 TF` format verify.sh
   grepped for. The picks in the raw output were already right (stock
   a4500100… → override a04f0100… on the worst shape). Fix: the parser
   now reads `defaultTF=` first and falls back to the old pattern.
   Parser only — expected.json untouched.
2. **Run 2 aborted at the control-basis gate, correctly.** The proof
   tool's defaultTF is a quick/cold figure: control read 137.7/136.8 TF
   against the record's 157 warm — a different measuring stick, not a
   regression (the record's own lesson: first timing reads low; never
   compare cold vs warm). The strict absolute gates in verify.sh encode
   the warm basis and cannot pass against this tool's quick figures, so
   the bench was re-run on relative gates rather than editing the
   record's numbers to fit.
3. **Run 3 — full relative verify (job kpick-rebench3): picks exact +
   same-run override TF ≥ stock TF, defaultTF basis, 128@2048
   pick-only, control within 5% of itself.**
   - **Picks: 15/15 exact.** Every override pick is the verified winner
     id; the control pick is unchanged (9e4f0100… both ways).
   - **Speeds: 13 shapes clearly faster under the override** (worst
     shape M=1024@2048: 35.95 → 111.11 TF same-run, ~3.1×; 1024@4096:
     68.87 → 127.62; 256@4096: 62.86 → 117.98).
   - **M=3712@2048: a tie on this basis** — stock pick ran 113.89 TF,
     override winner 113.82 (0.06% apart, inside noise), so the strict
     ≥ gate marks it FAIL. Not a regression claim either way: on the
     Dec 11 warm basis this shape was 70.3 → 145.0. The quick-basis
     stock figure moved a lot between bases (70.3 warm vs 113.89
     quick), so this shape's quick timing is unstable; its pick is the
     verified winner.
   - **M=128@2048: pick correct (5c540100…), quick-basis speed lower**
     (39.83 vs 53.48) — consistent with the record's "smallest shape is
     a wash, gate is the pick" note; no speed benefit is claimed there.
   - **Control 2048@4096: same pick, 137.25 vs 137.51 TF** — untouched,
     as designed.
   Raw rows: ~/tools/hipblaslt-kernel-pick/rebench-20261211-relative.txt
   on the box.

What remains un-re-verified: the warm-basis absolute numbers (150.5 TF
sustained etc.) stand on the Dec 11 warm-pass jobs; tonight's re-bench
confirms picks exactly and gains relatively, on the quick basis. A
warm-basis re-run would need a repeated-timing driver, not the proof
tool's single default call.

4. **Warm-basis pass (job kpick-warm, same evening, Cory's word):**
   every shape run 5× consecutively per env, warm = max of 5, strict
   gates vs the Dec 11 record (override warm ≥ record stock TF; control
   within 5% of 157). **Result: 14/15 PASS.**
   - All 14 fixed shapes pass their record gates warm (worst shape
     122.38 vs record stock 45.6; 1024@4096 132.33 vs 83.5; picks exact
     everywhere, third run in a row).
   - 3712@2048 passes its record gate (114.34 ≥ 70.3) but is a same-run
     tie tonight (stock 114.84) — that shape's stock figure swings
     70 → 114 between sessions; its stock timing is unstable, noted,
     not explained.
   - **The one FAIL is the control's absolute level:** control reads a
     very stable ~138 TF tonight (reps 136.9–138.6) on stock AND
     override alike (137.82), pick identical — no override effect, but
     ~12% below the record's 157.06. The gate fails on level, not on
     the override. Cause unresolved (timing method, clock/power state,
     or box state); the 157 figure is NOT edited — the discrepancy is
     the open item from this pass.
   Raw rows: ~/tools/hipblaslt-kernel-pick/rebench-20261211-warm.txt.

## Self-check results (this VM, Dec 11 evening)

- `kernel_pick.py --shape 1024,2048,2048` → BAD PICK, stock a4500100…
  45.6 TF, corrected a04f0100… best 159.2 TF, sustained 150.5 TF, 3.49×.
  Matches the record.
- `kernel_pick.py --shape 128,2048,2048` → BAD PICK, stock 33.4 TF,
  corrected 5c540100… (sol 87132) best 50.8 TF. Matches the record.
- `kernel_pick.py --shape 2048,4096,4096` → CONTROL-HEALTHY, same pick
  9e4f0100…, 157 TF both ways. Matches the record.
- `kernel_pick.py --shape 999,999,999` → UNKNOWN, exit 2, no claim made.
- `apply.sh --dry-run` / `remove.sh --dry-run` → refuse cleanly on this
  VM (no /opt/rocm): "PRE-FLIGHT FAIL: stock dir missing". Correct.
