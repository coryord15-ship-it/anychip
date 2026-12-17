# Correction: the CPU row was wrong (Dec 17, 2026)

The Dec 12 CPU row said the Ryzen 9 9900X3D does 0.054 TFLOPS fp32, and
the evidence text claimed OpenBLAS ran "effectively single-threaded here
regardless of OPENBLAS_NUM_THREADS." Both parts were wrong, and the
second one caused the first.

## What actually happened

The system BLAS isn't OpenBLAS at all. The alternatives symlink points at
BLIS-OpenMP, which threads on `OMP_NUM_THREADS`. On Dec 12 we only tried
`OPENBLAS_NUM_THREADS`, a variable BLIS ignores, so the measurement ran
on one core no matter what we set — and we wrote the wrong explanation
into the record as if we'd proven it. A Dec 17 probe reproduced the old
0.054 TF sgemm at the default, then got 0.397 TF from that same system
stack at OMP=8.

## The corrected numbers

51 of 52 cells were re-measured on Dec 17, same operands, same protocol,
same-session A/B against the system stack. fp32 went from 0.054 to
1.949 TF, fp64 from 0.027 to 0.863 TF — about 31–50x across the row.
Even that understates the chip, because the job capped itself at 8 of 12
cores so the desktop would win; an uncapped probe hit 2.380 TF. fp16
wasn't re-measured and stays the labeled conversion shim, since this
chip has no native fp16 math.

Dec 12 values stay in each cell's `history_dec12`. Nothing was erased,
because a record that quietly deletes its mistakes isn't worth trusting.

## What isn't affected

The GPU and iGPU rows never touched this stack, so those numbers stand
exactly as measured. The CPU+iGPU combo row wasn't re-measured: its CPU
side already used the properly threaded venv stack, but its aggregate is
bound by the joint wall time with the iGPU, so it shouldn't be compared
directly against the refreshed CPU row. Historical job scripts under
`evidence/` still contain the original Dec 12 wording on purpose — they're
evidence of what ran, and this note is the correction that supersedes them.
