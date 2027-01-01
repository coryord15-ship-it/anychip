# Stage 9 FP16 probe source — not in this repo

`gfx1010-runner/run_verification.py` and the box job compile
`probe_fp16.cpp` for the Stage 9 proof suite. The historical location
on the Linux box is `~/stage9-proof/probe_fp16.cpp`. That file is
**not** in this repository, and it cannot be reconstructed from the
records that are here. Inventing a stand-in would change the proof
gate. The runner therefore keeps the historical path as the default
and lets you point `ANYCHIP_PROBE_FP16` (or `--probe-fp16`, or
`box_paths.example.json`) at the real file.

## What the repo does record

- Permanent corrected form: `double s = bias[j];` became
  `double s = bias[i];`, plus a comment citing AMD's in-tree
  reference. Backup on the box: `probe_fp16.cpp.pre-stage12`.
  Source: `upstream-drafts/packet-stage12/10-appendix-harness-bias-reference-lesson.md`.
- Gate: 11 cases × 3 algorithms, exact equality vs CPU FP64.
  Baseline `PROBE_FAILS=33`; after the VALU fix and the bias-term
  correction, `PROBE_FAILS=0`.
- Harness shape: FP16 A/B, FP32 C/D, compute FP32, `transA=T` /
  `transB=N`, BIAS epilogue, `alpha=1`, `beta=0`, identity and
  random-integer patterns. RAND data are integers in `[-3, 3]` with
  integer bias.
- One preserved output sample (`evidence/excerpts/blind-panel-packet.md`):

      DEVICE: AMD Radeon RX 5700 XT arch=gfx1010:xnack-
      CASE ID_A_lo M=64 N=64 K=64 algos=3
        MISMATCH algo0 (i=0,j=0) got=1029 want=1
        algo 0 mismatches=2048 / 4096

  For that identity case the expected value is the element's linear
  index plus one.
- Residual note after the VALU fix: RAND_BIAS mismatch counts
  4032 / 258048 / 1032192 at 64³ / 512³ / 1024³, so those three
  sizes appear in the suite.
- The runner greps `PROBE_FAILS=`, `PROBE_EXIT=`, `CASE … algos=`,
  `mismatches=N /`, and `DEVICE:`.
- Census3 **is** preserved (`census3.cpp` and the inlined copy in
  `runner_job.py`). The Stage 3 FP32 probe (`~/stage3/probe/probe.cpp`)
  is also box-only and is likewise not reconstructable from this repo.

## What is missing (needed to rebuild the probe)

1. The full `probe_fp16.cpp` source, including the Stage 12 comment
   block.
2. The names of the other ten cases (only `ID_A_lo` is quoted).
3. Which size belongs to which case (64³ / 512³ / 1024³ are named
   as a set; the per-case map is not).
4. The exact input generators for every identity and RAND_BIAS case,
   including how bias values are filled.
5. Whether the probe selects HIP device 0 or 1 (census3 uses device 1;
   this probe's device index is not recorded).
6. The exact compile line beyond the runner's
   `hipcc -O2 -I$INST/include … -lhipblaslt`.
7. How `PROBE_FAILS` is counted (per case, per algo, or per mismatch
   line) — the runner only reads the printed total.

Until those pieces are copied from the box, the verification runner
must be pointed at the existing file. Do not treat a rewritten probe
as the Stage 9 gate.
