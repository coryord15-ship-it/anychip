# Stage 9 FP16 probe source — NOW COMMITTED (was: missing)

**Status update, 2027-01-01 (AI-assisted (Muse)):** the probe source
is now in this repo at `gfx1010-runner/probe_fp16.cpp`, copied
byte-exact from the box. The runner still defaults to the historical
box path (`~/stage9-proof/probe_fp16.cpp`); point
`ANYCHIP_PROBE_FP16` / `--probe-fp16` at the committed copy to use it.

## Provenance of the committed copy

- Source: `~/stage9-proof/probe_fp16.cpp` on the Linux box (the
  corrected permanent form), fetched 2027-01-01 via two read-only
  Joe Link jobs (`20270101-114326-fetch-probe-p1`,
  `20270101-114331-fetch-probe-p2`), reassembled and verified:
  **sha256 `6b9b8d86229af8440db03d2e17b03b9e88c91099fb1d6368eb86ea9ffe08cb04`,
  7,471 bytes** — the committed file hashes identically.
- It contains the corrected reference term `double s = bias[i];`
  with the Stage 12 comment block above it (the grep target of
  `runner_job_template.py`), and `hipSetDevice(1)`.
- Pre-correction backup on the box: `probe_fp16.cpp.pre-stage12`,
  sha256 `6a5944220dbbcbcc6106dfddeb9fd092d1814b87b59aea631ae6f6c13798b55f`,
  7,030 bytes (the `bias[j]` form; not committed — it is the
  superseded harness, preserved on the box).

## The earlier "missing" list, answered by the source itself

1. **Full source incl. the Stage 12 comment block** — committed here.
2. **Case names** — `ID_A_lo`, `ID_A_hi`, `ID_B_lo`, `ID_B_hi`,
   `RAND_BIAS`, `ID_A_MOD`, `ID_B_MOD` (7 names, 11 case-runs).
3. **Per-case sizes** — ID_A/ID_B lo/hi at 64³; `RAND_BIAS` at
   64³ / 512³ / 1024³; ID_A_MOD / ID_B_MOD at 512³ / 1024³.
4. **Input generators** — in the source: LCG `rnd7()` giving integers
   in [-3, 3] (seed `999 + S`); RAND bias `500 + (j % 64)`; MOD
   patterns `((k*64 + j) % 2048) - 1024` / `((i*64 + k) % 2048) - 1024`;
   identity halves encode `k*64 + j + 1` / `i*64 + k + 1`.
5. **Device index** — the probe selects HIP device **1**
   (`hipSetDevice(1)`), same as census3.
6. **Compile line** — per `runner_job_template.py`:
   `hipcc -O2 -I$INST/include probe_fp16.cpp -o probe_fp16
   -L$INST/lib -lhipblaslt -Wl,-rpath,$INST/lib`
   (ROCm 7.2.4 hipcc, `/opt/rocm-7.2.4/bin/hipcc`).
7. **PROBE_FAILS counting** — `main()` sums per-case fail flags from
   `runCase()`: a case adds 1 if the heuristic returned 0 algorithms,
   plus 1 per algorithm that errored or produced any mismatch. It is
   a count of failing (case, algorithm) pairs, not of mismatched
   elements; the per-algorithm mismatch counts print separately.

## Recorded facts kept from the original note

- Gate: 11 cases × 3 algorithms, exact equality vs CPU FP64.
  Baseline `PROBE_FAILS=33`; after the VALU fix and the bias-term
  correction, `PROBE_FAILS=0`.
- Harness shape: FP16 A/B, FP32 C/D, compute FP32, `transA=T` /
  `transB=N`, BIAS epilogue, `alpha=1`, `beta=0`.
- The correction history is in
  `upstream-drafts/packet-stage12/10-appendix-harness-bias-reference-lesson.md`.
- The Stage 3 FP32 probe (`~/stage3/probe/probe.cpp`) remains
  box-only and is not covered by this commit.
