# 10 — APPENDIX (methods note, NOT an upstream bug report): our own probe's RAND_BIAS reference term contradicted AMD's in-tree convention

**DRAFT — internal record; not an upstream submission of any kind.**
**Kind:** methods note · **State:** our harness corrected (Stage 12, on Cory's ruling); included so the packet is honest about which side each error was on.
**Source report:** `stage12-valu-mac-accumulator-fix.md` §3; playbook signature `hipblaslt-bias-m-direction`.

## What happened

After the item 01 fix, the proof gate improved from PROBE_FAILS=33 to **PROBE_FAILS=9**. Every identity case was exact; only the RAND_BIAS cases failed, identically on all 3 algorithms, with a fully structured residual:

- got − want at (i, j=0) = +i for i = 1..5 at every size; row 0 exact.
- Mismatch counts 4032 / 258048 / 1032192 at 64³/512³/1024³ match the formula **diff(i,j) = (i mod 64) − (j mod 64)** exactly at all three sizes — the kernel adds bias[row]; our probe's reference added bias[col].
- (The RAND data are integers in [−3,3] with integer bias, so FP32 accumulation is exact; the residual is an indexing convention, not rounding.)

## Which side was wrong — ours

In this ROCm 7.2.4 hipBLASLt/TensileLite stack the BIAS epilogue vector is the **M-direction** vector: length M, added as `bias[s*M + i]`, `bias_stride = M` — per AMD's own reference implementation in the same tree (`projects/hipblaslt/clients/tests/src/fast_check_gtest.cpp`: `bias.assign(M * batch)`, `p.bias_stride = M`, `exact()` adds `bias[size_t(s * M + i)]`; a second test repeats the formula). TensileLite's ProblemType `UseBias` is a direction field (`SolutionStructs/Problem.py:481`: 1 = bias on M, 2 = on N, 3 = both); the hipBLASLt host sets it from a bool and solution matching is exact on it — a variant seed with UseBias: 2 was built and measured: the host returned **algos=0 for every case**, confirming the production encoding is UseBias: 1. The emitted kernel's assembly agrees (epilogue staging loads `bias[WorkGroup0×MT0 + Serial]`, coord 0). Our Stage 3 probe harness had encoded the per-column convention in its RAND_BIAS reference term (`bias[j]`) at its creation; the error was invisible until Stage 12 because the baseline output was displacement garbage.

## Correction

On Cory's ruling (Dec 12, 4:57 PM EST — "Fix our probe's term, re-run the gate, run the tail"), the single reference term in `~/stage9-proof/probe_fp16.cpp` was corrected permanently: `double s = bias[j];` → `double s = bias[i];`, plus a comment block citing the AMD reference and recording it as a Stage 3 harness bug corrected in Stage 12. Backup preserved at `probe_fp16.cpp.pre-stage12`. Cases, patterns, and the exact-equality criterion unchanged. **Gate re-run: PROBE_FAILS=0** (11 cases × 3 algorithms, 0 mismatches, PROBE_EXIT=0).

## Lesson (recorded in the playbook as `hipblaslt-bias-m-direction`)

When a residual error is a clean separable function of the indices, suspect the reference's convention before the kernel — and settle conventions from the vendor's own in-tree reference implementation. Do not "fix" a kernel to match a per-column bias reference in this stack.
