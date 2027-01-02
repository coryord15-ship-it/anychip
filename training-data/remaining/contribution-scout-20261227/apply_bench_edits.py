#!/usr/bin/env python3
"""Fill ISSUE2-VERDICT.md §5 with the Dec 28 bench outcome and rewrite the
§6 draft's bench section to match it. Span replacement by section markers,
with assertions so a drifted file fails loudly instead of editing wrong."""
import pathlib

p = pathlib.Path.home() / "workspace/contribution-scout-20261227/ISSUE2-VERDICT.md"
text = p.read_text(encoding="utf-8")

NEW_S5 = """## 5. Bench — RUN Dec 28, 2026: no TFLOPS produced (kernel-launch failure on this box)

Status: **done — attempted in full; the measurement itself failed on this
box, for a reason outside the claim being checked.** Jobs:
`20261228-032148-issue2-stock-bench` (first firing, died on a job-body
defect — see below), `20261228-032239-issue2-stock-bench` (the run),
`20261228-032642-issue2-bench-diag` and `20261228-034300-issue2-bench-diag2`
(follow-up probes). Raw outputs kept as `bench-job-output.json`,
`diag-job-output.json`, `diag2-job-output.json` in this folder.

What the run established:

- **First firing died on our own job body, not on the claim.** The body's
  informational adapter listing called `wmic`, which Windows 11 26H2 has
  removed; the unhandled FileNotFoundError killed the job before any real
  work. Fixed in `bench_job_body.py` (PowerShell CIM query,
  failure-tolerant — the listing is informational only; the bench
  name-asserts the card through torch regardless) and re-fired. Lesson
  recorded here per the fixes-first order: informational probes in job
  bodies must be failure-tolerant.
- **Fix set recorded active:** power scheme "High performance"; PCIe ASPM
  AC setting index 0x00000000 (Off). Adapters as listed by the job:
  RX 9070 XT (driver 32.0.32031.5009), RX 5700 XT (32.0.21045.35002),
  iGPU (32.0.21045.35002).
- **Install clean, from the stable index only.** Isolated venv created at
  `D:\\tools\\issue2-stock-venv` (standing installs untouched); install
  rc 0. Installed set (pip list): rocm 10.2.0, rocm-sdk-core 10.2.0,
  rocm-sdk-device-gfx1010 10.2.0, rocm-sdk-libraries 10.2.0,
  torch 2.15.0+rocm10.2.0, numpy 2.5.3.
- **On-machine inventory confirms the visitor, exactly.** The installed
  venv's `_rocm_sdk_libraries/bin/rocblas/library`: **110 files, 110 of
  them gfx1010**, and the HH / HS fallback list matches §2a file for
  file. §2a is no longer just a downloaded-wheel listing — the installed
  stack on Cory's own machine carries the same set.
- **The bench produced no numbers.** Device 0 name-asserted as the
  RX 5700 XT (`gfx1010:xnack-`), VRAM free 7.85 / 7.98 GB, torch
  2.15.0+rocm10.2.0 — and the correctness canary died at its first
  tensor creation: `torch.AcceleratorError: CUDA error: invalid kernel
  file` (`hipErrorInvalidKernelFile`). No matmul ever ran, so there are
  no fp32/fp16/bf16 rows to report.
- **Diagnosis: the failure is the stack on this box, not the card and
  not the claim.** Two diagnostic jobs ran the identical 256×256 FP16
  probe in every environment variant available: inherited env; venv SDK
  bin dirs on PATH with `ROCM_HOME` at the venv's `_rocm_sdk_core`;
  `HSA_OVERRIDE_GFX_VERSION=10.1.0`; `HIP_VISIBLE_DEVICES=0`. All fail
  identically — and the same probe fails the same way on the **9070 XT
  (gfx1201)** in the same venv, while torch's arch list includes both
  architectures and HIP reports 7.17.26434. The stable-wheel torch
  build, as installed here, cannot launch kernels on this box at all.
  That says nothing about the visitor's box (his ran; one recorded
  difference is his 5700 XT driver, 32.0.21045.29003 vs ours,
  32.0.21045.35002 — noted, not assigned as the cause). Root-causing
  this box's driver/runtime pairing is a different job from verifying
  issue #2 and was not chased further. The visitor's TFLOPS stand
  **unrefuted and unconfirmed firsthand**, consistent with our December
  nightly-stack record (tests 1/1b: 4.1–4.3 TF on the identical
  fallback set).
- **Nightly arm not run:** the Dec nightly venv
  (`D:\\YourProject\\gpu-driver-research\\windows\\gfx1010-test\\venv-gfx1010`)
  no longer exists on the box.
- **PC left clean:** the venv stays, labeled, at
  `D:\\tools\\issue2-stock-venv`; no job processes remain; agent idle;
  Q-tip down.

| size | stock 10.2 fp32 | stock 10.2 fp16 | stock 10.2 bf16 | nightly fp16 | visitor fp16 | README |
|---|---|---|---|---|---|---|
| 1024 | no result † | no result † | no result † | not run ‡ | 4.20 | 4.1–4.3 (M=320–2048, N=K=4096) |
| 2048 | no result † | no result † | no result † | not run ‡ | 4.10 | 〃 |
| 4096 | no result † | no result † | no result † | not run ‡ | 4.17 | 〃 |

† Kernel launch fails (`hipErrorInvalidKernelFile`) before the first
matmul, on both cards, in this venv — see above.
‡ The Dec nightly venv no longer exists on the box.

"""

NEW_S6_BENCH = """> **The bench, re-run on our card — as far as this box lets it go.**
> Clean venv installed only from the stable index
> (`rocm[device-gfx1010]==10.2.0`, torch 2.15.0+rocm10.2.0), and the
> installed tree inventories on our machine exactly as you described:
> 110 rocBLAS library files, all gfx1010. But we owe you the honest
> limit: we could not reproduce your TFLOPS table here. That venv's
> torch dies at its first kernel launch — `hipErrorInvalidKernelFile`
> — on our 5700 XT, and in follow-up probes on our 9070 XT as well,
> under every environment variant we tried. No timings from the
> stable stack exist on this hardware, and we're not going to borrow
> yours and call them ours. One recorded difference between the
> setups: your 5700 XT driver was 32.0.21045.29003; ours is
> 32.0.21045.35002. We haven't isolated whether that's the cause.
>
> What we can sign is the December record: on the nightly stack —
> which the channel check above shows shipped the identical fallback
> set — our tests 1/1b measured rocBLAS FP16 GEMM at 4.1–4.3 TF,
> with all 14 shipped solutions bit-correct and AMD's default pick
> already the winner. That's your table's range, on the same
> kernels, from our own record. The headroom is in the tuned
> libraries nobody ships, not in whether the fallback set exists —
> on that, your point and our record agree completely.
>
"""

# --- §5 span: from its heading to the §6 heading (exclusive) ---
a = text.index("## 5. Bench")
b = text.index("## 6. DRAFT")
assert "PENDING" in text[a:b], "§5 span does not look like the PENDING draft"
text = text[:a] + NEW_S5 + text[b:]

# --- §6 bench block: from its bold heading to the 'One boundary' paragraph ---
a = text.index("> **The bench, re-run on our card:**")
b = text.index("> One boundary, so the record stays precise:")
assert "[BENCH TABLE" in text[a:b], "§6 span does not contain the placeholder"
text = text[:a] + NEW_S6_BENCH + text[b:]

# --- §8 evidence: add the run outputs + corrections patch ---
anchor = "- Repo text read from a fresh clone in `repo-copy/` (read-only;\n  nothing in it was executed)."
assert anchor in text, "§8 anchor missing"
text = text.replace(anchor, anchor + """
- `bench-job-output.json`, `diag-job-output.json`,
  `diag2-job-output.json` — full outputs of the Dec 28 bench and
  diagnostic jobs (§5).
- `corrections.patch` — the §7 corrections as applied in `repo-copy/`
  (git diff; working copy only, nothing pushed).""")

p.write_text(text, encoding="utf-8")
print("edits applied OK")
