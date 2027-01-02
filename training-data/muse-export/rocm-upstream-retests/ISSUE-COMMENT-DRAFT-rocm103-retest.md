# DRAFT — for Cory's approval. NOT posted.

Update comment for ROCm/rocm-libraries issue #16604, reporting the retest on the newer stack.

---

**Retest on ROCm 10.3 — the mis-pick is still reproducible.**

Same hardware (RX 9070 XT, gfx1201), newer stack: torch 2.16.0a0+rocm10.3, HIP 7.18.26466,
rocblas.dll SHA-256 `31e536e19a79b9f6d56d75b4497b494c72e7a912c501dfc2b77175d88b5873cc`.

Protocol unchanged from the exact-grid run on 7.2.2: NN, FP16 in/out, FP32 compute, N=K=4096,
signed ±1/128 inputs, full 536-solution sweep per shape, paired alternating timing.

| M | default | best | best sol | ratio |
|---|---------|------|----------|-------|
| 640 | 66.2 TF | 127.4 TF | 132119 | 1.93× |
| 768 | 72.3 TF | 124.8 TF | 132202 | 1.72× |
| 896 | 71.8 TF | 127.6 TF | 132207 | 1.78× |
| 1024 | 71.2 TF | 138.9 TF | 132076 | 1.95× |
| 2048 | 139.8 TF | 144.8 TF | 132076 | 1.04× |

Outputs of the default pick and the best candidate are **bit-identical** at every shape tested
(0 raw uint16 mismatches, 0 nonzero-only mismatches, 0.00 max abs diff vs a CPU FP32 reference —
on this input scheme both kernels are exact).

The gap also persists across working-set sizes from 6 MB to 168 MB (1.32–3.13×), so it is not a
cache-residency effect. Solution IDs differ from the 7.2.2 build (expected), but the selection
behavior in the M≈640–1024 band at N=K=4096 is the same. Happy to share the test script
(SHA-256 `557280e8da899cb2f75fb184cc0b95001275ad223a435f7fe5918b070773397b`) and raw output if useful.
