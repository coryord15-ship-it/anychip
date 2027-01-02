# AnyChip Card 10 — Redesign paper tests T2–T12, remaining

Status per test. Full data in the per-test results files.

## T1 — Real-Tensor Tiebreak: DONE (cards 4/5)
fp8_e4m3 wins on real weights; sim winners flipped. See RESULTS-B.md.

## T2 — Tapered-Format Grade: DONE (card 9)
posit16 beats bf16, loses to fp16; HiF8 loses to fp8_e4m3; posit8
saturates. See RESULTS-sim-extension.md.

## T3 — Second-Slot Playoff: BLOCKED
Needs a purchased card (second 9070 XT or MI50 32 GB) in the slot.
No purchase was made or authorized by this run. The pre-registered
bars stand in PAPER.md §5/T3 for whenever a card arrives.

## T4 — Split-Joint Ledger: DONE (card 8)
See RESULTS-crossproc.md. (The decode-slice leg needs a loaded model
server; LM Studio untouched by house rule.)

## T5 — X3D Affinity A/B: DONE — job `anychip-t-x3d-affinity`
`results-x3d.json`. First run failed on untyped ctypes calls (fixed;
a diagnostic job confirmed the API route). L3 enumeration returns a
single zeroed entry on this stack, so CCD masks came from the SMT
layout and the V-Cache side was identified **by measurement**: the
48 MB pointer chase (fits 96 MB L3, not 32 MB) runs 63.5 ns/step on
logical processors 0–11 vs 103.9 ns/step on 12–23 — **the first CCD
(LPs 0–11) is the V-Cache CCD, 1.64× on cache-latency work.**
Streaming dot: no difference anywhere (43.4–43.7 Melem/s). numpy
fp32 GEMM: frequency CCD 722.8 GFLOPS vs V-Cache CCD 656.0 (~10% the
other way; BLAS threads may not follow process affinity exactly —
reported with that caveat). Verdict vs the paper's ≥10% bar: there is
no single right pin — latency/gather-shaped CPU work belongs on
LPs 0–11, dense GEMM on 12–23. Q-tip's CPU-expert fetch is
gather-shaped; the chase is its closest measured analogue.

## T6 — DRAM Characterisation: DONE — job `anychip-t-dram`
`results-dram.json` (numpy-level, live Windows stack, DDR5-5600 kit):
copy 49.97 GB/s (read+write traffic), write 27.9 GB/s, np.sum
"read" 12.8 GB/s (reduction-bound, not a pure bandwidth figure —
labelled as such), random gather 6.6 ns/access (vectorized proxy),
pointer chase over 256 MB 156 ns/step (DRAM + TLB-miss territory).
Kit theoretical peak is 89.6 GB/s; the copy figure is the honest
usable-bandwidth anchor. The EXPO half of T6 needs BIOS changes and
Cory's call — not attempted.

## T7 — Foreign-Memory Consumer Proof: BLOCKED
Needs an FK33 (or equivalent FPGA card) physically in the rig.
None is installed; no purchase was made.

## T8 — Context Ladder Pricing: BLOCKED
Every rung needs Q-tip actually loaded at 16k/32k/64k context.
Q-tip stays down and LM Studio stays untouched under house rules;
the ladder prices nothing until a load is authorized.

## T9 — Holdout Shape Fence: DONE (Vulkan-lane form) — job
## `anychip-t-holdout-fence`, `results-holdout.json`
Batch A's shape (1024×4096) plus four unseen shapes on the 9070 XT.
**fp32 wins at every shape** (72–103 Gelem/s); the packed ordering
below it shuffles by shape (fp4_e2m1 second everywhere; e4m3 best
packed at two shapes, e3m4 at 256×16384). Verdict: the batch A pick
is a region, not a point — "fp32 first on this unpack path" holds
across the fence, and there is no stable packed speed winner, which
is why the packed pick must be made on error (e4m3). The ROCm
kernel-pick form of T9 belongs to the Linux lane and remains open
there.

## T10 — Step 1b Error-Feedback Gate: NOT RUN (by design)
Step 1b is an encode experiment on the own-quantizer, and Cory's
Dec 23 ruling leaves it at "Step 1b is Cory's call" — it was not in
this run's authorization. Its gate stands (rel-L2 vs Q4_K ≤ 1.50×).
Card 11 lands the format-side winners Step 1b will use when called.

## T11 — 5700 Successor Audit: DONE (data audit, no PC)
`results-t11-5700-audit.json`. From the measured registry profile:
gfx1010 has exactly **6 native types of 52** (fp64, fp32, fp16,
int8, complex_fp32, complex_fp64), 1 shimmed (bf16), 45 emulated,
0 absent. Everything modern is emulation at its fp32 rate; stock
FP16 GEMM failed 107/107 shapes on the ROCm library while int8 is
its fast path. Batch B adds: the Vulkan lane decodes bit-exactly on
the card. A successor only has to cover the six native types,
Blender duty, and Vulkan probes — capability does not gate the
swap; the workload inventory does.

## T12 — Power and Thermal Envelope: BLOCKED
No wall-meter or sensor route exists from inside Joe Link jobs on
this box (no LibreHardwareMonitor-class tool installed), and the
soak in T12's design runs Q-tip decode, which stays down. Not
measurable from this lane; recorded, not skipped.
