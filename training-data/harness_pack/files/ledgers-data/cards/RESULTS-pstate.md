# AnyChip card 19 — power_state_hold probe (Dec 26, 2026)

Jobs: discovery + `20261226-121845-anychip-pstate-hold-fnprobe2`
(sensor identification), `20261226-122055-anychip-pstate-hold`
(main run, exit 0), `anychip-pstate-hold-power` (20 s power leg).
Raw results: `results-pstate.json`; full sample streams in the PC
job logs.

## The question

Prompted by the NVIDIA "CUDA - Force P2 State" story (a driver flag
that holds compute workloads out of the top power state — memory
clock a step under max while every capability check passes): under a
sustained real compute load, does each of Cory's cards HOLD its top
clocks, or does it sag?

**Answer: no compute-state clock cap on any device. All three HOLD.**
Both discrete cards sustain core clocks *above* their spec-sheet
boost numbers for the full 70 s, and memory clocks sit at their full
GDDR rates the whole time. There is no P2-shaped step anywhere in
the data.

## Verdicts (sustained = median of samples at t ≥ 10 s of a 70 s burn)

Load: fp32 GEMV, the packed-dot harness kernel (fmt 5), 4096×4096.
Bars (pre-registered): HOLDS = sustained mem ≥ 97% of stated max AND
sustained core ≥ 90% of stated max. Maximums are spec-sheet (the
driver's OD range calls are not supported on this driver — below).

| device | core sustained / max | mem sustained / max | activity | power idle → sustained | verdict |
|---|---|---|---|---|---|
| RX 9070 XT | **3285 / 2970 (110.6%)** | **2505 / 2500 (100.2%)** | 100% | not exposed → not exposed | **HOLDS** |
| RX 5700 XT | **1974 / 1905 (103.6%)** | **1742 / 1750 (99.5%)** | 99% | 31 W → 134 W | **HOLDS** |
| iGPU (gfx1036) | **2200 / 2200 (100.0%)** | 2800 (system DDR5 — not graded) | 100% | 54 W → 68 W (package) | **HOLDS** (core only) |

Idle baselines (12 s medians): 9070 XT core 315 MHz / mem 2505 /
activity 3.5%; 5700 XT core 9 MHz / mem 1742 / 31 W / 0%; iGPU core
600 / mem 2800 / 54 W / 0%. Load throughput on the burn shape:
329.2 / 83.0 / 8.5 Gelem/s — the loads were real.

Notes on the numbers:

- The 9070 XT's sustained 3285 MHz is 10.6% *over* the 2970 spec
  boost — this AIB card's silicon boosts past the sheet and stays
  there for 70 s at 100% activity. The 5700 XT likewise sustains
  1974 against a 1905 reference spec. A cap would look like the
  opposite of this.
- The 5700 XT's memory reads 1742–1744, not the nominal 1750: that
  is the card's actual PLL rate (identical at idle and under load,
  and the 9070 reads 2505 against its 2500 nominal the same way).
  A P2-style cap is a *step between states*; a constant rate in
  both states is just the true clock. Graded against 1750 anyway:
  99.5%, far above the 97% bar.
- The iGPU's "memory clock" (2800) is the shared DDR5-5600 system
  memory, not a GPU memory clock — reported, not graded. Its core
  pins at exactly its 2200 spec max for the entire burn.
- Power: PMLog exposes a power sensor on the 5700 XT and the iGPU
  (package-class) but **not on the 9070 XT on this driver** — 9070
  power is unmeasured, not zero. The power leg (20 s burns) also
  cross-checked the clock grades: 5700 core 1974 / mem 1744 and
  iGPU core 2200 reproduced exactly; 9070 core 3298 vs 3285.

## Sensor source — and how it was verified

Windows clock sources, measured rather than assumed:

- **ADL OD5 activity: dead.** Legacy `ADL_Overdrive5_
  CurrentActivity_Get` returns rc −5, the ADL2 variant rc −1, on
  all three adapters. The OverdriveN X2 clock calls return rc 0
  with all-zero buffers. OD5 OD-parameters (clock ranges) likewise
  unsupported — hence spec-sheet maximums, labeled as such.
- **ADL PMLog works** (`ADL2_New_QueryPMLogData_Get`, rc 0). Its
  sensor indices are undocumented in what we have, so they were
  identified *by measurement* in the fnprobe job: index 1 = core
  MHz, 2 = memory MHz, 19 = activity %, 23 = power W. Anchors:
  5700 XT memory 1742–1744 at idle and under a 15 s burn (GDDR6
  14 Gbps), 9070 XT memory 2505 (20 Gbps), iGPU memory 2800 =
  DDR5-5600/2 on a third device, activity 0% at idle → 99–100%
  under burn. The main run re-verified the anchors per device
  before grading (`source_anchor_ok: true` on all three); a failed
  anchor would have voided the grade instead of producing one.
- Adapter names from ADL match the Vulkan enumeration exactly
  (9070 XT / 5700 XT / Radeon(TM) Graphics), each device burned
  through the name-matched Vulkan device.

Process note: the main run's first power sampling had a bug (a
global failure counter let the 9070's missing power sensor disable
power reads for all adapters). It touched only the power column —
clocks and activity were sampled independently — and was fixed
with per-adapter tracking; the 20 s power leg above is the
corrected data. The bug and fix are recorded here rather than
silently patched over.

## 5700 XT fix state during the measurement

Cory's correction (Dec 26, 12:12 PM): the 5700 is measured with our
fix set active, never in its broken/default state. The set, pulled
from our records (`~/memory/topics/gpu-amd.md`, `~/MEMORY.md`,
`VULKAN-LANE.md`, `launch-profiles/qtip-vulkan.sh`), and its state
for this Windows/Vulkan run:

| fix / bypass | state for this run |
|---|---|
| Power flap fix — Linux: `power/control=on` on both functions (until reboot, re-check after reboot) | **Linux-only mechanism; Windows equivalent verified active:** active power scheme = High performance, PCIe ASPM AC index = 0 (Off), read back by the probe before the 5700 burn (`applied: already_off` — nothing had to be changed). The card cannot be power-managed down in this state. |
| Device discipline — pin to one card + name-assert before any load (qtip-vulkan.sh pattern) | **Applied, equivalent form:** every burn ran on the Vulkan device whose enumerated name matches the card, cross-checked against the ADL adapter of the same name. |
| `TENSILE_AUTO_GSU_ALGO=1` (Zinc hipBLASLt corruption guard) | **Not applicable on this route** — HIP/hipBLASLt only; qtip-vulkan.sh documents it is deliberately NOT set on the Vulkan lane (the Vulkan path never loads hipBLASLt/Tensile). This probe's burn is a hand-written GLSL GEMV — no BLAS library is involved at all. |
| hipBLASLt override pick tables (TN/NN GEMM winners, `~/hipblaslt-override`) | **Not applicable on this route** — same reason: hipBLASLt solution indices; the Vulkan lane compiles its own shaders (VULKAN-LANE.md measured Vulkan matching/beating HIP with the tables unapplied). No GEMM library call exists in this probe to apply a pick to. |
| Linux PyTorch `expandable_segments` stays off (gfx1201 corruption) | **Not applicable** — Linux PyTorch allocator setting; this probe is a Windows Vulkan/ctypes process, no PyTorch. |
| From-source gfx1010 libraries (rocBLAS/rocRAND/rocSPARSE/hipSOLVER/MIOpen fills) | **Not applicable on this route** — ROCm-lane artifacts; the Vulkan lane's point is that it needs none of them (VULKAN-LANE.md: "zero from-source library work"). |
| 5700 XT fan control automatic (Dec 23) | Not a measurement input; fans were free to run up under load per Cory's standing order for the day. |

So the 5700's HOLDS grade was earned in the fixed state: power
management locked awake (ASPM Off, High performance), name-asserted
device pinning, on the lane whose own documentation defines which
HIP-side fixes do and do not carry over.

## What this does not claim

- 70 s per device, one load shape (memory-leaning GEMV). A cap that
  only appears under a different load shape or after minutes of
  heat soak is not excluded — it is also not the P2 shape, which is
  a state the driver enters immediately under compute.
- Maximums are spec-sheet numbers (driver range calls dead, above);
  both discrete cards beat theirs, so the verdict does not hinge on
  the sheet being tight.
- 9070 XT power draw under load: unmeasured (no sensor exposed).
