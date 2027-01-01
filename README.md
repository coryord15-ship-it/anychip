# AnyChip

**AI on any chipset.** AnyChip is a tools suite for bringing up AI workloads on
hardware the vendor stack forgot — or hasn't reached yet. Point it at a device
and it **probes** what is actually there, **lists** what the device can do,
**watches** for drift and known failure modes, **builds** the libraries that
are missing, **measures** instead of assuming, and **grades** every claim
against a floating-point-64 anchor.

It was built in December 2026 to answer one question honestly: *what can this
hardware really do?* — including an RX 5700 XT (gfx1010) that stock ROCm 7.2.4
ships no working FP16 library for at all.

**Status:** Experimental, measured on one rig (Ryzen 9 9900X3D,
RX 9070 XT, RX 5700 XT, ROCm 7.2.4). These numbers are from that machine
and aren't promises about yours. On your hardware the tools start from
*unknown* and measure — that is the point of the suite.

## 60-second quickstart

```bash
git clone https://github.com/coryord15-ship-it/anychip.git
cd anychip
pip install -e .[dev]

anychip-doctor        # runtime health check: layers report PASS / FAIL /
                      # UNKNOWN with evidence (UNKNOWN on a machine
                      # without ROCm — never a fake PASS)
anychip-check --target gfx1201 --rocm-path /opt/rocm
                      # layer-by-layer readiness for one gfx target
anychip-predict --shape 1024,2048,2048
                      # roofline prediction for a GEMM shape

python3 -m pytest     # the suite is CPU-only; GPU-marked tests skip
                      # with a stated reason
```

Reading the doctor's output: each section names the layer it checked,
the verdict, and the evidence it rests on. A layer that cannot be
evaluated says UNKNOWN and says why — treat UNKNOWN as "not measured",
never as "fine".

## What it does

- **Detector / conductor** — surveys a machine, identifies devices, probes
  them one announced step at a time, and narrates what it finds in plain
  language. Detection is read-only; probing is explicit.
- **Readiness checker** (`gfx_target_check2.py`) — checks a gfx target layer
  by layer (compiler, device libraries, rocBLAS, Tensile, installed
  libraries). Any layer can independently break enablement; each gets its own
  verdict with evidence.
- **Doctor** (`rocm_doctor.py`) — runtime smoke tests, gotcha rules
  (`gotchas.yaml`), version-probing library adapters, drift checks against a
  lockfile (`upstream.lock.json`). An unknown failure stops and is quoted
  verbatim — the playbook (`playbook.py`) never improvises a diagnosis.
- **Kernel-pick tool** (`winner_registry.py`, `winners.json`) — a registry of
  measured kernel winners per shape, with a fingerprint gate; inspect, apply,
  remove, verify.
- **Roofline predictor** (`gemm_predict.py`) — predicts GEMM performance from
  device specs (see `spec-5700xt.json`, `dossier-5700xt.json`) and guides the
  scanner to the shapes worth measuring.
- **lib_build** — when a library is absent for a target, builds it from source
  into a side prefix. Stock installs are never modified.
- **Type registry** (`dtype_registry.json`, 98 registered types: 52 measured
  and 46 candidates) — every type
  carries its name, anatomy, what it was created for, and its sources. House
  (experimental) types live separately in `house_types.json`.
- **Capability table** (`capability_table.py`, `profiles/`) — devices × types,
  each cell graded **native, shimmed, emulated, or absent** — filled by
  measurement only. Unmeasured means *unknown*, never assumed. "Absent" is
  claimed only after a documented failed attempt, quoted verbatim.
- **Type-design kit** (`type_profiler.py`, `format_simulator.py`,
  `type_sweep.py`) — profiles real tensors, simulates candidate formats, and
  sweeps them against the incumbents.
- **authkit** (`authkit.py`) — the real-world authentication exam: a format
  earns its grade end-to-end, inside a real model, on real workloads.

## The grading ladder

**Found → Verified → Authenticated.** A type is *verified* when it is measured
on silicon against the FP64 anchor in the same session. It is *authenticated*
only when it survives an end-to-end real workload — perplexity and token
agreement inside a real model, against a pre-registered tolerance. Only the
authenticated rung earns a Final (F-grade) code. The device under test never
grades its own homework: a different device (or the CPU FP64 anchor) holds the
answer key, and performance claims rest on same-session comparisons only.

## Headline result: the kernel-pick registry (gfx1201, FP16)

Stock hipBLASLt's heuristic picks a slow kernel for a band of LLM-shaped
FP16 GEMMs on the RX 9070 XT. The registry (`winners.json`, built by
`winner_registry.py` from `kernel_pick2.py`, cross-checked against
`tests/fixtures/expected.json`) records **14 shapes** whose stock pick
was verified bad and is corrected by the override, plus **1 healthy
control** the override leaves untouched. All measurements are TFLOPS
(higher is faster), RX 9070 XT, ROCm 7.2.4, Dec 11, 2026.

| Shape (M×N×K) | Stock TF | Override TF | Speedup | Basis | Same-session interleaved A/B | Source |
|---|---|---|---|---|---|---|
| 128×2048×2048 | 33.4 | 50.8 (sweep best) | pick only — speed a wash | Dec 11 sweep | yes: 51.25 → 38.64 (override slower that evening) | kernel_pick2.py:37, AB:67 |
| 256×2048×2048 | 72.1 | 105.7 (sweep best) | 1.47× | Dec 11 sweep | no | kernel_pick2.py:38 |
| 512×2048×2048 | 108.4 | 150.7 (sweep best) | 1.39× | Dec 11 sweep | no | kernel_pick2.py:39 |
| 640×2048×2048 | 73.0 | 115.28 (sustained) | 1.58× | Dec 11 sustained override | no | kernel_pick2.py:40 |
| 768×2048×2048 | 85.0 | 144.1 (sweep best) | 1.70× | Dec 11 sweep | no | kernel_pick2.py:41 |
| 896×2048×2048 | 85.7 | 130.34 (sustained) | 1.52× | Dec 11 sustained override | no | kernel_pick2.py:42 |
| 1024×2048×2048 | 45.6 | 150.5 (sustained) | 3.30× | Dec 11 sustained override | yes: 34.36 → 115.95 (3.37×) | kernel_pick2.py:43, AB:65 |
| 3712×2048×2048 | 70.3 | 145.0 (sustained) | 2.06× | Dec 11 sustained override | yes, inconclusive: 114.82 → 113.87 (stock picked a good kernel itself that session) | kernel_pick2.py:44, AB:64 |
| 128×4096×4096 | 83.7 | 125.4 (sweep best) | 1.50× | Dec 11 sweep | no | kernel_pick2.py:45 |
| 256×4096×4096 | 84.0 | 164.3 (sweep best) | 1.96× | Dec 11 sweep | yes: 62.60 → 121.53 (1.94×) | kernel_pick2.py:46, AB:68 |
| 640×4096×4096 | 83.4 | 154.5 (sweep best) | 1.85× | Dec 11 sweep | no | kernel_pick2.py:47 |
| 768×4096×4096 | 89.5 | 171.6 (sweep best) | 1.92× | Dec 11 sweep | no | kernel_pick2.py:48 |
| 896×4096×4096 | 88.0 | 154.0 (sweep best) | 1.75× | Dec 11 sweep | no | kernel_pick2.py:49 |
| 1024×4096×4096 | 83.5 | 168.4 (sustained) | 2.02× | Dec 11 sustained override | yes: 65.88 → 128.28 (1.95×) | kernel_pick2.py:50, AB:66 |
| 2048×4096×4096 (control) | 157.0 | 157.06 — unchanged pick | 1.00× | Dec 11 session | yes: 131.01 → 131.16 | kernel_pick2.py CONTROL, AB:63 |

**14, not 16.** Older shorthand in the owner's notes describes "16
shapes improved, 0 harmed." The raw record does not support it: three
sources that cross-check each other (`winners.json`,
`kernel_pick2.py`'s VERIFIED table, `tests/fixtures/expected.json` —
the cross-check itself is a test, `tests/test_winner_registry.py`)
agree on 14 corrected picks + 1 control, and no 15th or 16th winner
exists in any of them. Of the 14, **13 are speed wins on at least one
measurement basis** (3 confirmed by same-session interleaved A/B,
job 20261211-201825-phase1-ab), and **1 — 128×2048×2048 — is a pick
correction only**: its warm speed is a wash, its evening A/B read the
override *slower*, and its verification gate was pick-only from the
start for exactly that reason. So "0 harmed" holds for pick
correctness, not as a blanket speed claim, and this table doesn't make
it. Two more honesty notes the record itself carries: the 3712 shape's
daytime stock figure (70.3 TF) did not reproduce in the evening A/B —
stock picked a good kernel itself that session, so its A/B is
inconclusive, not a confirmed win; and the control's 157 TF Dec 11
session level did not reproduce either (the evening A/B read ~131 TF
both ways) — same-session equality is the valid claim, so 157 is not a
headline number here.

Upstream: the heuristic issue is
[ROCm/rocm-libraries#16604](https://github.com/ROCm/rocm-libraries/issues/16604);
the TensileLite packed-FP16 fix is
[PR #17735](https://github.com/ROCm/rocm-libraries/pull/17735); the
gfx1310 rocBLAS build is
[PR #17721](https://github.com/ROCm/rocm-libraries/pull/17721).

## Evidence on the record

- **Capability campaign (Dec 12, 2026): 260 of 490 grid cells measured** —
  all 52 measured registry types on all 5 roster devices (RX 9070 XT /
  gfx1201, RX 5700 XT / gfx1010, Ryzen 9 9900X3D CPU, Radeon iGPU / gfx1036,
  and a CPU+iGPU combo), with zero absent-by-argument cells; the 46
  candidate types (registry v4/v5) are registered but unmeasured. A
  format's *error* proved portable across devices; only carrier speed
  changes.
- **FP8 campaigns (Dec 31, 2026 – Jan 1, 2027):** the FP8 Hammer (1,990
  tests), the 2,000-idea FP8 campaign (final ledger 1,789 DONE / 4
  ANSWERED / 183 BLOCKED / 24 NOT-RUNNABLE), picker waves 2–4, and the
  WHY phase are recorded under `campaigns/` — including the correction
  of the Dec 12 "no fast FP8 NN kernel" claim (NN kernels exist, just
  slower) and the confirmation of native INT4 WMMA on gfx1201
  (185.2 TOPS as first recorded — the original 370.4 figure
  carried a 2× MAC-count error, corrected Jan 1, 2027;
  rig-measured, library-unexposed — see the gfx1201 profile's
  substrate section).
- **Authentication campaign (Dec 12–13, 2026):** five formats authenticated on
  every resident test bed and again under whole-model spill (a 35B-class MoE
  model split across GPU, CPU, RAM, and disk):
  **f16_e4m11, blk_int8el_b16, B8-X2, B8-X1, blk_f8_e4m3_b32** — spill damage
  within ±2% on every authenticated format, with a falsification control
  (F4-X1) collapsing exactly as designed, proving the exam can still fail a
  bad format. Final grades awarded: **B8-X1 → B8-F1, B8-X2 → B8-F2**.
- **The gfx1010 road:** stock ROCm ships no Tensile library for gfx1010 in
  either hipBLASLt or rocBLAS (stock FP16 failed 107 of 107 shapes); the
  from-source rocBLAS built with these tools measured 107 of 107. The suite's
  kernel-pick work on the 9070 XT (gfx1201) likewise stands on measured,
  same-session A/B promotion only.

The full 5700 XT test record lives in the sister repo:
[rx5700xt-rocm](https://github.com/coryord15-ship-it/rx5700xt-rocm).

## Honest limits

- The profiles in `profiles/` are measurement records for the roster devices
  above. On new hardware the cells start *unknown* and are filled by running
  the tools — that is the point of the suite.
- House formats are experimental (X-grade) until the authentication exam
  earns them a Final code; the registry says which is which.
- Formats buy memory, not speed, until a kernel reads them natively: the
  authentication exam dequantizes ahead of time by design, and no live
  packed-format kernel speed is claimed anywhere in this repo.
- The tools in this published copy have machine-specific details (local
  IPs, hostnames, home paths) replaced with placeholders or repo-relative
  paths; the tools expect you to point them at your own hardware and
  paths (`library_answers.example.json` shows the config-file pattern —
  the tools never prompt interactively). The raw records under
  `evidence/` keep the original machine paths exactly as recorded —
  a rewritten log is no longer a record.

## Layout

Core tools at the top level (a flat module set — the tools import each
other by bare module name, and `pyproject.toml` installs them as
top-level modules so that keeps working); measured device profiles in
`profiles/`; the test suite in `tests/`; the gfx1010 verification
runner in `gfx1010-runner/`; `TEST-RECORD.md` summarizes the local test
evidence; and `evidence/` holds the primary records — the one-off job
scripts and their outputs (`evidence/jobs/`) and the panel-packet
material (`evidence/excerpts/`) — moved, never edited.

## License

MIT — see `LICENSE`.
