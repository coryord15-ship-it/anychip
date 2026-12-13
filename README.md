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
- **Type registry** (`dtype_registry.json`, 52 data types) — every type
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

## Evidence on the record

- **Capability campaign (Dec 12, 2026): 260 of 260 cells measured** — all 52
  registry types on all 5 roster devices (RX 9070 XT / gfx1201, RX 5700 XT /
  gfx1010, Ryzen 9 9900X3D CPU, Radeon iGPU / gfx1036, and a CPU+iGPU combo),
  with zero absent-by-argument cells. A format's *error* proved portable
  across devices; only carrier speed changes.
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
- This published copy has machine-specific details (local IPs, hostnames,
  home paths) replaced with placeholders; the tools expect you to point them
  at your own hardware and paths (`library_answers.example.json` shows the
  config-file pattern — the tools never prompt interactively).

## Layout

Core tools at the top level; measured device profiles in `profiles/`; the
test suite in `tests/`; the gfx1010 verification runner in `gfx1010-runner/`;
`TEST-RECORD.md` summarizes the local test evidence.

## License

MIT — see `LICENSE`.
