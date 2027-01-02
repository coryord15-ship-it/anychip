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

If an AI assistant will run these steps, the owner and the assistant
should read
[Running AnyChip with an AI assistant](AGENTS.md#running-anychip-with-an-ai-assistant)
first. The preferred path is for the owner to launch
`anychip firsttimer --sha <SHA>` once on the target machine (`--sha` is required), from
inside an existing clone (`python -m anychip.firsttimer --sha <SHA>`
before the package is installed). The assistant then reads
`results/first-timer/<timestamp>/summary.json` and `SUMMARY.md`.
The owner can also approve the listed manual steps for one pinned
commit before install or tests.

Repository access: this repository is public. Cloning does not
need a token. The owner can use `gh auth login`, a read-only
deploy key for that one machine (`ssh-keygen -t ed25519`, add it
as a deploy key with write access unchecked, then clone over SSH),
or a fine-grained personal access token limited to this repository
with Contents read-only. Offline, someone with access can run
`git bundle create anychip-<sha>.bundle <sha-or-main>`; the runner
then runs `git bundle verify`, clones from the bundle, and checks
that `git rev-parse HEAD` equals the approved SHA. Never paste
tokens into chat, logs, or results files. If an AI runner finds
no credential, it stops and asks the owner.

```bash
git clone https://github.com/coryord15-ship-it/anychip.git
cd anychip
pip install -e .[dev]

# Start here: LEARNING.md and chips/LAYOUT.json
anychip inventory
anychip chip init --device gpu0
anychip coverage gfx1201
anychip validate chips/amd/gfx1201

anychip detect        # list devices via every vendor adapter
                      # (ROCm, Vulkan, CPU; CUDA and Intel record a wall)
anychip inventory     # every chip, merged across adapters; --device/--class/--system
anychip questions stats
                      # Phase 12 per-format question counts from the expander
anychip dtype-matrix stats
                      # Phase 13 family x dtype cell counts
anychip ids resolve --offline --query pci_id=1002:13ff
                      # allowlisted ID lookup (CI uses FIXTURE snapshots)
anychip ai-boxes list
                      # Phase 11 AI-box families (Strix Halo, DGX Spark, Mac)
anychip ai-boxes report --box all --out /tmp/ai-box-cards
                      # AI-box report cards; every row UNVERIFIED
anychip plan --catalog planned --json --out /tmp/plan
                      # Phase 14 scheduler dry-run (JSON)
anychip mcp           # MCP stdio server for any AI with command access
anychip report gfx1201
                      # silicon report card: claimed vs measured,
                      # Markdown + HTML (also gfx1010, 9900x3d)
anychip gaps gfx1201  # ranked exposure-gap table (silicon / compiler /
                      # library) and a JSON record
anychip fixpack v_wmma_iu4
                      # DRAFT fix pack for one finding (never posts)
anychip regress --a <run> --b <run>
                      # stack/driver regression diff (Markdown + JSON)
anychip regress --stale
                      # list verdicts whose stack no longer matches the lock
anychip gpu-probes list
                      # Phase 6 non-AI GPU probe families + live commands
anychip cpu-probe --smoke --out /tmp/cpu-smoke
                      # Phase 7 CPU probes (CI smoke; live is the owner step)
anychip platform-probes list
                      # Phase 8 platform / power / reliability families
anychip samples list  # Phase 9 unit-to-unit variation
anychip census --device gfx1201
                      # Phase 9 read-only enabled-unit census
anychip export --sign --out bundle.json
                      # Phase 10 signed public results bundle
anychip verify bundle.json
                      # check environment hash, result hash, signature
anychip import bundle.json
                      # round-trip a verified bundle onto the local card
anychip --private export --sign --out bundle.json
                      # fully local; redacts serials, hostnames, usernames
anychip-doctor        # runtime health check: layers report PASS / FAIL /
                      # UNKNOWN with evidence (UNKNOWN on a machine
                      # without ROCm — never a fake PASS)
anychip-check --target gfx1201 --rocm-path /opt/rocm
                      # layer-by-layer readiness for one gfx target
anychip-predict --shape 1024,2048,2048
                      # roofline prediction for a GEMM shape

python3 -m pytest     # the suite is CPU-only; GPU-marked tests skip
                      # with a stated reason

python3 battery_scheduler.py --dry-run --out /tmp/battery-dry
                      # staged all-format battery, simulated on CPU
python3 battery_scheduler.py --dry-run --catalog dtype-matrix --plan-only --out /tmp/dtype-plan
                      # Phase 13 dtype-matrix cells after the applicability filter
python3 battery_scheduler.py --dry-run --catalog ai-boxes --plan-only --out /tmp/aibox-plan
                      # Phase 11 AI-box families x boxes
```

Reading the doctor's output: each section names the layer it checked,
the verdict, and the evidence it rests on. A layer that cannot be
evaluated says UNKNOWN and says why — treat UNKNOWN as "not measured",
never as "fine".

## What it does

- **Silicon report card** (`specs/`, `report_card.py`, `anychip report`) —
  claimed vs measured per chip, graded MATCH / BEATS / MISSES / UNVERIFIED
  under the 5% tolerance in `specs/README.md`. Claimed numbers are entered
  only with a source URL. Missing data is UNVERIFIED, never a guess.
  Sample cards live in `reports/`. The Graphics / media section is fed
  from Phase 6 probe records (`anychip gpu-probes`). The Exposure gaps
  section is fed from the Phase 3 census (`anychip gaps`). Each verdict carries an Expiry
  column: `current`, `unmeasured`, or `STALE` when the lock no longer
  matches the stack the verdict was measured on.
- **Exposure-gap report** (`isa_diff.py` census, `exposure_gaps.py`,
  `anychip gaps`) — for every instruction family, three levels: silicon/ISA
  has it; the compiler accepts it (device-pass `__has_builtin` /
  compile-and-emit — a host-pass sweep is a known false "not exposed");
  a shipping library exposes it, with version. Left-on-the-table is
  raw/library only when both numbers exist and share kind and unit;
  otherwise UNVERIFIED. Kernel microbenchmarks are never mixed with
  library GEMM or tok/s. Each row carries an `upstream` pointer into
  `findings-ledger.json` when a match exists, plus a duplicate-search
  placeholder. Nothing is posted upstream.
- **Fix packs** (`fixpacks/`, `anychip fixpack <finding-id>`) — suggested
  software for a finding, always a draft. Bad kernel picks emit
  Tensile/hipBLASLt logic-table entries from `winners.json`. Exposure
  gaps emit a minimal kernel/wrapper around the unexposed builtin.
  Missing paths emit the gfx1010 side-prefix / emulation fallback.
  Docs gaps emit a docs patch. Every pack carries a repro script,
  before/after numbers from repo evidence (or `not yet measured`), a
  sentinel-set regression plan, and the findings-ledger duplicate-search
  result or placeholder. Every output is marked `DRAFT - NOT POSTED`.
  Search existing upstream issues/PRs first and reply there; nothing
  posts without Cory's approval; if upstream does not move in 7 days
  the finding goes to our own page.
- **Platform probes** (`platform_probes/`, `anychip platform-probes`) —
  Phase 8 families the battery scheduler can order
  (`--catalog platform-probes`): PCIe/DMA bandwidth and latency
  (pinned vs pageable; link gen/width from sysfs/lspci), NVMe and
  USB4 throughput (fio read-only / temp-file only), power transients
  with the sensor's real update interval, thermals (edge / junction /
  memory) and throttle behavior, error/recovery, and perf/W per
  format. Destructive hang tests default off (`--allow-destructive`).
  The report card gains a Platform section and a Perf/W column on
  compute rows. Missing live data is UNVERIFIED. Fixture files are
  labelled FIXTURE DATA. Live commands are in `platform_probes/LIVE.md`.
- **Unit variation and enabled-unit census** (`samples/`,
  `unit_variation/`, `anychip samples`, `anychip census`) — Phase 9
  multi-sample mode for the same SKU: clock, voltage, leakage proxy
  (power at the observed clock and voltage where sensors allow), and
  throughput spread. The `samples/` schema stores sample id, serial
  hash (never raw serials), SKU, board vendor, BIOS/VBIOS version,
  and stack pin. Statistics are mean, sample stdev, min/max, and
  percentiles. Community-submitted samples are accepted by the schema
  with signature fields left null until Phase 10 signing. The
  enabled-unit census is read-only (rocminfo / KFD topology / DRM
  sysfs / Vulkan for GPU CUs, WGPs, SEs; cores/CCDs for CPU) and
  records fused-off units when both enabled and claimed counts are
  readable. No unlocking, flashing, register writes, or clock/voltage
  changes. Owner expectation for the RX 9070 XT: full Navi 48, 64
  CUs; live confirmation is the owner's step. Missing census or
  sensor paths record a wall and use a fallback reader when a
  legitimate alternative exists. The report card gains a Unit
  variation section. Fixture files are labelled FIXTURE DATA. Live
  commands are in `unit_variation/LIVE.md`.
- **Trust, sharing, and vendor privacy** (`trust/`, `anychip export`,
  `anychip verify`, `anychip import`) — Phase 10 signed results.
  Each run carries an environment hash (device identity,
  driver/ROCm/clang, OS, stack pin from `upstream.lock.json`, tool
  version/commit, sclk stamp) and a result hash, signed with the
  submitter's Ed25519 key (`cryptography`). Signing choice and why:
  `trust/SIGNING.md`. The public bundle schema is
  `submissions/schema.json`. `anychip import` round-trips a verified
  bundle onto the local report card. `--private` stays fully local
  and redacts serials, hostnames, and usernames. The public
  chip-matrix starter lives in `matrix-repo-template/` (the owner
  creates the separate public GitHub repo). Rig-measured microbench
  numbers are labelled rig-measured and are never presented as the
  chip ceiling. Kernel microbench is never mixed with workload
  numbers. Nothing is posted upstream.
- **CPU probes** (`cpu_probe.py`, `cpu_probes/`, `anychip cpu-probe`) —
  Phase 7 families the battery scheduler can order: instruction
  latency/throughput, cache/memory/core-to-core maps, AVX-512 cost,
  boost/wake, and mitigation cost. The 9900X3D report card carries a
  V-Cache CCD vs standard CCD comparison. Live measurements are the
  owner's step. Smoke mode compiles and runs on generic x86 Linux.
  Fixture files are labelled FIXTURE DATA. Rows without live data are
  UNVERIFIED. A draft LLVM Znver5 scheduling-model generator writes
  `upstream-drafts/llvm-znver5-sched/` marked `DRAFT - NOT POSTED`.
- **Driver/stack regression tracking** (`regress.py`, `anychip regress`,
  `campaigns/sentinel-set.json`) — generalizes the 9-item sentinel set.
  `anychip regress --a <run> --b <run>` loads sentinel (or `--full`)
  results recorded on two stacks and emits a diff: N cells slower, M
  faster/fixed, K changed verdict, with a configurable `--noise`
  threshold and per-cell boundary fields (device, driver, ROCm, clang,
  shape, date). Markdown + JSON. Every verdict and finding is tied to
  `upstream.lock.json`; when the current lock differs from the stack a
  verdict was measured on, the report card flags it STALE.
  `battery_scheduler.py --sentinel-set` runs the 9-item set first on a
  new stack, reusing the existing sentinel hooks.
- **Non-AI GPU probes** (`gpu_probes/`, `anychip gpu-probes`) — six
  battery families the scheduler can order (`--catalog gpu-probes`):
  graphics pipeline (Vulkan raster/shader, texture filter, compiler
  ISA/VGPR/spills), frame-time p50/p99/p99.9, ray tracing by scene
  type, video encode/decode (hardware vs claimed; VMAF/PSNR when
  available), FP64 throughput and ULP vs binary64, and memory-model
  litmus tests. Each family has a CPU-testable harness. Live commands
  for the RX 9070 XT are in `gpu_probes/LIVE.md`. CI has no GPU;
  fixture files are labelled FIXTURE DATA. The report card Graphics /
  media section is fed from live records; a row with no live field
  stays UNVERIFIED.
- **Vendor adapters** (`adapters/`, `anychip detect`) — one interface for
  every chip: enumerate devices, read identity, read sensors, compile and
  run a probe, list ISA. ROCm wraps the existing doctor / checker /
  rocm-smi reader; Vulkan is the cross-vendor baseline; CPU reads
  `/proc`, `/sys`, and cpuinfo. CUDA enumerates NVIDIA devices through nvidia-smi; a missing
  tool is a recorded wall. Intel oneAPI/Level Zero remains a stub
  whose unavailable path is a recorded wall. Metal is the Apple
  Silicon adapter. Device profiles carry
  `vendor` and `adapter`. When a gfx1010 library path is missing, the
  ROCm adapter points at the pinned `gfx1010-installs-rocm7.2.4`
  release assets and does not download them.
- **Detector / conductor** — surveys a machine, identifies devices, probes
  them one announced step at a time, and narrates what it finds in plain
  language. Detection is read-only; probing is explicit.
- **Battery scheduler** (`battery_scheduler.py`) — runs the all-format
  measurement grid in the approved staged order (validity and census,
  pilot, value-per-time full runs, deepest cells last). Dry-run mode
  simulates the battery on CPU. See **Staged battery** below.
- **Question battery** (`questions/`, `anychip questions`) — Phase 12
  expands the 2,000-idea type-neutral catalog to every dtype-registry
  format. The loader imports committed `FORMAT-ROSTER.md`,
  `GRID-RULES.md`, `QUEUE.md`, `ideas.json`, and `fp8run-*.md`
  when those files are present; otherwise it uses FIXTURE DATA keyed
  by the committed FP8 ledger ids and families. The expander writes a
  per-format set with as-is / adapt / format-only applicability and
  adaptation notes. Posits and LNS are accuracy-only. Each format
  gets a ledger (BLOCKED is not a status: former FP8 BLOCKED rows
  get a native/built/emulated path or a recorded wall). Report cards
  show asked / answered / wall per format. Every row stays
  UNVERIFIED until a live run. Live commands: `questions/LIVE.md`.
- **Dtype-matrix families** (`dtype_matrix/`, `anychip dtype-matrix`) —
  Phase 13 registers packed SIMD, WMMA/SWMMAC wave size, denormal/FTZ,
  scale-factor storage, asymmetric zero-point, conversion pairs, LDS
  banks, grouped MoE GEMM, decode launch overhead, reduction order,
  atomics, shuffle/DPP, cache hints, KV-cache K vs V, rounding modes,
  signed/unsigned dots, perf/watt, H2D rate, FMA contraction, 2:4
  sparsity, output dtype, quantized gather, format-switch cost, plus
  batch invariance, a data-dependent timing probe, and a Strix Halo
  bandwidth-capped roofline model. The Phase 12 per-type filter drops
  cells that do not apply. Live commands: `dtype_matrix/LIVE.md`.
  Strix Halo live data stays UNVERIFIED until the box exists.
- **AI boxes and Macs** (`ai_boxes/`, `anychip ai-boxes`) — Phase 11
  adapters and battery for unified-memory AI boxes. Apple/Metal reads
  `system_profiler`, `powermetrics`, Metal feature sets, and MLX, and
  reuses the Phase 13 Apple identity keys. Strix Halo uses the Phase 1
  ROCm and Vulkan adapters. DGX Spark uses the CUDA adapter (the Phase 1
  stub is now real). Claimed specs live in `specs/` with a source on
  every vendor value; unsourced fields stay UNVERIFIED. Inventory
  classifies these boxes as `soc-unified` for per-chip and system runs.
  Twelve families cover unified memory, bandwidth roofline, prefill vs
  decode, long-context falloff, backend shootout, NPU reality, native vs
  emulated formats, small-chassis thermals, two-box clustering, sharing
  the box, perf/W and idle draw, and non-chat workloads. Kernel-bench
  TF/TOPS stay separate from real-generation tok/s. Owners submit signed
  results through the Phase 10 path. Cory's Strix Halo becomes the first
  in-house box once bought. Live commands: `ai_boxes/LIVE.md`.
- **AI driver** (`driver/`, `anychip mcp`, `anychip plan|run|submit`,
  `RUNBOOK.md`) — Phase 14. Any AI with command access can drive the
  suite through MCP (stdio) or `--json` CLI. Dry-run is the default.
  Live needs `--live`. Destructive tests need a one-time code from
  `anychip confirm` on the local terminal. Signing keys never leave
  the PC. Nothing posts upstream. Sequence: detect → plan → run →
  verify → report → optional submit.
- **ID resolver** (`ids/`, `anychip ids resolve`) — unknown PCI IDs,
  gfx targets, CPUID, and the other platform identity keys are looked
  up only in the allowlisted sources in `ids/allowlist.json`. Results
  are provenance `looked-up`. Hardware facts win. New matches are a
  PR diff against `ids/known-devices.json`, never auto-pushed. Live
  commands: `ids/LIVE.md`.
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
- **Capability table** (`capability_table.py`, `chips/<vendor>/<chip-id>/profile.json`) — devices × types,
  each cell graded **native, shimmed, emulated, or absent** — filled by
  measurement only. Unmeasured means *unknown*, never assumed. "Absent" is
  claimed only after a documented failed attempt, quoted verbatim.
- **Type-design kit** (`type_profiler.py`, `format_simulator.py`,
  `type_sweep.py`) — profiles real tensors, simulates candidate formats, and
  sweeps them against the incumbents.
- **authkit** (`authkit.py`) — the real-world authentication exam: a format
  earns its grade end-to-end, inside a real model, on real workloads.

## Staged battery

A full out-of-the-box battery run follows the order approved for this
suite. `conductor.py` still plans card bring-up (survey, clocks/thermals
baseline, builds, probes). After that, `battery_scheduler.py` owns the
measurement grid:

0. **Validity and census.** Clock/power state, thermals, and timer
   resolution first (`power_state_hold.py`), then which path exists per
   format: native, built, or emulated. `BLOCKED` is not a battery
   status. Every cell is assigned a run path; a wall hit while running
   is written as a result.
1. **Pilot.** Every cell once, smallest size, one rep. This is the
   complete shallow map. The scheduler fits a per-probe-family cost
   model (time vs size and reps) and prints/saves an ETA for the full
   run (`eta.json`).
2. **Full runs by value per unit time.** Flagged anomalies, DZ4/FP4
   legs, and new substrate finds (INT4 WMMA, SWMMAC) go first;
   long-tail formats later. Cells that share an expensive setup
   (loaded checkpoint, compiled kernel) are grouped. `--group-by`
   chooses the key; measured setup costs are recorded in `state.json`.
3. **Slowest/deepest cells last.** A run can stop at any time and
   still leave a complete map, shallower at the tail.

Safeguards on every stage: a sentinel cell every `--sentinel-every`
cells (default 25) flags drift beyond `--drift-threshold`; order
inside each group is a shuffle with a recorded `--seed`; each finished
cell is appended to `results.jsonl` with boundary fields (device,
ROCm/driver/clang, shape, layout, accumulator, date, job id);
`--resume` skips cells already on disk.

The unfiltered planned catalog is 98 registry types × 7 probe
families × 4 layouts × 4 sizes (10,976 cells). A per-type
applicability filter drops non-GEMM types (`power_state_hold`,
`rotation_incoherence`, quant methods, and the other non-operand
kinds) so they no longer receive GEMM cells. The scheduler prints
how many cells the filter removes. Dry-run uses a small fake catalog
unless you pass `--catalog planned`. `--catalog questions` orders
the Phase 12 question axis; `--plan-only` prints the expander's
true per-format counts.

```bash
# CPU-only simulated run (this is the path CI and a GPU-less machine use)
python3 battery_scheduler.py --dry-run --out /tmp/battery-dry --seed 1

# write the staged plan without running cells
python3 battery_scheduler.py --dry-run --catalog planned --plan-only --out /tmp/battery-plan
python3 battery_scheduler.py --dry-run --catalog questions --plan-only --out /tmp/q-plan

# resume after a crash; finished cells are not redone
python3 battery_scheduler.py --dry-run --resume --out /tmp/battery-dry
```

Live mode (`--live`) binds a torch GEMM harness when torch and a
ROCm/CUDA device are present. Torch is optional and imported lazily.
If torch or the device is missing, each cell is a wall with reason
`no torch device`. Timings are never faked.

What a live planned-catalog cell measures: one square GEMM at the
cell size and layout. `rank_flip_block_scale` and the other planned
GEMM families are that same plain GEMM in the torch harness; the
family name does not add a rank-flip or block-scale kernel. Each
measured cell does at least 3 warm-ups and 5 timed repeats with
device events and synchronization. Shapes of 64 and 256 repeat the
GEMM inside each timed rep so the clock clears launch overhead, and
the record stores `inner_iters`. The result records every rep,
median/min/max, setup time, and TFLOP/s or TOP/s from
`2*M*N*K*inner_iters`. Native paths are used only when torch supports the dtype
on that device: fp32, fp16, bf16, fp64, int8 via `torch._int_mm`
when available, and fp8 e4m3/e5m2 via `torch._scaled_mm` when
supported. If there is no native path and no verified emulation yet,
the cell is `needs-emulation` with reason `no native path and no
verified emulation yet`. The run writes `emulation-todo.json` with
those formats and cell counts. Non-GEMM families with no harness
stay walls.

`--device` pins HIP/CUDA visibility to that inventory device and
continues into the battery. Stage 0 census probes dtypes on the
selected device; it does not copy paths from other chips' profiles.
A background sampler reads the chosen device's amdgpu hwmon at about 4 Hz. If no sensor matches that PCI address, power is recorded as unavailable. `--quick`
stops after stage-0. `--deep` adds 4096, 8192, 2048x2048x4096, and 16384 when free VRAM allows. `anychip soak` walks the planned processor, format, input-set, and backend grid, checkpoints `state.json`, and writes coverage in `STATUS.md`. `firsttimer --soak` passes that run through. `anychip census --pinned` reruns the owner-rig hand census and fails a gated cell when the engine is below 90% of the hand number (more than 10% under). The command prints that tolerance. The live child sets `HIPBLASLT_WORKSPACE_SIZE` to at least 32 MiB. `--max-cells` and `--formats` limit a sanity
run. Submission output is `summary.json` plus `results.jsonl.gz`,
redacted and kept under the 1 MiB guard cap.

```bash
# Use the interpreter that already has torch. Do not install into it.
<venv-with-torch>/bin/python -m live_battery --live --catalog planned --device gpu0 --out /tmp/anychip-live
python3 -m anychip.firsttimer --sha <SHA> --torch-python <venv-with-torch>/bin/python
python3 -m anychip.firsttimer --sha <SHA> --torch-python <venv-with-torch>/bin/python --formats fp16 --max-cells 4
python3 -m anychip.firsttimer --list-torch
anychip run --live --catalog planned --device gpu0 --quick --out /tmp/anychip-stage0
anychip run --live --catalog planned --device gpu0 --formats fp16,fp32 --max-cells 4 --out /tmp/anychip-sanity
```

The gfx1010 verification runner (`gfx1010-runner/`) reads box paths
from CLI flags, `ANYCHIP_PROBE_FP16` /
`ANYCHIP_HIPBLASLT_GFX1010_INSTALL`, or a JSON config
(`gfx1010-runner/box_paths.example.json`). Historical defaults are
unchanged. The Stage 9 probe is committed at
`gfx1010-runner/probe_fp16.cpp` (byte-exact copy of the box file);
point `ANYCHIP_PROBE_FP16` at that copy to use it. Provenance is in
`gfx1010-runner/PROBE-FP16-MISSING.md`. The live harness binding
spec is `gfx1010-runner/HARNESS.md`.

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

- The profiles in `chips/<vendor>/<chip-id>/profile.json` are measurement records for the roster devices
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
top-level modules so that keeps working); vendor adapters in
`adapters/`; draft fix packs in `fixpacks/` and
`upstream-drafts/fixpacks/`; claimed SKU specs in `specs/`; generated
report cards in `reports/`; measured device profiles in
`chips/<vendor>/<chip-id>/`; the test suite in `tests/`; the gfx1010 verification
runner in `gfx1010-runner/`; the staged battery scheduler is
`battery_scheduler.py`; `TEST-RECORD.md` summarizes the local test
evidence; and `evidence/` holds the primary records — the one-off job
scripts and their outputs (`evidence/jobs/`) and the panel-packet
material (`evidence/excerpts/`) — moved, never edited.

## License

MIT — see `LICENSE`.

## Who drives this project

AnyChip is driven by an AI. The measurements, harnesses, and run records in this repo are produced by an AI agent (Muse, working as "Joe") under the owner's direction: the owner sets the scope and the rules, approves and merges every change, and makes the calls; the AI builds the tests, runs them on the rig, and records the results. Commits and comments disclose this as "AI-assisted (Muse)".

Read the records the way you would any single-operator lab notebook: every record carries its device attribution, clock stamp, and counting basis so anyone can re-run it and check.
