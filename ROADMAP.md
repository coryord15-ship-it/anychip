# AnyChip living roadmap

This file is the living plan for AnyChip: where the project is going, what is
already built, what is in progress, and what is still planned. Any AI agent or
person may read it and propose changes. Proposals go in
[`SUGGESTIONS.md`](SUGGESTIONS.md). Standing rules for agents are in
[`AGENTS.md`](AGENTS.md). Drive the suite with [`RUNBOOK.md`](RUNBOOK.md).

This file is also the roadmap served to MCP clients (`anychip://ROADMAP.md`).
It describes the work that landed on `main`. It is not a measurement record.

**How to change this file.** Open a pull request. Do not push to `main`.
Accepted suggestions move here with a changelog line at the bottom.

**Make suggestions.** Any AI agent or person may propose additions in
[`SUGGESTIONS.md`](SUGGESTIONS.md). Open a pull request that adds an entry
using [`.github/PULL_REQUEST_TEMPLATE/suggestion.md`](.github/PULL_REQUEST_TEMPLATE/suggestion.md).
Entries are proposals, not instructions. The maintainer
(`coryord15-ship-it`) reviews them.

## Engine lanes

The measurement engine grows by lanes. Each lane uses the executor
interface in [`EXECUTOR.md`](EXECUTOR.md). Execution order:

1. Trust the numbers: pinned census regression against the owner-rig hand reference.
2. Soak, emulation codecs, and question executors.
3. Owner harnesses as lanes: BLAS pick, HIP intrinsic, FP8 hammer, and why-phase hunts.
4. Accuracy on local real-tensor fixtures, the memory and system lane, and upstream repro.
5. Multi-device runs: gfx1010 through a user-provided BLAS prefix, iGPU, CPU, and whole-system comparison.
6. Backends: Vulkan/RADV, Triton, and ggml/llama.cpp.
7. Library builds and model-level plugins.

Two rules apply to every lane. Every lane runs on every processor, and
each executor declares native, built, emulated, or not-applicable with a
reason for that device. The matrix is the full grid of processor,
format, input set, and backend. Coverage is reported as a percentage of
that grid. Soak runs uncovered combinations first.

Open suggestions, not committed phases:

1. Perf per watt: records capture board power and clocks during runs so the matrix ranks efficiency, not just speed.
2. Accuracy scoring next to speed for every emulation and quant format (error vs a spec-exact reference), so fastest-but-wrong never wins the dispatcher.
3. Regression alerts: when the latest lane picks up a new driver or library, rerun a short canary battery and flag speed or accuracy regressions with the exact versions.
4. Run-condition capture (temps, sustained vs boost clocks, power limits) so different people's numbers can be normalized in Phase 15 compare.
5. A public matrix site from the repo data (GitHub Pages), pending Cory's yes.

**Where the code lives today.** `main` at `a3b9bc7` contains Phases 1–14,
the scheduler, and system inventory. Settlement records on `main` supersede
the earlier `c9d8ea8` snapshot. Live measurements remain the owner step.
Dry-run numbers are simulated, not silicon results.

---

## Goal

A chip team (or a user) points AnyChip at a chip and gets:

1. How the silicon actually turned out versus its spec.
2. What the chip can do that no software uses.
3. Suggested software fixes, packaged for the right upstream repo.

The public end goal is a **chip matrix**: every CPU / GPU / SoC / NPU anyone
has run AnyChip on, one row per chip, one column per feature or format, each
cell **NATIVE** (with a measured number), **EMULATED** (link to the emulation
code), or **WALL**. See [Public chip-matrix end goal](#public-chip-matrix-end-goal).

---

## Current status (2027-01-01)

Status words follow `main`'s `ROADMAP.md` at `a3b9bc7`, then mark merged
where that file already said Built.

| Status | Meaning |
|---|---|
| **Built and merged** | `main`'s roadmap said Built, and the code is on `main`. |
| **This PR** | `main`'s roadmap label for Phase 14 at `a3b9bc7`. |
| **Building** | Work in progress, not a numbered phase PR yet. |
| **Planned** | Not started. |

| Item | Status | PR / notes |
|---|---|---|
| Scheduler (staged all-format battery) | Built and merged | [#2](https://github.com/coryord15-ship-it/anychip/pull/2); staged all-format battery, CPU dry-run |
| Phase 1 — Vendor adapter layer | Built and merged | [#3](https://github.com/coryord15-ship-it/anychip/pull/3); `anychip detect` |
| Phase 2 — Silicon report card | Built and merged | [#4](https://github.com/coryord15-ship-it/anychip/pull/4); claimed vs measured; UNVERIFIED when missing |
| Phase 3 — Exposure-gap report | Built and merged | [#5](https://github.com/coryord15-ship-it/anychip/pull/5) landed via [#22](https://github.com/coryord15-ship-it/anychip/pull/22); silicon / compiler / library |
| Phase 4 — Fix packs | Built and merged | [#6](https://github.com/coryord15-ship-it/anychip/pull/6) landed via #22; DRAFT - NOT POSTED |
| Phase 5 — Driver/stack regression | Built and merged | [#8](https://github.com/coryord15-ship-it/anychip/pull/8) landed via #22; stack diffs, STALE verdicts |
| Phase 6 — Non-AI GPU probes | Built and merged | [#9](https://github.com/coryord15-ship-it/anychip/pull/9) (merged into [#11](https://github.com/coryord15-ship-it/anychip/pull/11)); landed via #22; non-AI families |
| Phase 7 — CPU probes | Built and merged | [#10](https://github.com/coryord15-ship-it/anychip/pull/10) landed via #22; smoke on CI; live is the owner step |
| Phase 8 — Platform, power, reliability | Built and merged | [#11](https://github.com/coryord15-ship-it/anychip/pull/11) landed via #22; destructive tests default off |
| Phase 9 — Variation and enabled-unit census | Built and merged | [#12](https://github.com/coryord15-ship-it/anychip/pull/12) landed via #22; read-only census |
| Phase 10 — Trust, sharing, private mode | Built and merged | [#14](https://github.com/coryord15-ship-it/anychip/pull/14) landed via #22; Ed25519 bundles, private mode |
| System inventory (per-chip vs whole-system) | Built and merged | [#16](https://github.com/coryord15-ship-it/anychip/pull/16) landed via #22; per-chip / class / system |
| Phase 11 — AI boxes and Macs | Built and merged | [#20](https://github.com/coryord15-ship-it/anychip/pull/20); Strix Halo, DGX Spark, Apple Silicon |
| Phase 12 — Expand the 2,000 questions | Built and merged | [#17](https://github.com/coryord15-ship-it/anychip/pull/17) landed via #22; every registry format |
| Phase 13 — New data-type matrix families | Built and merged | [#19](https://github.com/coryord15-ship-it/anychip/pull/19); families × dtypes |
| Phase 14 — AI driver | This PR on `main`'s file; code merged | [#21](https://github.com/coryord15-ship-it/anychip/pull/21) merged; #22 landed the stack. MCP server, `--json` CLI, RUNBOOK |
| Phase 15 — Cross-system compare and best-known configs | This PR | `anychip compare`, best-known configs, A/B suggestions, Across units |
| Phase 16 — Cross-platform type and op emulation | Planned | every type on every platform; docs only |

`main`'s stack table listed Phase 14 as **This PR**. GitHub shows #21 merged
and `a3b9bc7` contains `RUNBOOK.md`, `driver/`, and MCP. Both facts are kept
here.

---

## Standing rules

These apply to every phase. They match [`RUNBOOK.md`](RUNBOOK.md) and
[`AGENTS.md`](AGENTS.md).

- **Exact numbers only.** Never invent measured values. Every result carries
  boundary fields (device, driver/ROCm/clang version, shape, layout,
  accumulator, date, job id).
- **FIXTURE DATA.** Fixture files are labelled FIXTURE DATA.
- **Kernel microbenchmark numbers are never mixed with real-workload numbers**
  (tok/s, FPS). Kernel TF/TOPS stay separate from tok/s.
- **No BLOCKED status.** BLOCKED is not a status. Every test gets a native,
  built, or emulated run path. A wall hit is a result.
- **Dry-run is the default.** Live needs an explicit flag.
- **Destructive / hang tests** need a human-confirmation token from
  `anychip confirm`. MCP cannot self-issue that token.
- **Signing keys** never leave the PC and never appear in tool output.
- **Upstream.** Search existing issues/PRs first and reply there. Nothing
  posts to GitHub or upstream without Cory's approval. After a 7-day timer
  with no movement, the finding goes to our own page.
- **Any chip, any vendor.** Every function a chip lacks natively gets an
  emulation path built (probe, test, build, emulate), packaged as a fix pack
  for the relevant upstream repo (vendor libraries, frameworks, apps) so
  others can use it. Posting follows the upstream rule above.
- **One PR per phase.** Tests must be runnable on CPU (dry-run / fixtures) so
  CI stays green without a GPU.
- **Rig-measured is not the chip ceiling.** Chain-rig and probe figures are
  labelled `rig-measured`. No rig row reads as the silicon's peak.

### Rules added 2027-01-01

- **Device attribution cross-check in code.** hwmon ↔ PCI ↔ HIP index must
  agree. On mismatch, refuse to stamp or sign.
- **Throughput records.** Throughput records state `tops_v1` counting basis
  or they fail validation. Every throughput record also states a versioned
  `counting_basis`, an `sclk` stamp, and the boundary fields, or it fails
  validation.
- **Public matrix repo.** It opens only after the fresh full battery run.
- **System inventory.** Per-chip runs and whole-system runs are distinct.
  Inventory covers CPU, iGPU, multiple dGPUs, NPUs, and partial systems.

---

## Phases

### Phase 1 — Vendor adapter layer

**Status:** Built and merged — [#3](https://github.com/coryord15-ship-it/anychip/pull/3)

**Why first:** every later feature needs one way to talk to any chip.

**Build:**

- `adapters/` with a common interface: enumerate devices, read identity
  (vendor, arch, SKU, firmware/driver), read sensors (clocks, power, temps),
  compile+run a probe, list ISA/instruction availability.
- Adapters: ROCm (wrap existing `rocm_doctor` / `gfx_target_check2` /
  `rocm-smi` reader), Vulkan (cross-vendor baseline; seed from
  `VULKAN-LANE.md`), CPU (Linux `/proc`, `/sys`, cpuid, perf counters). Stubs
  with clear "not implemented" walls for CUDA and Intel oneAPI/Level Zero.
- Move ROCm-specific assumptions behind the adapter; profiles gain a `vendor`
  and `adapter` field.

**Done when:** `anychip detect` lists the 9070 XT, 5700 XT and 9900X3D through
adapters; existing tests pass; fake-adapter fixtures cover the interface.

### Phase 2 — Silicon report card

**Status:** Built and merged — [#4](https://github.com/coryord15-ship-it/anychip/pull/4)

**Build:**

- `specs/` folder: per-SKU claimed specs with sources (TOPS per format,
  bandwidth, clocks, cache sizes, CU/core counts, supported codecs).
- `report_card.py`: generates one HTML/Markdown report per chip: claimed vs
  measured per row, marked MATCH / BEATS / MISSES / UNVERIFIED, each cell
  linking to its evidence record.
- Sections: compute per format, memory hierarchy, clocks/boost,
  power/efficiency, graphics/media (filled by later phases), exposure gaps
  (Phase 3).

**Done when:** a report card renders for gfx1201 from existing data and for
gfx1010; rows with no data say UNVERIFIED, never a guess. `main`'s current
gfx1201 INT4 dense row is **482.5 TOPS** (rig-measured, FB1, library exposure
NONE). The original plan text used 370.4 TOPS; that figure carried a 2× MAC
count error and is not the current record.

### Phase 3 — Exposure-gap report

**Status:** Built and merged — [#5](https://github.com/coryord15-ship-it/anychip/pull/5)
landed via [#22](https://github.com/coryord15-ship-it/anychip/pull/22)

**Build:**

- Generalize `isa_diff.py`: for every instruction family, record three levels
  — silicon/ISA has it, compiler accepts it, a shipping library exposes it.
- Quantify the gap: measured throughput of the raw path vs best library path
  ("left on the table"). Kernel microbench is never mixed with library GEMM.
- Seed entries: INT4 WMMA (iu4; `main` records 482.5 TOPS rig-measured vs IU8
  240.3 TOPS on the same FB1 rig), SWMMAC 2:4 sparse (11 variants confirmed,
  library exposure none). The original plan text used 370.4 TOPS vs IU8
  186.1; those figures are superseded on `main`.

**Done when:** `anychip gaps <device>` prints a ranked table and feeds the
report card section.

### Phase 4 — Fix packs

**Status:** Built and merged — [#6](https://github.com/coryord15-ship-it/anychip/pull/6)
landed via [#22](https://github.com/coryord15-ship-it/anychip/pull/22)

**Build:**

- For each finding type, a generator that emits a patch in the target repo's
  own format:
  - bad kernel pick → Tensile/hipBLASLt logic-table entries (reuse
    `winners.json` + `gen_upstream_draft_*` scripts)
  - exposure gap → a minimal working kernel/wrapper using the builtin, with a
    CPU reference test
  - missing path → emulation fallback (the gfx1010 stack pattern)
  - docs gap → a docs patch
- Every fix pack includes: repro script, before/after numbers, boundary,
  regression run on the sentinel set, and the upstream duplicate-search result
  (from `findings-ledger.json`).

**Done when:** one real fix pack is generated end to end for an existing
finding (e.g. a #16604 picker shape or an INT4 WMMA wrapper) and sits in
`upstream-drafts/` marked DRAFT - NOT POSTED.

### Phase 5 — Driver/stack regression tracking

**Status:** Built and merged — [#8](https://github.com/coryord15-ship-it/anychip/pull/8)
landed via [#22](https://github.com/coryord15-ship-it/anychip/pull/22)

**Build:**

- Generalize the 9-item sentinel set into `regress.py`: run the sentinel set
  on stack A and stack B, emit a diff ("this ROCm release: N cells slower, M
  fixed, K changed verdict").
- Verdicts get an expiry tied to `upstream.lock.json`; stale verdicts are
  flagged on the report card.

**Done when:** a diff renders from two recorded fixture runs; CI tests the
diff logic.

### Phase 6 — Non-AI GPU probes

**Status:** Built and merged — [#9](https://github.com/coryord15-ship-it/anychip/pull/9)
(merged into [#11](https://github.com/coryord15-ship-it/anychip/pull/11);
landed via [#22](https://github.com/coryord15-ship-it/anychip/pull/22))

**Build** (each as a battery family the scheduler can order):

- Graphics pipeline: raster/shader throughput, texture filtering precision,
  shader-compiler output quality (ISA size, VGPR use, spills) via Vulkan.
- Frame-time consistency: stutter from shader compile, paging, clock changes
  (percentile frame times, not averages).
- Ray tracing throughput by scene type.
- Video encode/decode: which codecs are really hardware-accelerated vs
  claimed; AV1/HEVC quality at fixed bitrate.
- FP64 / scientific math throughput and accuracy.
- Memory-model litmus tests: atomics, ordering, coherence.

**Done when:** each family has a CPU-testable harness skeleton plus at least
one live probe run on the 9070 XT, results landing in the report card.

### Phase 7 — CPU probes (start on the 9900X3D)

**Status:** Built and merged — [#10](https://github.com/coryord15-ship-it/anychip/pull/10)
landed via [#22](https://github.com/coryord15-ship-it/anychip/pull/22)

**Build:**

- Instruction latency/throughput tables per chip (uops.info-style), AVX-512
  cost including any clock offset.
- Cache, memory, and core-to-core latency maps; V-Cache CCD vs standard CCD
  characterization.
- Boost and power-state behavior: wake latency, clock ramp, sustained clocks
  by load type.
- Cost of security mitigations per workload; confirm known errata.

**Software outputs:** LLVM/GCC scheduling-model data from measured latencies;
OS scheduler hints (e.g. pin games/AI to the V-Cache CCD).

**Done when:** a 9900X3D report card exists with the CCD comparison and a
draft scheduling-model patch in `upstream-drafts/`.

### Phase 8 — Platform, power and reliability

**Status:** Built and merged — [#11](https://github.com/coryord15-ship-it/anychip/pull/11)
landed via [#22](https://github.com/coryord15-ship-it/anychip/pull/22)

**Build:**

- PCIe/DMA bandwidth and latency; NVMe and USB4 throughput.
- Power transients at millisecond scale, idle draw, ramp behavior (relevant
  to 12V-2x6 connector stress).
- Thermals: hotspot vs edge, throttle onset and behavior.
- Error and recovery: GPU hang, driver reset, memory error — does the system
  recover cleanly (includes the hipMemcpy2DAsync hang repro).
- Performance per watt per format, on every compute row.

**Done when:** platform section of the report card populated for the current
rig.

### Phase 9 — Unit-to-unit variation and enabled-unit census

**Status:** Built and merged — [#12](https://github.com/coryord15-ship-it/anychip/pull/12)
landed via [#22](https://github.com/coryord15-ship-it/anychip/pull/22)

**Build:**

- Multi-sample mode: same SKU, several cards → clock, voltage, leakage, and
  throughput spread.
- Enabled-unit census: detect disabled units and whether they are fused as
  defective or disabled for binning (read-only detection only; no unlocking).

**Done when:** variation schema + report section exist; census runs read-only
on the 9070 XT (expected: full Navi 48, 64 CUs).

### Phase 10 — Trust, sharing and vendor privacy

**Status:** Built and merged — [#14](https://github.com/coryord15-ship-it/anychip/pull/14)
landed via [#22](https://github.com/coryord15-ship-it/anychip/pull/22)
(signing, matrix template, private mode)

**Build:**

- Signed results: environment hash + result hash per run so results from
  different machines are comparable and tamper-evident.
- Public results database format (export/import), feeding the AnyChip GitHub
  Pages site.
- Public chip-matrix repo (separate from the tool repo): every CPU / GPU /
  SoC / NPU anyone has run AnyChip on, one row per chip, one column per
  feature/format: NATIVE (with measured number), EMULATED (link to the
  emulation code), or WALL. A platform with no baseline yet (e.g. Apple Metal)
  gets its row the first time anyone submits a signed run; the matrix grows
  from community submissions, and features that exist on only one platform get
  emulation code for the others via fix packs.
- Private mode: runs fully local, nothing leaves the machine, redaction of
  device serials; required before any vendor will run it on unreleased
  silicon.

**Done when:** signed export/import round-trips in tests; private mode
verified to make zero network calls.

The public matrix repo itself stays closed until the fresh full battery run
(rule added 2027-01-01). Phase 10 ships the template and the signed format.

### System inventory — per-chip vs whole-system runs

**Status:** Built and merged — [#16](https://github.com/coryord15-ship-it/anychip/pull/16)
landed via [#22](https://github.com/coryord15-ship-it/anychip/pull/22)

Inventory the machine before a battery: CPU, iGPU, multiple dGPUs, NPUs, and
partial systems. A per-chip run measures one device. A whole-system run
records how those devices share the machine. Attribution (hwmon ↔ PCI ↔ HIP
index) must agree or the run is refused. `anychip inventory` supports
`--device`, `--class`, and `--system`.

### Phase 11 — AI boxes and Macs (Strix Halo, DGX Spark, Apple Silicon)

**Status:** Built and merged — [#20](https://github.com/coryord15-ship-it/anychip/pull/20)

**Why:** owners of unified-memory AI boxes all ask "what will this really run,
and how fast?" Nobody answers it with boundary-tagged measurements.

**Build:**

- Adapters: Apple/Metal (macOS: `system_profiler`, `powermetrics`, Metal
  feature sets, MLX), plus Strix Halo (ROCm + Vulkan via Phase 1) and DGX
  Spark (CUDA stub from Phase 1 made real). `specs/` entries for each box.
- Battery families:
  1. Real unified memory: GPU-usable memory vs advertised (Strix Halo BIOS
     split / GTT limit, macOS wired-memory limit), largest model that actually
     loads.
  2. Bandwidth roofline: measured vs claimed bandwidth; decode speed as % of
     bandwidth bound (software vs memory limit).
  3. Prefill vs decode by model size, always reported separately.
  4. Long-context falloff at 8K / 32K / 128K: speed and KV-cache memory
     growth.
  5. Backend shootout: ROCm vs Vulkan (Halo), MLX vs llama.cpp Metal (Mac),
     CUDA (Spark) — wrong-kernel-pick findings as on the 9070 XT.
  6. NPU reality check: AMD XDNA 2 and Apple Neural Engine — what runs,
     whether shipping apps use it (NPU exposure-gap report).
  7. Native vs emulated formats: FP16, BF16, FP8, INT8, INT4 per box.
  8. Small-chassis thermals: 30-minute sustained runs at each power mode,
     throttle onset.
  9. Two-box clustering over USB4 / Thunderbolt / Ethernet: scaling
     efficiency, pipeline vs tensor split.
  10. Sharing the box: concurrent users/requests; model + game/editor side by
      side, swap cliff.
  11. Perf per watt and idle draw (24/7 boxes).
  12. Non-chat workloads: image/video generation, game-dev (shader compile,
      asset baking).
- Community path: owners run the battery and submit signed results (Phase 10).
  Cory's Strix Halo becomes the first in-house box once bought.

**Done when:** Apple/Metal adapter passes fake-fixture tests; every family has
a CPU-testable harness skeleton; report-card template renders for an AI box
from fixture data (all rows UNVERIFIED until real runs).

### Phase 12 — Expand the 2,000 ideas to every data type

**Status:** Built and merged — [#17](https://github.com/coryord15-ship-it/anychip/pull/17)
landed via [#22](https://github.com/coryord15-ship-it/anychip/pull/22)

**Why:** the 2,000 ideas apply to every data type, not only FP8. The
historical FP8 ledger and `fp8run-*.md` files stay FP8 measurement
records under their real names. The catalog home is type-neutral:
`campaigns/ideas-catalog/`, with a shim that still loads
`campaigns/fp8-2000/`.

**Depends on:** Joe committing `campaigns/ideas-catalog/ideas.json`
(question text: `n`, `family`, `text`; the old `campaigns/fp8-2000/`
path still loads), `FORMAT-ROSTER.md`, `GRID-RULES.md`
(CORE/ROLE/SCALEQ/HOME/FLOATSPEC/BLOCK tag definitions and 2,000
designed tag counts), `QUEUE.md`. Hand-assigned per-id tag lines
were never materialized. When ideas and GRID-RULES are present, a
deterministic tagger derives tags and labels them DERIVED, with the
rule version and GRID-RULES sha. Stats list derived versus designed
counts and any mismatch. Historical `fp8run-*.md` files remain FP8
measurement records. Without ideas and GRID-RULES, stats stay
FIXTURE DATA.

**Build:**

- `questions/` catalog loader: one record per idea (id, family, tag, text,
  `applies_to`), imported from the type-neutral catalog. Idea text is not
  rewritten. Default `applies_to` is all dtypes. An idea whose text names a
  specific type is flagged for review and listed in stats; it is not
  silently dropped or expanded.
- Expander: each expandable idea crosses every applicable dtype and every
  applicable Phase 13 family (23). Instance count is expandable ideas ×
  applicable dtypes × applicable families.
- Scheduler axis: questions become an axis `battery_scheduler.py` can order
  (stage 0–3 rules, sentinel, resume), plus a per-type filter so non-GEMM
  types (e.g. `power_state_hold`, `rotation_incoherence`) stop getting GEMM
  cells.
- Ledger per format, same status vocabulary minus BLOCKED (walls are
  results); the 183 FP8 blocked rows get a native/built/emulated path or a
  recorded wall.
- Report card gains per-format question coverage (asked / answered / wall).

**Done when:** expander produces per-format sets from fixtures (and from the
real catalog once committed), scheduler dry-run shows the question axis and
true per-format counts, filter removes non-applicable cells, CI green.

### Phase 13 — New data-type matrix families (from the Jan 1 audit)

**Status:** Built and merged — [#19](https://github.com/coryord15-ship-it/anychip/pull/19)

Each is a battery family crossing every data type in the registry;
CPU-testable harness + fixtures + live command for the 9070 XT (and 5700 XT
where the ISA allows):

1. Packed SIMD math (`v_pk_*`) per dtype
2. Wave64 vs wave32 for WMMA / SWMMAC
3. Denormal and flush-to-zero mode bits per format and lane
4. Scale-factor storage dtype: FP32 vs BF16 vs E8M0
5. Asymmetric zero-point integer quantization
6. Conversion throughput for every format pair
7. LDS bank conflicts by element width
8. Grouped GEMM for MoE experts, per format
9. Launch overhead vs kernel time at decode shapes
10. Reduction-order sensitivity per accumulator dtype
11. Atomic throughput and determinism per dtype
12. Shuffle / DPP reductions per dtype
13. Cache hints (GLC / SLC / nontemporal) × format
14. KV-cache dtype with K and V tested separately
15. Rounding-mode matrix per conversion path
16. Signed × unsigned dot-product mixes
17. Perf per watt per format at fixed clocks
18. Host-to-device transfer rate by stored dtype
19. FMA contraction / fast-math effects per format
20. 2:4 sparsity metadata patterns × dtype
21. Output-dtype matrix
22. Quantized embedding / gather paths
23. Cost of switching between formats on one GPU

Also still missing from earlier suggestions (fold in here): batch invariance,
data-dependent timing probe, Strix Halo bandwidth-capped roofline (the
roofline model can be built now; live data waits for the box).

**Done when:** all families registered with the scheduler, dry-run shows their
cells per dtype, fixture tests pass, live commands documented, report card has
a section per family (UNVERIFIED until live runs), CI green.

### Phase 14 — drive AnyChip from any AI

**Status:** `main`'s roadmap at `a3b9bc7` said **This PR**. The code is on
`main`: [#21](https://github.com/coryord15-ship-it/anychip/pull/21) merged,
and [#22](https://github.com/coryord15-ship-it/anychip/pull/22) landed the
stack.

**Build:** MCP stdio server (official Python `mcp` SDK optional),
typed tools (`inventory`, `plan`, `run`, `report`, `verify`,
`submit`, `ids_resolve`, `fixpack`), resources for this file and
`RUNBOOK.md`, `--json` on every command, safety gates in code.

**Done when:** fixture handler tests pass, a scripted dry-run session
works through MCP and through `--json`, the destructive-confirmation
gate is tested, CI stays green on Python 3.10 and 3.12.

Live measurements remain the owner step. Dry-run numbers are
simulated, not silicon results.

### Carried over from the AI-side list

Slot into battery phases as families:

- Whole workloads kept separate from kernels: attention, convolution, memory
  copies, real-model tok/s.
- Vector/lattice quant, rotation methods, KV-cache role, posits/log formats
  (accuracy-only), batch invariance, data-dependent timing, Infinity Cache
  sweep, bit-flip injection, other vendors' FP8 conversion semantics, Strix
  Halo bandwidth-capped roofline.

---

## Suggested build order

1. **1 → 2 → 3 → 4:** adapters, report card, gaps, fix packs. Smallest path
   to something a vendor would act on. **Built and merged** as `#3`–`#6`.
2. **5 next:** keeps every verdict honest as stacks change. **Built and
   merged** as `#8`.
3. **6 and 7 in parallel:** non-AI coverage on hardware already owned (start
   with frame-time consistency and the CPU latency/cache map). **Built and
   merged** as `#9` and `#10`.
4. **8 → 9 → 10:** broaden, then make it trustworthy and shareable. **Built
   and merged** as `#11`, `#12`, `#14`.
5. **System inventory:** per-chip vs whole-system runs before the fresh full
   battery. **Built and merged** as `#16`.
6. **12 and 13** can start any time after 5 (they only need the scheduler,
   registry and report card); 12 finishes once Joe commits the catalog.
   **Built and merged** as `#17` / `#22` and `#19`.
7. **11 after 10:** AI boxes and Macs rely on signed community results until
   in-house hardware exists; Strix Halo work can start as soon as the box
   arrives. **Built and merged** as `#20`.
8. **14:** MCP / `--json` driver and RUNBOOK so any AI can drive the suite.
   `#21` merged; `main`'s roadmap still labeled this **This PR** at `a3b9bc7`.

The public matrix repo opens only after the fresh full battery run.

---

## Public chip-matrix end goal

A separate public GitHub repository, not this tool repo:

- Every CPU / GPU / SoC / NPU anyone has run AnyChip on.
- One row per chip, one column per feature or format.
- Each cell is **NATIVE** (with a measured number), **EMULATED** (link to the
  emulation code), or **WALL**.
- A platform with no baseline yet (e.g. Apple Metal) gets its row the first
  time anyone submits a signed run.
- The matrix grows from community submissions.
- Features that exist on only one platform get emulation code for the others
  via fix packs.
- Kernel microbenchmark numbers stay separate from real-workload numbers.
- Rig-measured figures stay labelled `rig-measured` and are never presented as
  the chip ceiling.
- Submissions are data only. No executable code in a data submission.
- The repo opens only after the fresh full battery run records exist to fill
  its first rows.

Phase 10 ([#14](https://github.com/coryord15-ship-it/anychip/pull/14)) ships
the signed submission format, private mode, and `matrix-repo-template/` for
the owner to copy when that repo is created.

---

### Phase 15 — Cross-system difference finder and best-known configs

**Status:** This PR

**Build:**

- Keep every unit's records linked to the settings block they ran under.
- `anychip compare <chip-id>`: clock-normalized comparison, settings-explained
  vs silicon spread, sample sizes, confidence intervals, outlier flags.
- Best-known config per family, labelled `correlation, n=<units>` until a
  controlled A/B exists, then `confirmed`.
- A/B experiment generator writes proposals into the chip settings file.
- Report cards gain an Across units section. n=1 stays honest.

**Done when:** fixture multi-unit data produces a correct diff report and
best-known-config with confidence labels; real chips show n=1; CI is green.

### Phase 16 — Cross-platform type and op emulation

**Status:** Planned. Docs only; no code in this change.

**Scope:** every type on every platform: Metal, Vulkan/SPIR-V, ROCm/HIP, CUDA/PTX, oneAPI/Xe, CPU ISAs including x86 AVX-512/AMX and Arm SVE/SME, and WebGPU. AnyChip is the compute back end only.

**Build:**

1. Universal type table from specs (MSL and Apple GPU family tables, SPIR-V/Vulkan and extensions, PTX ISA, AMD RDNA/CDNA ISA guides, Intel oneAPI/Xe docs, IEEE 754, OCP FP8/MX): bit layout, rounding, NaN/Inf, denormals, saturation per type per platform.
2. Op semantics table, including simdgroup/wave matrix ops, dot products, and packed int.
3. Reuse existing translators (SPIRV-Cross, MoltenVK, Tint/Dawn, Naga, chipStar, ZLUDA, HIPIFY, Metal Shader Converter, MLIR) to reach a common IR. AnyChip detects target gaps via the capability matrix and substitutes emulations.
4. First-contact flow for never-seen chips: paper row from IDs/specs, probed row from API queries plus the probe battery, generic chip-neutral emulations for gaps (correctness-tested), tuned paths later from submitted matrices.
5. Differential verification: native run vs emulated run must match bit-exact or within the type table's stated bound, with a spec-exact software reference when native hardware is unavailable. Promotion from submitted to verified after 2 units by different people.
6. Dispatch library picks native, then best verified emulation, then reference at runtime, released as versioned snapshots pinned to the dependency manifest.

**Done when:** the type table, op table, and first-contact flow are specified well enough to implement, and CI stays green.

## Open questions for Cory

- Report card format: HTML for the site, Markdown in repo, or both?
- Which second vendor comes first once hardware or cloud time is available:
  NVIDIA or Intel?
- Should fix packs ever open PRs automatically after approval, or always stay
  drafts for manual posting?

---

## Changelog

- **2027-01-01** — Roadmap created. Phases 1–10 built as stacked PRs #2–#6,
  #8–#12, #14. System inventory in progress.
- **2027-01-01** — Merged `origin/main` (`a3b9bc7`) into the living-roadmap
  branch. Combined this file with `main`'s stack roadmap. Phases 1–13 and
  system inventory marked Built and merged from `main`'s status. Phase 14
  kept `main`'s "This PR" label and recorded that #21/#22 landed the driver.
  INT4/IU8 seed numbers updated to `main`'s settlement figures (482.5 /
  240.3 TOPS). Suggestion loop kept.
- **2027-01-01** — Phase 15 compare and best-known configs. Correlation is
  not cause. Real chips remain n=1 until a second unit is committed.
- **2027-01-01** — Phase 16 planned: cross-platform type and op emulation.
  Five follow-on suggestions recorded, not committed.
- **2027-01-02** — Engine lane order and the executor interface recorded.
  Full-grid and all-processor rules added. Suggestions opened, not accepted.
