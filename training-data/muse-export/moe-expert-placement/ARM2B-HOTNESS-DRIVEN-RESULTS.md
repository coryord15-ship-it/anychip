# MoE Placement Test -- Arm 2B, Hotness Profile & Placement (+ Arm 2C, V-Cache Pinning)

**Date:** Nov 28, 2026, ~10:03-10:20 PM EST; redirect
correction incorporated ~10:21 PM EST (see next section)
**Article:** Qwen3-Coder-30B-A3B-Instruct Q4_K_M (18.63 GB,
128 experts, 48 layers, arch **qwen3moe**)
**Battery (identical to Arm 1 / Arm 2):** code / math /
story / chat, temperature 0, 300 max tokens, context
16384, 12 threads, client wall-time tok/s, two passes per
config; comparisons use pass 2.
**References:** Arm 1 (LM Studio, ratio 0.7) 30.15 tok/s;
bridge control (Arm 1 split, standalone) 41.45; Arm B
(positional split, standalone) 46.50.

Cory approved running the downloaded adrianhoehne fork
binaries in plain words ("Run the fork -- get the real
hotness table", Nov 28, 10:00 PM EST).

## Redirect / correction -- the fork's hot cache cannot engage on this model

Caught by Bob (ChatGPT) in review of the record and
verified against the fork's own documentation
(adrianhoehne.github.io, adapter section): the fork's
hot-cache **adapter allow-list is QWEN35MOE, QWEN3NEXT,
GEMMA4, MELLUM, OPENAI_MOE, DEEPSEEK2, GLM_DSA,
GLM4_MOE. QWEN3MOE is not on it.** On an unsupported
model the fork silently keeps the normal llama.cpp
graph -- the fallback is normal operation, no error.

Consequences, applied throughout this write-up:

1. **The gpt-oss proof (Step 1) stays valid** --
   gpt-oss is OPENAI_MOE, which is on the allow-list;
   the fork genuinely engages there.
2. **On the 30B, the fork's hot cache cannot engage,**
   and no hotness-placement result in this report comes
   from it. The placement arm below was built from the
   profile counts via mainline `-ot`, and its verdict
   is closed as *not-meaningful* for a separate,
   mathematical reason (Step 3).
3. **The 30B perf JSON is kept as a data artifact.**
   Checked for fallback indicators, it shows exactly
   the normal-graph state: **hot slots = 0 in all 48
   layers (hot0/hot1/hot2 all 0, hot_slot_ratio 0,
   `hot_experts` empty), all 510,824 counted selections
   are cold-path (`experts` == `cold_experts` in 48/48
   layers), and the parallel hot/cold lane machinery
   never launched (0 hot launches, 0 fallbacks).** The
   per-expert counts themselves are genuine router
   selections recorded on that normal graph -- the
   router counts what it counts regardless of the hot
   lane -- so the table stands as data. What it is not
   is evidence of any fork hot-cache behavior on this
   model; there was none, and there could not have been.

## Step 1 -- fork proven on the small model first

The fork (`llama-exp` release-05-07-2026, single
`llama-server.exe` with Vulkan/CUDA/SYCL backends; on
this AMD card it runs on its Vulkan backend) was
launched against gpt-oss-20B with the vendor bin on
PATH, hard health deadline, tree killed after. Result:
model loaded in ~8 s, health OK, one 48-token
completion served, and `--moe-layer-perf-out` wrote a
71,430-byte JSON (schema
`llama.cpp.moe_layer_opt_perf.v1`). No hang, no dialog.
gpt-oss is OPENAI_MOE -- an adapter-supported arch --
so this proof genuinely exercised the fork's MoE path.
(For the record: no hot cache was *configured* in the
proof either, so its hot slots read 0 by configuration;
the perf instrumentation itself demonstrably worked.)
Only after this proof was the 30B touched.

## Step 2 -- the hotness table (data artifact)

The 30B was profiled on the fork over the exact Arm 1
battery (perf file snapshotted after each prompt; the
counters are cumulative, so per-prompt tables are diffs
of successive snapshots). Granularity the tool emits:
**both levels** -- per-layer totals, and per-expert
selection counts for every layer (`layers[].experts` =
[expert id, count] pairs; 128 experts x 48 layers).
510,824 expert selections across the battery (top-8
per token), all cold-path per the redirect check
above. Raw snapshots, the derived table, and the
placement decision are saved as evidence (below).

### Per-layer totals: flat, by construction

Layers 0-46 recorded **exactly 10,664 selections each**
(2.088% share apiece); layer 47 recorded 9,616 (1.882%,
a counter boundary effect on the final layer; two of
its experts never fired). This is arithmetic, not a
measurement surprise: every token selects exactly 8
experts in every layer, so a layer's *total* firing
cannot vary. **There is no per-layer hotness signal in
totals. The variation lives inside the layers.**

### Per-expert concentration: real, and layer-dependent

Share of each layer's 10,664 selections captured by its
hottest experts (battery cumulative):

| L | top8% | top16% | top32% | top64% | maxE | minE |
|---|---|---|---|---|---|---|
| 0 | 16.8 | 28.3 | 47.0 | 73.3 | 308 | 14 |
| 1 | 16.2 | 28.6 | 48.9 | 75.2 | 353 | 8 |
| 2 | 22.8 | 38.7 | 62.7 | 87.0 | 467 | 7 |
| 3 | 20.6 | 34.8 | 56.3 | 83.5 | 422 | 8 |
| 4 | 23.6 | 39.6 | 62.9 | 86.7 | 406 | 7 |
| 5 | 23.7 | 40.0 | 63.4 | 87.4 | 457 | 7 |
| 6 | 27.1 | 45.6 | 71.3 | 91.7 | 471 | 7 |
| 7 | 26.3 | 44.7 | 68.4 | 91.0 | 531 | 7 |
| 8 | 26.1 | 42.2 | 64.6 | 86.6 | 483 | 7 |
| 9 | 24.9 | 43.6 | 66.3 | 88.6 | 476 | 7 |
| 10 | 23.0 | 37.9 | 58.9 | 83.4 | 497 | 7 |
| 11 | 23.4 | 40.1 | 61.9 | 84.6 | 412 | 7 |
| 12 | 22.0 | 36.6 | 58.4 | 84.5 | 351 | 8 |
| 13 | 26.7 | 41.0 | 63.0 | 86.1 | 565 | 7 |
| 14 | 30.3 | 48.8 | 69.6 | 88.6 | 718 | 7 |
| 15 | 26.4 | 43.0 | 62.5 | 86.5 | 509 | 7 |
| 16 | 26.5 | 41.0 | 63.3 | 87.0 | 500 | 8 |
| 17 | 25.3 | 43.4 | 67.2 | 87.7 | 519 | 7 |
| 18 | 28.8 | 49.2 | 74.9 | 92.2 | 539 | 7 |
| 19 | 28.5 | 49.3 | 74.0 | 92.3 | 522 | 7 |
| 20 | 27.4 | 45.5 | 69.8 | 89.6 | 542 | 7 |
| 21 | 27.1 | 46.1 | 68.7 | 88.6 | 505 | 7 |
| 22 | 28.8 | 47.0 | 67.8 | 86.9 | 584 | 7 |
| 23 | 24.7 | 43.8 | 66.0 | 86.7 | 500 | 7 |
| 24 | 24.4 | 42.3 | 65.3 | 87.1 | 394 | 7 |
| 25 | 27.4 | 44.7 | 67.1 | 87.2 | 640 | 7 |
| 26 | 28.7 | 47.6 | 68.9 | 89.5 | 490 | 7 |
| 27 | 28.2 | 48.0 | 70.2 | 89.2 | 477 | 7 |
| 28 | 29.8 | 49.3 | 71.7 | 88.6 | 595 | 7 |
| 29 | 28.8 | 47.5 | 70.7 | 89.2 | 524 | 7 |
| 30 | 29.6 | 51.2 | 75.6 | 92.2 | 554 | 7 |
| 31 | 28.9 | 50.1 | 73.9 | 91.3 | 512 | 7 |
| 32 | 28.4 | 46.6 | 68.4 | 89.1 | 561 | 7 |
| 33 | 27.4 | 46.7 | 70.3 | 90.9 | 494 | 7 |
| 34 | 27.7 | 44.4 | 65.6 | 86.5 | 552 | 7 |
| 35 | 24.0 | 43.3 | 65.5 | 86.9 | 352 | 7 |
| 36 | 23.2 | 40.9 | 63.8 | 86.2 | 340 | 7 |
| 37 | 23.6 | 40.2 | 63.8 | 86.2 | 517 | 7 |
| 38 | 23.3 | 39.9 | 63.3 | 87.8 | 418 | 7 |
| 39 | 25.9 | 43.7 | 66.1 | 87.0 | 523 | 7 |
| 40 | 26.5 | 43.7 | 66.8 | 88.1 | 467 | 7 |
| 41 | 21.9 | 38.3 | 64.0 | 88.9 | 347 | 7 |
| 42 | 24.4 | 41.1 | 65.6 | 88.9 | 535 | 7 |
| 43 | 26.1 | 43.3 | 68.9 | 89.6 | 539 | 7 |
| 44 | 26.9 | 43.2 | 67.6 | 89.8 | 561 | 7 |
| 45 | 26.6 | 45.6 | 67.8 | 88.4 | 472 | 7 |
| 46 | 27.1 | 44.9 | 67.8 | 87.2 | 556 | 8 |
| 47 | 26.0 | 44.6 | 68.4 | 88.6 | 483 | 0 |

Every expert in layers 0-46 fired at least 7 times; the
single hottest expert (layer 14) took 718 selections,
6.7% of its layer. Top-32 concentration runs from 47.0%
(layer 0 -- nearly uniform routing) to 75.6% (layer 30).

### Hotness is prompt-dependent (measured)

Mean top-32 concentration per prompt: code 64.0%,
math 79.5%, story 89.2%, chat 87.8%. Worse for
placement purposes, *which* experts are hot moves: the
top-32 expert sets of the code and chat prompts overlap
by only 0.39 on average per layer (range 0.22-0.59).
This is the plan's generalization caveat, now with a
number on it -- recorded here as a property of the
data artifact, for any future use of the table.

## Step 3 -- placement from the profile, and why its comparison is closed as not-meaningful

For completeness, the run was made: **ranking rule
(declared before the run):** expert stacks ranked by
measured firing share; the 47-way tie in totals breaks
by top-32 concentration, hottest core resident first.
Coldest stacks exiled to CPU until GPU weight bytes
equal Arm B's. Dense all on GPU, as Arm B. Budget
verified by the same GGUF parse for both configs:
**13.063 GB of GPU weights each** (Arm 2's report
quoted ~13.15 GB for Arm B from a parse that left the
final tensor offset-bounded; this run sizes it from
the file length. Same method applied to both sides
here, so the budgets are exactly equal.)

The profile dictated exile layers **{0, 1, 2, 3, 4, 5,
10, 11, 12, 13, 15, 16, 36, 38, 47}** vs Arm B's
positional {0-14} (11 shared). Battery (mainline
vendor ROCm server, `-ot` split, identical route to
Arm B): pass 1 44.71, **pass 2 46.55** (45.76 / 45.84 /
46.17 / 48.42), against Arm B's pass-2 46.50.

### Verdict -- closed as not-meaningful, not a win or a loss

Those two numbers are recorded above as observations,
and **no comparative claim attaches to them**, because
layer-level placement from hotness is mathematically
inert for this model:

- Every layer fires exactly 8 of its 128 experts per
  token -- measured, not assumed: 10,664 selections in
  each of layers 0-46. A layer's firing share cannot
  differ from any other's, so "rank layers by hotness"
  ranks a constant.
- The cost of the CPU-resident side is bytes streamed
  per token: (exiled expert bytes / 128) x 8 per token.
  It depends only on **how many** expert bytes sit on
  the CPU -- a quantity the equal-budget rule fixes
  identically (13.063 GB GPU / ~5.5 GB CPU) for the
  hotness and positional configs alike -- and **never
  on which** layers supply them.
- Therefore the hotness-vs-positional comparison has
  no mechanism by which it could come out differently,
  and the 46.55 vs 46.50 observation is closed as
  **not-meaningful** -- not scored as a tie, a win, or
  a loss for either selection rule.

What remains genuinely open from Arm 2 is unchanged
and narrower: hotness can only act at **per-expert**
granularity. For this model, the one per-expert
mechanism that exists is mainline's runtime LRU expert
cache -- Arm A, 35.88, already beaten by the static
split. The fork's static hot cache, which consumes
this perf JSON, **cannot engage on QWEN3MOE at all**
(adapter allow-list, see the redirect section), so it
is not an untested option for this model; it is an
unavailable one.

## Arm 2C -- V-Cache CCD pinning (Cory's addition)

*Framing note: this leg is row 1 of a wider thread/CCD
sweep Cory is deciding on; it is written up here in
full so the sweep inherits a complete first row.*

**Question:** the CPU-resident experts compute on the
9900X3D; one of its CCDs carries ~96 MB of stacked L3
(V-Cache). Does pinning the server's threads to that
CCD move tok/s, same hotness placement, same budget?

**Which CCD -- verified, not assumed.** A topology
probe (GetLogicalProcessorInformationEx, RelationCache)
returned exactly two L3 records: **96 MiB shared by
logical processors 0-11 (mask 0xfff)** and 32 MiB
shared by LPs 12-23 (mask 0xfff000); 12 physical cores
total. The V-Cache CCD is LPs 0-11.

**Pinning route -- the build supports it natively.**
The vendor build's `--help` lists `-C, --cpu-mask M`
("CPU affinity mask") and `--cpu-strict <0|1>` ("use
strict CPU placement"). Arm 2C ran the identical Arm
2B config plus `--cpu-mask 0xfff --cpu-strict 1`,
`-t 12` (= the mask's popcount, so the thread count
matches the unpinned control exactly). No
approximation or external affinity tool was needed;
the fallback (SetProcessAffinityMask) stayed unused.

**Battery (pinned) vs Arm 2B (same config, unpinned):**

| Pass | code | math | story | chat | Mean |
|---|---|---|---|---|---|
| 2C pass 1 | 39.80 | 44.76 | 45.36 | 47.05 | 44.25 |
| 2C pass 2 | 44.84 | 45.36 | 45.53 | 47.28 | **45.75** |
| 2B pass 2 (control) | 45.76 | 45.84 | 46.17 | 48.42 | **46.55** |

### Verdict -- V-Cache pinning does not move it

Pass-2 delta **-0.80 tok/s (-1.7%)**, inside the ~+/-2
noise band: **no measurable benefit**; the point
estimate is, if anything, slightly negative. (Unlike
Step 3, this comparison *is* meaningful -- pinning
changes where every CPU cycle runs -- it simply comes
out null.) Reading (interpretation, labeled as such):
the CPU-expert path is a streaming workload -- per
generated token it reads ~15 layers x 8 experts x
~2.7 MB, roughly 320 MB of weights from RAM, each byte
used once. A 340-392 MB expert stack cannot live in
96 MB of L3, and at batch 1 there is too little
cross-token reuse of any single expert's weights for
the stacked cache to intercept much; meanwhile strict
pinning also confines the non-expert CPU work to the
(lower-boost) cache CCD. Note also that the unpinned
control is not necessarily cache-blind: Windows/AMD
CPPC scheduling on X3D parts already prefers the cache
CCD for some threads, which would compress any
pinning delta -- that preference was not measured
here.

Scope note, per the question's own framing: job-035's
earlier X3D null was a *GPU-resolver* workload and
settled nothing about this path. This Arm 2C result
stands on its own -- and it is also a null, for the
CPU-expert path, on this battery.

## Caveats

- **Battery generalization (standing, now quantified):**
  hotness was measured on 4 prompts x 300 tokens.
  Cross-prompt top-32 expert overlap is only ~0.39, so
  the table describes this battery's mixture, not "the
  model's" hot set in general. Recorded for any future
  use of the artifact.
- **Profiling engine != serving engine, and the fork
  ran its normal graph.** The profile came from the
  fork on its Vulkan backend, in silent normal-graph
  fallback for this arch (hot slots 0 throughout --
  see the redirect section). The battery ran at
  ~4.1 tok/s there with 32/49 layers offloaded -- a
  profiling pass, not a serving number. Router
  selections are a property of the model and prompts,
  not the backend, so the counts stand as data; the
  fork's speeds enter no comparison.
- **Noise band:** single runs per config, two passes
  each; Arm 2 established ~+/-2 tok/s as the band.
  Arm 2C's -0.80 sits inside it ("no measurable
  difference"). Step 3's +0.05 is not scored at all
  (not-meaningful, above).
- Layer 47's lower total (9,616) and its two silent
  experts are recorded as observed; they affect
  nothing downstream.

## Safety / housekeeping

- Fork binaries ran **only after Cory's explicit
  approval** (Nov 28, 10:00 PM EST), and were proven
  on gpt-oss-20B before the 30B was loaded with them.
- LM Studio verified empty before every server launch
  (fork proof, fork profile, Arm 2B, Arm 2C); nothing
  ran concurrently; the 30B was never fully
  GPU-offloaded (max ~13.06 GB of weights in the
  placement arms; the fork profile used 32/49 layers).
- LM Studio's 0.7 / context-16384 concrete config was
  never touched.
- Every server tree was killed at the end of its run
  (pids 13000, 18388, 27988, 11652). Final check:
  no llama processes alive, LM Studio empty, RAM free
  24.8 GB.
- Jobs: `20261128-220158-moe-arm2b-inventory`,
  `20261128-220326-moe-arm2b-proof`,
  `20261128-220628-moe-arm2b-profile`,
  `20261128-221402-moe-arm2b-place`,
  `20261128-221533-moe-arm2c-vcache` (topology call
  bug, fixed), `20261128-221741-moe-arm2c-vcache2`,
  `20261128-221950-moe-arm2-finalcheck`. Joe Link
  "failed" labels are the known v1.0 meta-save bug;
  all outputs complete.

## Evidence

`~/workspace/goals/moe-expert-placement-test/
hidden_files/arm2b-evidence/` (mirrored on the PC at
`D:\YourProject\moe-arm2\` and in the Dropbox Joe Link
folder):

- `perf-30b-code.json`, `perf-30b-math.json`,
  `perf-30b-story.json`, `perf-30b-chat.json` -- raw
  fork perf snapshots (cumulative; chat = full
  battery; hot slots 0 throughout, per the redirect
  check)
- `hotness-table-30b.json` -- per-layer totals, shares,
  concentration, and full per-expert counts
- `arm2b-placement.json` -- the placement decision
  (CPU layer set, ranking inputs, budget accounting)
