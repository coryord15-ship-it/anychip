# Batch 1 -- Bob's RDNA4 List, Items #2/#3, #7, #5, #1

**Date:** Nov 29, 2026, ~12:33-1:10 AM EST
**Order (Cory):** run Batch 1 when the C: inventory
landed. Subject throughout: the UD-Q3_K_XL
(`Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf`,
12.85 GiB, 30.53 B params) from LM Studio's models
folder. Instruments: official Vulkan b12843 at
`D:\YourProject\moe-arm2\vulkan-official\b12843\`
(llama-bench + llama-server) and LM Studio's ROCm
vendor llama-server (backend 2.83.0, commit 33aeb17,
vendor bin on PATH -- the proven standalone route).
**Clean-machine gate enforced before every arm**
(LM Studio empty, RAM free > 8 GB, GPU shared
< 400 MB and dedicated < 2,500 MB pre-load; idle
baselines tonight: ~1,062 MB dedicated, ~66 MB
shared). Bench/server-reported timings only.
**Discards: zero for machine state.** One tooling
discard: the first KV pass's depth rows (parser bug,
rerun -- see item 3).

## Verdicts, one line each

1. **Driver (#2+#3):** Adrenalin **26.11.2**, Vulkan
   driverVersion **2.0.416** -- at Bob's threshold,
   so llama.cpp's big 128x128 Vulkan prefill tile is
   enabled; the only Vulkan device on the box is the
   9070 XT (KHR_coopmat matrix cores present), and
   the iGPU was never in play tonight.
2. **Spawn lottery (#7):** **no lottery on this
   box** -- one tight cluster per backend across 8
   fresh processes each. Measured noise floor:
   Vulkan tg128 199.83-200.17 (spread 0.34, 0.2%);
   ROCm first-generation decode 141.27-142.24
   (spread 0.98, 0.7%).
3. **KV cache (#5):** f16 KV beats q8_0 **only at
   empty context** (+6.5%); at 8K depth all configs
   tie; **f16 stops fitting between 8K and 16K**
   (spills, collapses to 55.01) where q8_0 holds
   130.73; at 32K every config spills and q8_0
   degrades least. For this head-dim-128 model the
   depth story is VRAM capacity, not unpack cost.
4. **ROCBLAS_USE_HIPBLASLT=0 (#1):** the
   TensileLibrary **error is gone** from LM Studio's
   log (its only proven effect); prefill through LM
   Studio moved 403.29 -> 412.94 tok/s (+2.4%,
   noise). The 3,991.9 standalone baseline was **not**
   beaten -- through LM Studio the same prompt
   prefills at ~400 tok/s in *both* arms, ~10x below
   the same engine standalone, coincident with
   ~2.8 GB of GPU shared-memory residency in the
   LM-hosted loaded state vs 180 MB standalone.

---

## Item 1 -- #2 + #3: driver and device checks (read-only)

Gate for the spot run: LM loaded (none), RAM free
18.0 GB, GPU (1,062 ded / 66 shared MB) -- PASS.

`llama-bench.exe --list-devices` (b12843):

```
Available devices:
  Vulkan0: AMD Radeon RX 9070 XT (16304 MiB, 15419 MiB free)
ggml_vulkan: Found 1 Vulkan devices:
ggml_vulkan: 0 = AMD Radeon RX 9070 XT (AMD proprietary
  driver) | uma: 0 | rebar: 1 | fp16: 1 | bf16: 1 |
  fp4: 0 | warp size: 64 | shared memory: 32768 |
  int dot: 1 | matrix cores: KHR_coopmat
```

ggml-vulkan finds **exactly one** Vulkan device.
The Ryzen iGPU is not enumerated at all, so no
Vulkan run tonight could have landed on it.

`C:\Windows\System32\vulkaninfo.exe --summary`
(present on the box):

```
apiVersion   = 1.4.359
driverVersion = 2.0.416
vendorID     = 0x1002
deviceType   = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
deviceName   = AMD Radeon RX 9070 XT
driverName   = AMD proprietary driver
driverInfo   = 26.11.2 (LLPC)
```

Registry: 9070 XT `DriverVersion=32.0.32029.2010`,
`RadeonSoftwareVersion=26.11.2`; iGPU
`32.0.21045.29003` / 26.11.2; AMD CN key
DriverVersion 32.0.32029.2010. (The class key also
holds two stale RX 5700 XT entries, 26.8.1 / 26.10.1
-- leftover registrations, not active adapters;
WMI lists only the 9070 XT and the iGPU.)

Against Bob's criterion (PR #31587: the big tile
needs Vulkan driverVersion >= 2.0.416 / Adrenalin
26.10.1): **26.11.2 / 2.0.416 meets it exactly.**
The driver is at/above the level where the
128x128 prefill tile is switched on. No driver
change made or needed for this item.

Device proof, gated spot run:
`llama-bench -m <Q3> -ngl 99 -fa 1 -ctk q8_0
-ctv q8_0 -p 512 -n 32 -r 1` -> pp512 4627.23,
tg32 195.88, device line as above (Vulkan0 = the
9070 XT). Tonight's Vulkan numbers are 9070 XT
numbers.

Side observation: b12843's pp512 here (4,627) is
well above the fork build's 3,452.76 from the Q3
report -- consistent with the big tile being on
in the official build's Vulkan path.

## Item 2 -- #7: spawn lottery / noise floor

### Vulkan: 8 fresh processes

Command (each run a separate process):
`llama-bench -m <Q3> -ngl 99 -fa 1 -ctk q8_0
-ctv q8_0 -p 512 -n 128 -r 3`
Gate pre-arm: PASS (LM none, RAM 18.0 GB,
GPU 1,062 / 66 MB). GPU after every run:
(1,062, 66). Zero discards.

| Run | tg128 (tok/s) | pp512 |
|---|---|---|
| 1 | 200.17 | 4572.38 |
| 2 | 199.86 | 4571.83 |
| 3 | 199.83 | 4569.73 |
| 4 | 199.83 | 4569.80 |
| 5 | 199.94 | 4567.15 |
| 6 | 200.00 | 4561.43 |
| 7 | 199.93 | 4561.51 |
| 8 | 200.09 | 4558.27 |

n=8, min 199.83, max 200.17, mean **199.96**,
spread **0.34 tok/s (0.2%)**. One cluster.

### ROCm: 8 fresh server starts

Each start: vendor llama-server standalone
(`-m <Q3> --host 127.0.0.1 --port 18099 -c 16384
-t 12 -np 1 -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0`,
vendor bin on PATH), gate PASS before every start,
then ONE scored generation -- the fixed battery
code prompt, temp 0, 300 tokens -- timed from the
response `timings` block. The scored generation is
each process's **first** generation: process-start
state is the thing being measured. Loaded state
every start: GPU (15,281 ded / 180 shared MB).
Zero discards.

| Start | decode (tok/s) |
|---|---|
| 1 | 141.98 |
| 2 | 142.03 |
| 3 | 142.05 |
| 4 | 141.87 |
| 5 | 142.11 |
| 6 | 142.24 |
| 7 | 141.27 |
| 8 | 142.15 |

n=8, min 141.27, max 142.24, mean **141.96**,
spread **0.98 tok/s (0.7%)**. One cluster.

**Verdict:** the gfx1201 spawn lottery (reported
on Linux/R9700: ~33 vs ~26 tok/s bimodality) does
**not** reproduce on this Windows box on either
backend. Our working noise floor from here on:
**+-0.2% for Vulkan bench numbers, +-0.7% for
ROCm server first-generation numbers** -- any
future A/B gap smaller than that is not a result.
(For reference, the matched test's warmed ROCm
grand mean was 143.72; the ~1.2% step from
first-generation 141.96 to warmed ~143.7 is the
same warm-up effect its warmup row showed,
141.69 -> 143.98.)

## Item 3 -- #5: KV cache type at depth (Vulkan b12843)

One fresh bench process per (arm, depth):
`llama-bench -m <Q3> -ngl 99 -fa 1 -p 512 -n 128
-d <depth> -r 3 -ctk <X> -ctv <Y>`.
Gate PASS before every arm. Dedicated/shared GPU
memory sampled continuously during every run;
**rows whose shared peak crossed the 1,500 MB
trip line are marked * (spill) and excluded from
any average** -- they are reported because "where
it stops fitting" is the question. Every run
exited rc=0; nothing hard-failed to allocate --
past the fit point the Vulkan driver quietly
moves buffers to shared memory and decode falls
off the cliff instead.

### tg128 (decode, tok/s)

| depth | (a) q8_0/q8_0 | (b) f16/f16 | (c) f16 K / q8_0 V |
|---|---|---|---|
| 0 | 199.96 | **212.94** | 207.36 |
| 8192 | 163.20 | 162.03 | 163.65 |
| 16384 | **130.73** | 55.01 * | 124.15 |
| 32768 | 45.96 * | 20.76 * | 27.09 * |

(depth 0, arm (a) = the item-2 lottery mean --
identical flags. * = spill row.)

### peak shared GPU memory (MB) per row

| depth | (a) q8_0/q8_0 | (b) f16/f16 | (c) f16/q8_0 |
|---|---|---|---|
| 0 | ~66-100 | 84 | 84 |
| 8192 | 500 | 860 | 680 |
| 16384 | 1,246 | 1,989 * | 1,454 |
| 32768 | 2,119 * | 3,500 * | >1,500 * |

Peak dedicated stayed in a narrow band for every
row (14,188-15,423 MB) -- the card is essentially
full in all configs; what changes with depth and
KV type is how much *extra* lands in shared
memory.

### pp512 at depth (tok/s, for the record)

| depth | (a) | (b) | (c) |
|---|---|---|---|
| 0 | ~4,565 | 4,629.36 | 4,540.03 |
| 8192 | 2,744.66 | 1,328.90 | 2,276.43 |
| 16384 | 1,013.70 | 1,033.01 | 922.06 |
| 32768 | 764.58 | 714.57 | -- |

**Verdict:** Bob's cited evidence (quantized KV
decoding slower than f16 on gfx1201, head-dim
256) shows up here **only at empty context**:
f16/f16 decodes +6.5% faster at depth 0. By 8K --
where both still fit -- the three configs are
statistically tied (162.0-163.7, inside the
item-2 noise floor), so there is no measurable
per-token unpack penalty for this head-dim-128
model at depth. The depth story is capacity:
f16 KV doubles the cache, so **f16 stops fitting
between 8K and 16K** (at 16K it spills and
collapses to 55.01), while q8_0 holds 130.73 at
16K and only spills at 32K. At 32K nothing fits
beside a 12.85 GiB model on this card. Practical
consequence for Cory's actual setup (serving at
ctx 16384): **q8_0 KV stays the right default**;
f16 would buy ~6% only on short-context work and
would not survive a full 16K conversation.

Tooling note: the first KV pass (`batch1-kv`)
parsed depth rows as None -- llama-bench names
them `tg128 @ d16384`, and the parser required an
exact `tg128` field. All runs were rc=0; the 9
depth rows were rerun with fixed parsing
(`batch1-kv2`) behind fresh gates. The depth-0
rows and all memory peaks come from the first
pass; depth values from the rerun. No machine
state was involved in the discard.

## Item 4 -- #1: ROCBLAS_USE_HIPBLASLT=0 in LM Studio

This item took three attempts and found something
else first. The full trail is reported because
the intermediate failure is itself a result.

### Attempt 1+2: the load that could not happen

First run: LM Studio closed, relaunched with
`ROCBLAS_USE_HIPBLASLT=0` in its environment, JIT
load of the Q3 -> **HTTP 400**, error body
(recovered on the second run):
`Failed to load model "unsloth/qwen3-coder-30b-a3b-instruct".
Error: Failed to load model.` (The first job died
on that exception before its restore step; the
recovery run restored LM Studio to a normal
launch, verified empty, before proceeding.)

### Diagnosis: not the env var -- LM Studio's defaults

Control test: the identical JIT load in a
**normally launched** LM Studio instance failed
identically. LM Studio's own server log gives the
reason, verbatim lines:

```
common_fit_params: failed to fit params to free
  device memory: n_gpu_layers already set by user
  to 42, abort
ggml_backend_cuda_buffer_type_alloc_buffer:
  allocating 20992.00 MiB on device 0: cudaMalloc
  failed: out of memory
llama_init_from_model: failed to initialize the
  context: failed to allocate buffer for kv cache
LMSTUDIO_STARTUP_ERROR: {"code": "model_load_failed",
  "message": "Failed to initialize the context:
  failed to allocate buffer for kv cache"}
```

Inspection (read-only) confirmed LM Studio has
**no per-model concrete config for the Q3** --
its defaults ask for a ~21 GB KV allocation plus
a user-pinned layer count its fit logic refuses
to override, on a 16 GB card. The Q3 has simply
never been loadable through LM Studio's UI/API
defaults; every Q3 run tonight before this item
used the standalone server or the bench. The env
var is exonerated: the failure is identical with
and without it.

### Prerequisite fix (deviation, documented, reversible)

Created the Q3's concrete config, mirroring the
shape of tonight's Q4 config
(`...\user-concrete-model-default-config\unsloth\
Qwen3-Coder-30B-A3B-Instruct-GGUF\
Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf.json`):

- `llm.load.contextLength` = 16384
- `llm.load.llama.cpuThreadPoolSize` = 12
- `llm.load.llama.acceleration.offloadRatio` = 1.0
  (the 13.8 GB file fits whole -- proven by every
  standalone run; LM Studio's log then shows it as
  `n_gpu_layers ... 999999`, i.e. all layers)
- `llm.load.numParallelSessions` = 1
- `llm.load.llama.keepModelInMemory` = false

With it, JIT loads succeed in ~7 s. The file is
the only change left on the PC by this batch;
deleting it reverts LM Studio to the (broken)
defaults. Side benefit: Cory's daily driver can
now actually load the Q3.

### The A/B (through LM Studio, server-log timings)

Prompt: the rocBLASLt hunt's prefill text
(steam-engine passage x55; log counts 3,652
tokens, API usage 3,655), max_tokens 16, temp 0.
First send scored; the second send returned in
0.4 s wall in both arms (LM Studio prompt cache)
and measures nothing.

| Arm | prompt eval (log) | Tensile error in log |
|---|---|---|
| CONTROL (normal launch) | 9,055.42 ms / 3,652 tok = **403.29 tok/s** | **YES** (2 lines) |
| ENV (`ROCBLAS_USE_HIPBLASLT=0`) | 8,844.00 ms / 3,652 tok = **412.94 tok/s** | **NO** (0 lines) |

Both arms ran in identical machine state (gate
passed at idle before each load; loaded state in
both: ~14,420-14,488 MB dedicated, **~2,844-2,845
MB shared**, RAM free ~4.3-4.4 GB in the loaded
state). Delta: **+9.65 tok/s (+2.4%)** -- inside
any honest noise band for a single-prompt measure;
the env var does not move prefill.

Against the baseline: **3,991.9 tok/s was not
beaten -- it was not approached.** Through LM
Studio, this prompt prefills at ~400 tok/s in
both arms, ~10x below the *same vendor engine*
running standalone (3,991.9, rocBLASLt hunt,
config F). The visible correlate: the LM-hosted
engine sits with ~2.8 GB in GPU shared memory
where the standalone server sat at 180 MB. This
test does not isolate the mechanism (LM Studio's
spawn flags, KV defaults, and allocation path all
differ from the standalone invocation), and no
root cause is claimed -- but the pattern rhymes
with tonight's established one: on this box,
shared-memory residency is what slow looks like,
whatever puts it there.

**Verdict:** Bob's #1 premise -- that the broken
hipBLASLt attempt taxes LM Studio prefill and
`=0` restores it -- is **not borne out**. The var
does exactly one proven thing: it takes the
`Cannot read "TensileLibrary_lazy_gfx1201.dat"`
error out of the log. For speed it is a no-op,
consistent with the standalone finding that the
error is cosmetic. And the item's real discovery
is the one nobody ordered: **LM Studio's serving
path costs this model ~10x on long-prompt prefill
vs its own engine standalone** -- now the largest
unexplained gap on the board, ahead of the
ROCm/Vulkan decode gap the matched test settled.

## Gate log (summary)

| Arm | Gate result |
|---|---|
| #2/#3 spot run | PASS (LM none, RAM 18.0, GPU 1,062/66) |
| #7 Vulkan (pre-arm) | PASS (LM none, RAM 18.0, GPU 1,062/66) |
| #7 ROCm (before each of 8 starts) | PASS x8 (loaded state each: 15,281/180) |
| #5 KV arms (a/b/c, both passes) | PASS x6 |
| #1 LM arms | LM empty verified + idle baseline before each load; arms in identical state |

Machine-state discards: **none** in the whole
batch. (The distressed signature -- shared GPU in
the gigabytes *before* a load, RAM under 8 GB --
never appeared at a gate. The ~2.8 GB shared in
item 4 is the LM-hosted *loaded* state, present
identically in both arms, and is reported as a
finding rather than treated as contamination.)

## Housekeeping / final state

- LM Studio relaunched **normally** (no env var)
  at the end and verified: API up, **no models
  loaded**, no standalone llama-server processes.
- GPU back at idle baseline: **1,062 MB dedicated
  / 66 MB shared**. RAM free 20.2 GB (note: the
  pre-batch agent ping at 12:33 AM already showed
  18.1 GB available -- the difference from the
  25.6 GB recorded earlier in the night predates
  Batch 1 and is not held by any batch process;
  final check lists only LM Studio's own
  processes).
- Changes left on the PC: **one file** -- the Q3
  concrete config documented in item 4 (needed
  for LM Studio to load the model at all;
  reversible by deletion). No driver changes, no
  registry changes, vendor bin untouched.
- Jobs: `20261129-003347-batch1-checks`,
  `20261129-003446-batch1-lottery-vk`,
  `20261129-003742-batch1-lottery-rocm`,
  `20261129-004141-batch1-kv`,
  `20261129-004851-batch1-kv2`,
  `20261129-005827-batch1-envvar` (crashed on the
  HTTP 400; recovered by the next job),
  `20261129-010053-batch1-envvar2`,
  `20261129-010316-batch1-envvar3`,
  `20261129-010535-batch1-envvar4`,
  `20261129-010656-batch1-envvar5`,
  `20261129-010943-batch1-finalcheck`.
  ("failed" labels are the known Joe Link v1.0
  meta-save bug unless noted; outputs complete.)
