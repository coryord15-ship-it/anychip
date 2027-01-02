# Depth, Tensors, and a Missing Bench -- Bob's #9, #10, #13

**Date:** Nov 29, 2026, ~2:47-3:13 AM EST
**Order:** overnight chain link (Bob's items #10, #13, #9).
Subject: the UD-Q3_K_XL
(`Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf`,
13,806,312,608 bytes) from LM Studio's models
folder. Instruments: official Vulkan b12843 at
`D:\YourProject\moe-arm2\vulkan-official\b12843\`
and Lemonade's ROCm b1391 at
`D:\YourProject\moe-arm2\lemonade-b1391\build\`.
**Clean-machine gate before every arm** (free
RAM > 8 GB, GPU shared < 400 MB, dedicated
< 2,500 MB, no llama processes; tonight's idle
baseline is the post-crash one from the knob
sweep: ~552-589 MB dedicated / ~134-148 MB
shared). Bench/server-reported timings only.
FA on and q8_0 KV in every depth arm.

## Verdicts, one line each

1. **Tensor census (#10):** the file carries
   **11 Q6_K tensors and zero Q2_K tensors**.
   Q6_K is the LM head plus 10 scattered
   attention-output tensors -- 0.30 GiB, 2.3%
   of the file's tensor bytes. The bulk is
   Q3_K (132 tensors, 82.7% of bytes, nearly
   all of it experts). A Q6_K/Q2_K tile fix
   (PR #25587, closed unmerged) would have
   almost nothing to act on in this file.
2. **hipblaslt-bench (#13): NOT FOUND** in any
   scoped root -- not in the Lemonade tree,
   not in any LM Studio backend folder, not
   in the ROCm venv, not under
   `C:\Program Files\AMD`. Bob's blocker
   stands: no Windows package on this box
   ships the bench executable.
3. **Depth (#9):** Vulkan holds up best at
   working depths (tg128 160.59 @ 8K, 144.30
   @ 16K, fresh processes). Lemonade's
   Batch 2 collapse (67.88 @ 8K) **reproduces
   only under Batch 2's combined protocol**
   (69.75); in a fresh process Lemonade
   degrades *smoothly* -- 172.90 / 136.07 /
   115.60 / 86.54 at depths 0 / 8K / 16K /
   32K. The cliff is a memory-state effect,
   not an FA-at-depth kernel cliff. At 32K
   the fit inverts: the Vulkan bench spills
   (aborted, marked) while Lemonade fits and
   runs. The old LM Studio vendor engine is
   slowest at depth (110.77 @ 8K, 96.02 @ 16K
   via server timings) but shows no cliff.

---

## Item 1 -- #10: tensor census of the UD-Q3_K_XL

Method: pure-Python GGUF v3 header parse on
the PC (the torch venv has no `gguf` module;
neither build tree ships a usable dump tool
for this -- see the cross-check note below).
**Validation:** the parse is byte-exact --
the sum of tensor extents (max offset+size =
13,800,339,456) equals the file's data region
(file size 13,806,312,608 minus the 5,973,152
header) with a difference of **0**. 579
tensors, 44 metadata pairs, alignment 32, no
unknown type codes.

### By type

| Type | Tensors | Elements | Bytes | GiB | Share |
|---|---|---|---|---|---|
| Q3_K | 132 | 26,575,110,144 | 11,418,992,640 | 10.635 | 82.7% |
| Q4_K | 177 | 3,471,572,992 | 1,952,759,808 | 1.819 | 14.2% |
| Q6_K | **11** | 395,051,008 | 324,065,280 | 0.302 | 2.3% |
| Q5_K | 18 | 77,594,624 | 53,346,304 | 0.050 | 0.4% |
| F32 | 241 | 12,793,856 | 51,175,424 | 0.048 | 0.4% |
| Q2_K | **0** | -- | -- | -- | 0% |

### Where the types live (class x type)

| Class | Types |
|---|---|
| Experts (144) | Q3_K 132, Q4_K 12 |
| Attention (192) | Q4_K 164, Q5_K 18, Q6_K 10 |
| Embedding (1) | Q4_K 1 |
| LM head (1) | Q6_K 1 |
| Router (48) | F32 48 |
| Norms (241 total F32) | attn-side 144, ffn 48, final 1, router incl. above |

Detail:

- **Q6_K (11):** `output.weight` (the LM
  head) plus `attn_output.weight` in layers
  0, 5, 7, 33, 37, 38, 40, 44, 46, 47.
- **Q2_K (0):** none anywhere in the file.
- **Experts:** every `ffn_gate_exps` (48) and
  `ffn_up_exps` (48) tensor is Q3_K. The
  down-projections split: 36 Q3_K + 12 Q4_K
  (layers 1, 2, 3, 21, 28, 41, 42, 43, 44,
  45, 46, 47).
- **Attention:** q/k/v are Q4_K in 43 layers
  and Q5_K in 5 (layers 1, 2, 45, 46, 47);
  `attn_output` is Q4_K 35, Q5_K 3 (layers
  1, 2, 45), Q6_K 10 (above). The UD recipe
  spends its extra bits on the first two and
  last three layers' attention, scattered
  late-layer attention outputs, and the head
  -- the expert bulk stays at Q3_K.

**Reading for #10:** PR #25587's retuned
tiles target Q6_K and Q2_K prefill. On this
file that is 11 tensors and 2.3% of bytes for
Q6_K, and literally nothing for Q2_K (whose
cited gains were the larger ones, +200%).
Even a perfect tile fix could not move this
model's prefill materially. Record closed.

Cross-check note: the Lemonade tree's
`llama-gguf.exe` was run against the file; it
is a self-test harness, not a dump tool -- it
read the header correctly (version 3,
alignment 32, data offset 5,973,152, 44 KV,
tensor[0] = `output.weight` 2048x151936 --
all matching the parse) and then asserted on
its built-in fixture expectation
(`data[0] == 100.0`) and exited 0xC0000409.
The header facts cross-check; the byte-exact
extent validation above is the stronger
proof of the census.

## Item 2 -- #13: hipblaslt-bench search

Scoped recursive file search, both spellings
(`hipblaslt-bench*`, `hipblaslt_bench*`),
in exactly these roots:

| Root | Hits |
|---|---|
| `D:\YourProject` | 0 |
| `D:\YourProject\moe-arm2\lemonade-b1391` | 0 |
| `~\.lmstudio\extensions\backends` (all runtime + vendor folders) | 0 |
| `C:\Program Files\AMD` | 0 |
| `D:\YourProject\gpu-driver-research\windows\venv-rocm10` | 0 |

**Not found.** The box has the hipBLASLt
*runtime* (vendor `libhipblaslt.dll`; the
Lemonade package's `hipblaslt\library\`
Tensile tree, per Batch 2) but no package on
it ships `hipblaslt-bench.exe`. The offline
tuning-file workflow in Bob's #13 has no
instrument here; nothing was run.

## Item 3 -- #9: decode at depth, FA on

Protocol A (isolated): `llama-bench -ngl 99
-fa 1 -ctk q8_0 -ctv q8_0 -p 0 -n 128
-d <depth> -r 3`, one fresh process per
engine per depth, gate before each arm,
shared GPU memory sampled throughout (spill
line 1,000 MB). Protocol B (combined) is
Batch 2's exact protocol, rerun tonight with
memory sampling: `-p 512,4096 -n 128
-d 0,8192 -r 3` in a single process.

### Protocol A -- tg128 by depth (fresh process per depth)

| Engine | d0 | d8192 | d16384 | d32768 |
|---|---|---|---|---|
| Vulkan b12843 | 199.77 +/- 2.03 | 160.59 +/- 1.24 | 144.30 +/- 0.95 | **spill -- aborted, marked** |
| Lemonade b1391 | 172.90 +/- 2.32 | 136.07 +/- 1.25 | 115.60 +/- 0.20 | 86.54 +/- 0.07 |

Spill notes: Vulkan @ 16384 peaked at 950 MB
shared -- under the 1,000 MB line, but
elevated; treat that figure as near-spill.
Vulkan @ 32768 crossed the line (peak
1,158 MB); the run was killed and the arm is
marked spilled, no number claimed. Lemonade
never approached the line (peaks 152 / 249 /
257 / 276 MB across the four depths).

### Protocol B -- combined run (Batch 2 replication)

| Engine | pp4096 @ d0 | tg128 @ d0 | tg128 @ d8192 | Peak dedicated | Peak shared |
|---|---|---|---|---|---|
| Vulkan b12843 | 4,048.79 | 200.08 | **165.63** | 14,699 MB | 575 MB |
| Lemonade b1391 | 4,533.69 | 173.67 | **69.75** | **15,630 MB** | 890 MB |

Batch 2's figures replicate: Vulkan 166.12
-> 165.63 tonight, Lemonade 67.88 -> 69.75.
The d0 rows also replicate both batches
(Vulkan ~200, Lemonade ~174). At-depth
prefill degrades in the combined run too
(pp4096 @ d8192: Vulkan 2,559.68, Lemonade
2,994.29).

### The vendor engine at depth (LM Studio 2.83.0 ROCm, standalone)

The vendor bin ships DLLs only; the server
is the 2.83.0 backend's `llama-server.exe`
run standalone with the vendor bin on PATH
(the ROCBLASLT report's recipe), `-c 40000
-ngl 99 -fa 1 -ctk q8_0 -ctv q8_0`. Depth
arms are single `/completion` requests with
token-id prompts of exactly 8,192 / 16,384
tokens and 128 predicted; timings are the
server's own. (Different instrument from
llama-bench -- read as the old engine's
serving behaviour at depth, not a bench row.)

| Depth | Prefill (tok/s) | Decode (tok/s) | Peak shared |
|---|---|---|---|
| 8,192 | 1,200.66 | 110.77 | 453 MB |
| 16,384 | 958.66 | 96.02 | 453 MB |

No spill, no cliff (-13% from 8K to 16K) --
just the slowest decode at depth of the
three, consistent with its shallow deficit.

### Verdict

- **Which engine holds up at working
  depths:** Vulkan, in both protocols --
  160.6-165.6 @ 8K and 144.30 @ 16K, against
  Lemonade's 136.07 / 115.60 (isolated) and
  the vendor server's 110.77 / 96.02.
- **Is the Lemonade collapse depth-driven
  or present from d0?** Neither, cleanly.
  At d0 the ROCm build is healthy (172.9-
  174.4 across three sessions). In a fresh
  process its depth tax is a smooth slope
  (-21% / -15% / -25% per doubling) -- the
  FA path does not fall off a cliff. The
  cliff appears only when depth meets a
  process already carrying large-batch
  prefill state: in the combined run the
  ROCm process peaks at 15,630 MB dedicated
  (931 MB more than Vulkan's peak) before
  the depth test starts, and tg128 @ 8K
  drops to ~70. Depth is a necessary
  ingredient; in-process memory pressure is
  the trigger. That state is not a bench
  curiosity -- a server that has served big
  prompts lives in it -- so the collapse is
  a real serving hazard of this build, with
  a memory-state mechanism, not a kernel
  cliff at depth.
- **At 32K the fit inverts:** the Vulkan
  bench cannot hold 32K beside this model
  without spilling into shared memory
  (aborted and marked, matching Batch 1's
  32K finding), while the ROCm build fits
  cleanly and decodes 86.54. For contexts
  beyond 16K, tonight's fit evidence favours
  the ROCm build; for decode speed at
  8-16K, Vulkan, by 18-25%.

## Gate log (summary)

| Arm | Gate |
|---|---|
| Census + search (read-only) | n/a -- snapshot 22.43 GB RAM free, GPU 552/134, no llama procs |
| Protocol A, all 6 arms (d0/8192/16384 x 2) | PASS attempt 1 each (RAM 22.34-22.38, GPU 552/134) |
| Protocol A, 32768 attempts x 2 | PASS attempt 1 each; Vulkan arm spill-aborted by design |
| Protocol B, both engines | PASS (RAM 22.26-22.27, GPU 589/137) |
| Vendor server | PASS pre and post (RAM 22.25, GPU 589/137); server killed, no procs remain |
| Final check | no llama procs; GPU 589/137; RAM free 22.24 GB |

## Discards and tooling notes

- **Vulkan tg128 @ 32768: SPILL-ABORTED** --
  shared GPU memory crossed 1,000 MB (peak
  1,158 MB); the process was killed and the
  arm marked, per protocol. No number
  claimed.
- **Vendor server, first submission: NO
  RUN** -- its pre-gate fired while the
  replication bench still held the GPU
  (the two jobs overlapped) and the script
  exited on the failed gate. Rerun clean as
  `depth-vendor-server2`; all vendor numbers
  are from the rerun.
- **llama-gguf cross-check:** crashed on its
  own fixture assertion after reading the
  header correctly (see Item 1). The census
  stands on the byte-exact parse validation.
- Machine-state discards: none. Every
  reported figure was taken behind a passed
  gate in a fresh process.

## Housekeeping / final state

- LM Studio was never loaded or reconfigured
  by these jobs; no llama-bench /
  llama-server processes remain; GPU at idle
  (589 MB dedicated / 137 MB shared), RAM
  free 22.24 GB.
- Nothing was installed, downloaded, or left
  on disk on the PC. Scripts live Joe-side:
  `~/workspace/joe-link/depth-recon.py`,
  `depth-census-search.py`,
  `depth-census-detail.py`, `depth-bench.py`,
  `depth-bench2-replication.py`,
  `depth-vendor-server.py`.
- Jobs: `20261129-024704-depth-recon`,
  `...-024825-depth-census-search`,
  `...-024916-depth-census-detail`,
  `...-024917-depth-bench`,
  `...-025437-depth-bench2-replication`,
  `...-025438-depth-vendor-server` (no run,
  superseded), `...-030654-depth-vendor-server2`.
  ("failed" labels are the known Joe Link
  v1.0 meta-save bug unless noted; outputs
  complete.)
