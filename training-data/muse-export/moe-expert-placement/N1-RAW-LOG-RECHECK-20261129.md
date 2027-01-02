# N1 -- Raw-Log Recheck (Bob's test N1, review #14 section 5)

**Date:** Nov 29, 2026, ~10:46 AM EST
**Order:** Bob's test N1 -- no-GPU record fix. Re-derive the
Batch 2 decode profile from the RAW log before anything
goes upstream; capture the RAW `ggml_vulkan` device line.
**Instruments:** the preserved raw log
`D:\YourProject\moe-arm2\vk_perf.txt` (119,859 bytes,
1,746 lines -- matches Batch 2's description); the
official b12843 binaries at
`D:\YourProject\moe-arm2\vulkan-official\b12843\`
(`--list-devices` only -- no model load, no benchmark);
`vulkaninfo` (present at `C:\Windows\System32\
vulkaninfo.exe`). Job `20261129-104645-n1-recheck`
(the "failed" label is the known Joe Link v1.0 meta-save
bug; exit code 0, output complete, DONE marker present).
**Cross-check:** tensor census in
DEPTH-AND-TENSORS-RESULTS.md (byte-validated GGUF parse).
Byte counts below use exact K-quant block sizes
(Q3_K 110 B, Q4_K 144 B, Q5_K 176 B, Q6_K 210 B per
256 elements); these ratios reproduce the census's
per-type byte totals exactly.

## Verdicts, one line each

1. **Dispatches per token: 821** -- the sum of the
   logger's count column over the 23 op lines of a
   decode block, constant across all 63 decode blocks.
   The record's "99" (EVERYTHING-FOR-BOB) and
   "48 layers x ~23 dispatches" (Batch 2) are both
   wrong; 23 is the number of op *lines*, not
   dispatches.
2. **The down/gate-up labels are swapped.** By the
   shape rule (down-projection k=768, gate/up k=2048),
   the 1,282.1 us line (24.8%) is **gate/up**, and the
   down-projection is the two k=768 lines totalling
   865.1 us (16.8%). The counts fingerprint-match the
   census exactly: gate/up count 96 (48 layers x 2),
   Q3_K down count 36, Q4_K down count 12.
3. **There is no "q4_K gate/up" op.** Every expert
   gate/up tensor is Q3_K (census). The only Q4_K
   MUL_MAT_ID line is the down-projection (178.3 us).
4. **The device line in the record is not from this
   machine.** Raw line today: **AMD proprietary
   driver, warp size 64** (verbatim below);
   `vulkaninfo` confirms driverName "AMD proprietary
   driver", driverInfo "26.11.2 (LLPC)". The record's
   "RADV NAVI48 / warp size 32" cannot have come from
   this Windows/Adrenalin box. Consequence: PR
   #32395's AMD-proprietary-compiler gain is in scope
   here -- Bob's N9 precondition is MET.
5. **What survives:** the headline (5,161.8 us/token,
   193.73 tok/s), every family share (matmul 77.1%,
   experts 41.6%, dense 35.5%, norms 9.7%, attention
   5.8%, routing 3.2%), and "no launch-gap bubble"
   (op totals = 100.00% of the logger's Total). What
   changes: per-op labels, per-op bytes/GB/s, the
   dispatch total, and the effective-bandwidth
   headline (~291 -> ~319 GB/s) once bytes are
   computed exactly from the census.

---

## 1. The raw device line (verbatim)

From `llama-bench.exe --list-devices` (b12843,
today; `llama-cli.exe --list-devices` printed only
the high-level list `Vulkan0: AMD Radeon RX 9070 XT
(16304 MiB, 15419 MiB free)`):

```
ggml_vulkan: Found 1 Vulkan devices:
ggml_vulkan: 0 = AMD Radeon RX 9070 XT (AMD proprietary driver) | uma: 0 | rebar: 1 | fp16: 1 | bf16: 1 | fp4: 0 | warp size: 64 | shared memory: 32768 | int dot: 1 | matrix cores: KHR_coopmat
```

`vulkaninfo` (2,126 lines; driver/device lines):

```
deviceName        = AMD Radeon RX 9070 XT
driverName        = AMD proprietary driver
driverInfo        = 26.11.2 (LLPC)
driverVersion     = 2.0.416 (8389024)
apiVersion        = 1.4.359 (4211047)
vendorID          = 0x1002
```

The raw log itself contains no device line (its head
is the llama-cli banner: build `b12843-918fe468d`,
the Q3 model path, and the prompt `write a
quicksort in C` -- see correction C3). The record's
device line (EVERYTHING-FOR-BOB section 5.2) reads
`(RADV NAVI48) | uma: 0 | fp16: 1 | warp size: 32 |
matrix cores: KHR_coopmat`. RADV is Mesa's driver
(Linux); this box runs AMD's proprietary Windows
driver with the LLPC compiler, warp size 64 --
matching the #33270 filer's line on the same card
and OS build, as Bob suspected.

## 2. Corrected per-op table (decode, per token)

63 steady-state decode blocks (blocks 2-64 of 65;
blocks 0-1 are prompt eval). Counts are exact and
identical in every decode block (min = max). Times
are 63-block means; total 5,161.8 us/token.
Labels corrected by the shape rule; byte counts
recomputed from census shapes (8 active experts per
layer; each expert matrix 2048x768 elements).

### Expert matmuls (MUL_MAT_ID) -- 144 dispatches

| Op (corrected label) | Count/tok | us/tok | Share | Bytes/tok | GB/s |
|---|---|---|---|---|---|
| **gate/up** Q3_K, m=768 n=8 k=2048 | 96 | 1,282.1 | 24.8% | 0.519 GB | **405** |
| **down** Q3_K, m=2048 n=8 k=768 (fused w/ SwiGLU mul) | 36 | 686.8 | 13.3% | 0.195 GB | **283** |
| **down** Q4_K, m=2048 n=8 k=768 (fused w/ SwiGLU mul) | 12 | 178.3 | 3.5% | 0.085 GB | **476** |
| Expert subtotal | 144 | 2,147.2 | 41.6% | 0.799 GB | 372 |

Count fingerprints vs the census: gate/up 96 =
48 layers x (gate + up as separate dispatches,
aggregated into one logger line); Q3_K down 36 =
the census's 36 Q3_K down layers; Q4_K down 12 =
the census's 12 Q4_K down layers (layers 1, 2, 3,
21, 28, 41-47). The old record's label swap also
hid a real result: **the Q3_K down-projection is
the slowest expert op per byte (283 GB/s, 44% of
spec)** -- Bob's Draft B line "the down-projection
(k=768) is the slowest per byte" is true of the
corrected table.

### Dense matmuls (MUL_MAT) -- 241 dispatches

| Op | Count/tok | us/tok | Share | Bytes/tok | GB/s |
|---|---|---|---|---|---|
| attn q-proj Q4_K, m=4096 k=2048 | 43 | 446.3 | 8.6% | 0.203 GB | 455 |
| LM head Q6_K, m=151936 k=2048 | 1 | 414.5 | 8.0% | 0.255 GB | **616** |
| attn output Q4_K, m=2048 k=4096 (fused add) | 35 | 366.4 | 7.1% | 0.165 GB | 451 |
| router F32, m=128 k=2048 | 48 | 168.2 | 3.3% | 0.050 GB | 299 |
| attn k/v-proj Q4_K, m=512 k=2048 | 86 | 161.9 | 3.1% | 0.051 GB | 313 |
| attn output Q6_K, m=2048 k=4096 (fused add) | 9 | 134.2 | 2.6% | 0.062 GB | 461 |
| attn q-proj Q5_K, m=4096 k=2048 | 5 | 59.2 | 1.1% | 0.029 GB | 487 |
| attn output Q5_K, m=2048 k=4096 (fused add) | 3 | 43.5 | 0.8% | 0.017 GB | 398 |
| attn k/v-proj Q5_K, m=512 k=2048 | 10 | 21.6 | 0.4% | 0.007 GB | 334 |
| attn output Q6_K, m=2048 k=4096 (unfused) | 1 | 14.7 | 0.3% | 0.007 GB | 468 |
| Dense subtotal | 241 | 1,830.4 | 35.5% | 0.846 GB | 462 |

Count fingerprints: q-proj 43 Q4_K + 5 Q5_K = 48
layers (census: q/k/v Q4_K in 43 layers, Q5_K in
5); k/v 86 = 43 x 2 and 10 = 5 x 2 (m=512 is the
4-KV-head width); attn output 35 + 3 + 9 + 1 = 48
(census: Q4_K 35, Q5_K 3, Q6_K 10 -- the Q6_K
tenth dispatch is the unfused line).

### Everything else -- 436 dispatches

| Op | Count/tok | us/tok | Share |
|---|---|---|---|
| FLASH_ATTN_EXT (q n=1) | 48 | 299.5 | 5.8% |
| RMS_NORM_MUL (2048) | 97 | 281.1 | 5.4% |
| TOPK_MOE_EARLY_SOFTMAX_NORM (routing) | 48 | 167.5 | 3.2% |
| RMS_NORM_MUL_ROPE_VIEW_SET_ROWS | 48 | 119.5 | 2.3% |
| MULTI_ADD ADD | 48 | 115.3 | 2.2% |
| RMS_NORM_MUL_ROPE | 48 | 99.4 | 1.9% |
| SET_ROWS | 48 | 56.6 | 1.1% |
| GLU | 48 | 40.9 | 0.8% |
| ADD | 1 | 2.4 | 0.0% |
| GET_ROWS | 2 | 2.0 | 0.0% |

(Non-matmul ops move vectors and KV, not weights;
no weight-byte figure applies. KV reads at the
profile's ~85-token context are ~8 MB/token --
under 0.5% of the weight traffic.)

### Totals

- **Dispatches per token: 821** (144 expert +
  241 dense matmul + 436 other), across 23 op
  lines. Matmul dispatches alone: 385.
- **Weight bytes per token: 1.645 GB** (experts
  0.799 + dense 0.846). Closure check: 1.645 GB
  active + 0.175 GB embedding (read only as a
  single GET_ROWS row) + the inactive 15/16 of
  expert bytes reconciles to the file's
  13,800,339,456-byte data region.
- **Effective rate: ~319 GB/s** (1.645 GB /
  5,161.8 us) = ~50% of the 640 GB/s spec, ~59%
  of the ~538 GB/s measured streaming rate.
- **No corrected figure exceeds the ~640 GB/s
  spec.** The fastest op is the LM head at
  616 GB/s (96% of spec). (The OLD table, paired
  with census bytes, implied 1,579 GB/s for
  "gate/up in 328.7 us" -- 2.5x spec, physically
  impossible; that impossibility is what proved
  the old table internally inconsistent.)

## 3. CORRECTIONS LIST

Every statement in the three closing documents
that the raw log (or the census, via the log)
contradicts, with the corrected value. Documents:
**EFB** = EVERYTHING-FOR-BOB-20261129.md,
**OC** = OVERNIGHT-CHAIN-20261129.md,
**B2** = BATCH2-RESULTS.md. (This report does not
edit them; Joe applies the edits.)

**C1 -- Device line (EFB section 5.2).**
Stated: `ggml_vulkan: 0 = AMD Radeon RX 9070 XT
(RADV NAVI48) | uma: 0 | fp16: 1 | warp size: 32 |
matrix cores: KHR_coopmat`.
Correct: `(AMD proprietary driver) | uma: 0 |
rebar: 1 | fp16: 1 | bf16: 1 | fp4: 0 | warp
size: 64 | shared memory: 32768 | int dot: 1 |
matrix cores: KHR_coopmat` (verbatim, section 1
above); vulkaninfo driverName "AMD proprietary
driver", driverInfo "26.11.2 (LLPC)". Downstream
effect: open decision #3 / test N9 -- PR
#32395's gain targets the AMD proprietary
compiler, which this box has; the RADV reading
would have killed the test on a false premise.

**C2 -- ngram task size (EFB section 5.5).**
Stated: "48 output tokens per task, three
whole-file rename-and-return tasks (~1,597
server tokens each)".
Correct: the tasks **produced ~1,600 output
tokens each** (prompts 1,597 tokens, max_tokens
2600; draft denominators 1536/1600; outputs
6,194-6,362 characters). "48" is the mean
drafted length (~47-49 tokens) misread as the
output length. B2 itself is correct on this
point and needs no edit here.

**C3 -- Profile protocol (EFB section 5.5).**
Stated: "`llama-cli`, `-c 4096 -n 200 -ngl 99
-fa 1 -ctk q8_0 -ctv q8_0 -t 12`, temp 0.8, one
fixed prompt".
Correct per the raw log's own head and B2: the
run was `llama-cli -m <Q3> -ngl 99 -fa 1 -t 12
-p "write a quicksort in C" -n 64` (build
b12843-918fe468d; the log's head shows that
prompt verbatim; 65 blocks = 2 prompt + 63
decode, which fits -n 64, not -n 200; no
-ctk/-ctv flags, so KV was the f16 default).

**C4 -- Dispatch total (EFB section 5.5, two
statements).**
Stated: "The graph has exactly 99 logged op
calls per token (48 layers x 2 + norm + LM head
+ one extra)" and "the token is ~99 small
dispatches whose per-call efficiency varies
2.3x".
Correct: **821 dispatches per token** (sum of
the count column; section 2). The "2.3x
efficiency spread" framing also falls with C8:
the corrected matmul spread is 283-616 GB/s.

**C5 -- Dispatch total (B2, "Reading the map").**
Stated: "A token is 48 layers x ~23
dispatches".
Correct: 23 is the number of op **lines** per
decode block; the dispatches sum to **821 per
token** (and 48 x 23 = 1,104 would not equal
821 either -- the sentence is wrong both ways).

**C6 -- Down/gate-up label swap (B2 top-op
table and "Reading the map"; EFB section 5.5
top-ops and scorecard item #28).**
Stated: the 1,282.1 us / 24.8% line is the
"q3_K down-proj", "the single largest op",
"the q3_K down-projection at 24.8% of the
whole token" (EFB scorecard: "expert matvecs
41.6% -- the q3_K down-proj alone 24.8%").
Correct: that line (m=768 n=8 **k=2048**) is
**gate/up**. The down-projection (k=768) is
686.8 us Q3_K + 178.3 us Q4_K = **865.1 us,
16.8%**; Q3_K down alone is 13.3%. B2's table
labels the k=768 Q3_K line "(expert gate/up)"
-- also swapped. The expert family total
(2,147.2 us, 41.6%) is unaffected.

**C7 -- EFB section 5.5 "Top individual ops"
figures.** Of the ten figures listed, only two
(1,282.1 -- mislabeled, see C6 -- and LM head
414.5) exist in the raw log. The other eight
appear nowhere in the log's 63-block
aggregates:
- "q4_K gate/up (MUL_MAT_ID) 371.0" -- no such
  op exists (C8); the Q4_K MUL_MAT_ID aggregate
  is 178.3 us.
- "q3_K gate/up (MUL_MAT_ID) 328.7" -- gate/up
  Q3_K aggregate is 1,282.1 us.
- "q4_K dense down (MUL_MAT) 327.8" -- no op
  aggregates to 327.8; attn output Q4_K is
  366.4 us.
- "q5_K attn output (MUL_MAT) 292.2" -- actual
  43.5 us.
- "RMS_NORM 251.2" -- RMS_NORM_MUL alone is
  281.1 us; the norms family is 500.0 us.
- "q5_K attn q (MUL_MAT) 248.8" -- actual
  59.2 us.
- "FLASH_ATTN_EXT 249.5" -- actual 299.5 us.
- "q6_K attn output (MUL_MAT) 167.3" -- actual
  148.9 us (134.2 fused + 14.7 unfused).

**C8 -- "q4_K gate/up" does not exist (EFB
section 5.5, two statements; implied by B2's
table ordering).**
Stated: a "q4_K gate/up (MUL_MAT_ID)" op with
its own time and bandwidth.
Correct: per the census, **every** expert
gate/up tensor (96 of 96) is Q3_K; Q4_K appears
in experts **only** in the 12 down tensors.
The Q4_K MUL_MAT_ID line in the log (count 12,
k=768) is that down-projection. Any upstream
text (Bob's Draft B brackets included) must
not use a q4_K gate/up figure.

**C9 -- Per-op byte counts and GB/s (EFB
section 5.5, "Bandwidth proof points").**
Stated: "q3_K down-proj reads 0.336 GB in
1,282.1 us = 262 GB/s (41% of spec); q4_K
gate/up 0.134 GB in 371.0 us = 362 GB/s; q3_K
gate/up 0.201 GB in 328.7 us = 612 GB/s -- the
same op family spans 262-612 GB/s".
Correct (census bytes, section 2): gate/up
0.519 GB in 1,282.1 us = **405 GB/s**; down
0.280 GB (0.195 Q3_K + 0.085 Q4_K) in 865.1 us
= **323 GB/s blended** (Q3_K 283, Q4_K 476);
expert family overall 0.799 GB in 2,147.2 us =
372 GB/s. No 262/362/612 figures survive.

**C10 -- Dense aggregate (EFB section 5.5).**
Stated: "Dense matmuls aggregate ~1,415.9 us
for ~0.37 GB ~ 260 GB/s".
Correct: dense matmuls = **1,830.4 us** (the
doc's own family table says so) reading
**0.846 GB** of weights = **~462 GB/s**.

**C11 -- Bytes per token / effective rate
(EFB section 5.5 and scorecard item #28; B2
"Effective rate check"; EFB section 6.1).**
Stated: "Decode reads ~1.5 GB of weights per
token ... ~291 GB/s ~ 54% of the ~538 GB/s
measured streaming rate" (EFB, B2); "our
194.44 runs at ~47% of spec bandwidth"
(EFB section 6.1).
Correct: exact census bytes give **1.645 GB
per token -> ~319 GB/s = ~59% of the 538
streaming rate, ~50% of the 640 spec** (the
section 6.1 figure likewise becomes ~50%).
The qualitative claim -- about half the card's
bandwidth, loss inside the dispatches --
stands; every derived percentage moves.

**C12 -- LM head bytes/rate (EFB section 5.5
and scorecard; OC Batch-2 summary row; B2
"Reading the map"). Precision refinement, not
a contradiction.**
Stated: "reads 0.257 GB in 414.5 us = 619
GB/s, ~97% of the 640 GB/s spec".
Correct with exact Q6_K block bytes (210 B /
256 elements): **0.255 GB -> 616 GB/s, ~96%
of spec**. (619 came from the nominal 6.6
bits/element instead of the exact block size.)
The conclusion -- the one big dispatch runs at
full memory speed -- is unchanged.

### Verified as correct (no edit needed)

- Headline: 5,161.8 us/token = 193.73 tok/s;
  op totals = 100.00% of logged graph time;
  "no hidden launch-gap bubble".
- Family shares: matmul 77.1% (experts 41.6%,
  dense 35.5%), norms 9.7%, attention 5.8%,
  routing/softmax 3.2%, elementwise 3.1%,
  rows/plumbing 1.1%.
- B2's per-line us/token values in its top-op
  table all match the raw aggregates; only
  two parenthetical labels are swapped (C6).
- OC contains no per-op labels, no dispatch
  total, and no device line (grep-verified);
  its only affected figure is C12.

## Housekeeping / final state

- Nothing was benchmarked; the only binary
  invocations were `--list-devices` (no model
  load). Nothing installed, downloaded, or left
  on disk on the PC. Script lives Joe-side:
  `~/workspace/joe-link/n1-recheck.py`.
- The closing documents were NOT edited; the
  corrections list in section 3 is the
  deliverable.
