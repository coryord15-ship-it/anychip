# All-format battery — session log

Plan of record: FORMAT-ROSTER.md, GRID-RULES.md, QUEUE.md in this
folder. Validity procedure: VALIDITY.md. Every number below carries
its boundary: gfx1201 (RX 9070 XT) unless stated, ROCm 7.2.4, torch
2.11.0+rocm7.2 (`~/torch211-venv`), perflevel pinned high where a
number is a rate. Raw records on the PC in `~/battery-out/`
(s1_*.json). Verdict shape: (1) what's better, (2) scope,
(3) mechanism only as deep as those need.

---

## Session 1 — Jan 1, 2027 (~12:14–1:00 PM ET)

Cory's word given ~12:14 PM ET; WHY gate satisfied. Scope: Layer 0
complete, Layer 1 census for the subset-first set, the #67 exposure
census, the Infinity Cache cliff sweep, the data-dependent timing
leg, Grok's five verification items (folded into Layer 1), and the
freed zero-blocked items that share setup (C6 quick checks, the C2
vehicle smoke). Grok's battery_scheduler.py was NOT used (PR
unmerged, Cory's to merge); hand-run in the established ls-submit
pattern, results in `~/battery-out/*.json` for later ingestion.

### Layer 0 — exact reference: the FP64 anchor is SOUND

- Grade-the-grader (s1_grade_grader.json): the double-double (Dekker
  two-product/two-sum) reference reproduces integer-exact sums with
  error exactly 0.0. FP64 GPU GEMM vs the DD reference, M=N=64,
  K=65,536: max abs error 1.59e-11 on results up to ~1.0e3, RMS
  relative error 7.8e-13, rerun bitwise identical. Adversarial
  cancellation (terms cancel 5.4e9:1): the anchor's error is
  2.7e-16 relative to Σ|terms| — it scales with the TERMS, not the
  result (~1.2 ulp of term scale). K-split spread (8×8,192) 1.78e-11,
  the same size as the anchor's own error. Headroom under the finest
  grade the anchor certifies (rel-L2 1e-4): ~1.3e8×.
- Verdict: (1) the FP64 anchor is the better reference for every
  Layer 2 grade; (2) scope: GEMM-shaped reductions to K=65,536 at
  this error scale; (3) mechanism: plain FP64 accumulation error at
  these shapes is a term-scale quantity — grades must state their
  error basis (per-term vs per-result) when cancellation is in play.

### Layer 0 — measurement-validity gate → VALIDITY.md (new)

- The pin works: the job user has non-interactive sudo;
  `rocm-smi --setperflevel high` pins and `auto` restores, verified
  both ways. Every timed run this session ran pinned and logged
  sclk/mclk/power/temp.
- Timer discipline, measured: host perf_counter granularity
  ~80–90 ns; CUDA-event elapsed times sit on a ~0.1 µs lattice BUT
  an empty event pair floors at ~5.2 µs — sub-5 µs work is timed by
  repetition loops only, never single event pairs.
- The reservoir-sanity rule is written into VALIDITY.md §2 (the
  #1655 lesson: finiteness scan + dominance check on every pooled
  input; top-share travels with every pooled number).
- Sentinel discipline (S1–S9) and substrate-expiry rules are in
  VALIDITY.md §§3–4. **Power addendum (from this session's timing
  leg, below): census POWER numbers measured on zeros understate
  real-data power by ~40%; power legs use non-degenerate data.**

### Layer 1 — census, torch lane (pinned high, 4096³ GEMM unless noted)

Raw record: s1_census_torch.json.

| format | path | rate / note |
|---|---|---|
| FP64 | native | 0.650 TF — **ratio to FP32 = 0.0511** (the roster's TO-MEASURE, settled) |
| FP32 | native | 12.74 TF |
| TF32 | **no path** | allow_tf32 on/off is BITWISE identical in output, error (8.11e-7 vs FP64), and speed. The flag is accepted and ignored on gfx1201. Emulated class (FP32 route), now measured, not predicted. |
| FP16 | native | 100.8 TF |
| BF16 | native | 100.7 TF |
| FP8 E4M3 / E5M2 | native | 235.5 / 236.6 TF (boundary: pinned-high, 4096³; the campaign census cells read 210/203 at their shapes — different boundary, not a contradiction) |
| FP8 FNUZ pair | **converted cast, no matrix path** | dtypes exist; CPU and GPU cast lanes agree on all 12 probe values and follow FNUZ semantics (E4M3FNUZ: 300→NaN, 448→NaN, max 240; 2^-11→0; E5M2FNUZ cast table recorded in the JSON). `_scaled_mm` returns HIPBLAS_STATUS_NOT_SUPPORTED → **emulation track for compute**, cast faithful. |
| INT8 | native | torch._int_mm 235.9 TOPS |
| INT32 / INT64 / INT16 / UINT8 | shader class | torch matmul NOT implemented ("addmm_cuda not implemented") — no torch GEMM; native shader (HIP) is the path, as the roster predicted |
| FP6 pair / FP4 pair / MX / NVFP4 | **emulated** | no torch dtypes, no torchao on the box — confirmed; faithfulness-first grading via the reference implementations |

Memory spot checks (same record): D2D copy 256 MB 579.7 GB/s;
H2D pinned 28.7 GB/s; 256 MB device alloc clean.

### Layer 1 — hidden-instruction exposure census (#67, standing method)

Raw records: s1_exposure.json, s1_exposure_calls.json. Method:
Tier-1 device-pass `__has_builtin` enumeration with a control pair
in every sweep (known-YES `iu4`, known-NO nonsense name — both read
correctly); Tier-2 call probes + disassembly. 41 names probed,
**21 present**:

- WMMA (all `_w32_gfx12`): f32-acc and f16-acc × f16/bf16 inputs at
  the 16x16x16 spelling — present. **FP8 WMMA's real spelling is
  also 16x16x16**: `v_wmma_f32_16x16x16_fp8_fp8` issues a K=16 op
  (rocWMMA's wmma_impl.hpp instantiates exactly this name with
  <2×i32> fragments; constant-fill max = 16.0 exactly). The x32-named
  fp8 spellings are ABSENT — an earlier "fp8 WMMA not exposed" style
  conclusion would have been a naming artifact; the census names the
  working spelling. iu8 WMMA: 16x16x16 present, x32 absent. iu4:
  16x16x32 present, x64 absent. TF32 WMMA absent. All MFMA absent
  (CDNA-only, as expected).
- Library column nuance: FP8 WMMA **is** instantiated in rocWMMA
  (silicon ✓ / compiler ✓ / library ✓), unlike INT4 WMMA and
  SWMMAC, which remain raw-builtin only.
- Packed dot: udot4/udot8/sudot4/sudot8/fdot2 present; the plain
  sdot4/sdot8 NAMES are absent (the sudot spellings are the real
  ones); `v_dot4_u32_u8` confirmed in device assembly.
- Conversions: cvt_pk_fp8/bf8, cvt_sr_fp8/bf8, cvt_f32_fp8/bf8 all
  present with real instructions (v_cvt_pk_fp8_f32, v_cvt_sr_fp8_f32
  in disassembly); cvt_pk_*_f16 absent; cvt_scale_* absent (gfx950
  family).
- Incident (recorded, method lesson): the first enumeration read
  hipcc -E's STDOUT instead of its -o file and returned 0/41
  false-absent; the control pair caught it on the redo. Same species
  as WHY session 1's host-pass artifact — the control-pair rule is
  now the standing guard for every exposure sweep.

### Layer 1 — Infinity Cache cliff sweep (s1_cliff.json)

D2D copy bandwidth vs per-tensor size: 212 GB/s at 1 MB climbing to
**1,340 GB/s at 32 MB**, then ONE step down to ~521 GB/s at 40 MB,
flat ~515–536 GB/s through 512 MB. The cliff sits exactly at
32 MB per buffer = **64 MB combined src+dst footprint = the
Infinity Cache capacity**. Verdict: (1) workloads whose hot pair
fits 64 MB combined run ~2.6× the DRAM copy rate; (2) scope:
device-to-device copies, this card/driver; (3) mechanism: cache
residency boundary, single-step — no gradual falloff to model.

### Layer 1 — data-dependent timing leg (s1_timing.json)

BF16 GEMM at 8192³, zeros / randn / heavy-tail synthetic:
81.9 / 83.6 / 82.0 TF — **throughput is data-independent** (~2–3%,
noise). Power at the same speed and near-identical clocks:
**BF16 zeros 155 W vs randn 259 W; FP8 zeros 208 W vs randn
372 W**. Verdict: (1) synthetic-data timings transfer to real
weights; synthetic-data POWER does not — a zeros-filled power
reading understates real-weight power by ~40%; (2) scope: GEMM
throughput/power on this card at these shapes; the heavy-tail arm
is a labelled synthetic (sign-preserving cubic of randn), no
checkpoint tensor was swept; (3) mechanism: data values drive
switching power, not issue rate. Caveat: one rocm-smi power sample
per arm (arms ~1 s); the effect size dwarfs plausible sample noise
but the sampling is thin — power legs in later layers take denser
samples.

### Freed zero-blocked items reached this session

- **C6 #1917 — DONE.** rocprofv3 ships with the box's ROCm 7.2.4
  (/usr/bin/rocprofv3 + rocprofiler-sdk libraries). The profiler
  lane exists; no install needed.
- **C6 #1795 — DONE (built).** Static llama.cpp from the house tree.
  Two premise corrections, both recorded in the C6 manifest:
  the source root is ~/wave4-llama/src (the staged path was one
  level up), and GGML_STATIC=ON alone still builds ggml-base shared
  and fails the static-CRT link — the proven recipe adds
  BUILD_SHARED_LIBS=OFF (92 s build). Scope: llama-cli (24.7 MB)
  links NO project libraries (ldd shows only libc/libstdc++/libm).
- **C2 vehicle — smoke PASS** (the shared-setup leg for the FP8
  cells): substitution, layer/expert selectors, ActQuantizer modes
  incl. the #260 rounding switch, NaN counting per W36, SessionPool
  — all hold on the battery stack. Items 238/260's end-task legs
  stay QUEUED for the FP8 cells themselves.
- **#1766 MIGraphX — QUEUED** (see the lift note below).
- Not reached (stay QUEUED, in the build-out's order): C1 legs +
  the native-FP8-shader grading leg, C4/C3/C5 legs, C7 fix +
  guarded retest, C6 source builds, C8 FP8-GGUF integration, the
  5700-emulated population, power legs, Windows-boot legs.

### MIGraphX lift (Cory, Jan 1, 2027, ~12:41 PM ET)

"lets run all the mi stuff too" — the testing half of the Dec 31
settlement is lifted; the no-upstream-submission half STANDS.
Presence verified on the box: libmigraphx_c.so.3.0.70204,
migraphx-driver, headers, system-python migraphx 2.15.0.dev (the
torch211 venv does NOT import it — noted for the legs). Ledger
#1766 flipped NOT-RUNNABLE → QUEUED via build_ledger.py with the
run path written into its line. BLOCKED-AUDIT.md addendum and the
suite QUEUE.md note corrected. Ledger end state after this session:
**DONE 1801 · ANSWERED 4 · QUEUED 195 · NOT-RUNNABLE 0 · BLOCKED 0**
(the 1799/197 state the lift produced, plus #1917 and #1795
completed above).

### Session incidents (all disclosed; no verdict rests on a void arm)

1. The first cliff+timing job was KILLED by the agent's 600 s stall
   watchdog: a silent recursive glob in the timing section produced
   no output for 600 s. The cliff half had completed and stands; the
   timing half was rerun fixed (no recursive glob, GPU-side data
   fills, heartbeats inside the loop). The killed job left
   perflevel pinned high; the rerun unpinned first and restored
   auto at the end.
2. Exposure tier-1 first pass read the wrong stream (0/41
   false-absent) — caught by the control pair, redone (above).
3. The verification rig's first build failure was hidden behind
   head-truncated warnings; full-log capture showed a genuine
   compile error in the rig's first draft — fixed before any result
   was taken from it.
4. C6 #1795's first attempt failed on the nested tree root and the
   GGML_STATIC-only link (above) — corrected recipe built clean.
5. The packed-dot repo push first failed on an sshCommand override
   that clobbered the repo's configured route; pushed with the
   repo's own config (verification §4).

---

## Verification section — Grok's five challenges to the WHY substrate numbers

For relay to Cory/Grok. Rig basis: WHY rigs were dependent chains
(accumulator feeds the next op's A operand), 960 waves × 20,000
iterations, register-resident. This session's verification rig
(PC `~/battery-out/verify/verify_rig.cpp`, 36 arms; records
s1_verify_rig.json, s1_verify_ab.json, s1_verify_clock.json) reuses
the same chain design, and the ORIGINAL WHY binaries were re-run
side-by-side (A/B) in the same jobs. Clock discipline: all
verification numbers below were taken pinned-high; sysfs sampling
during the runs reads sclk 2,200 MHz flat (median = p10 = p90 over
1,462 samples during a burn and during the rigs).

### Two root discoveries (they reorganize items 1, 3, and 5)

**A. The WHY sessions' dense-integer TOPS conversions carried a 2×
MAC-count error.** The session-1 int4 rig printed 16,384 MACs for
the K=32 IU4 WMMA (correct: 8,192) and the iu8 figure used
8,192×2 for a K=16 op (correct: 8,192). The Gops/s underneath were
sound. Corrected session values at the sessions' own Gops/s:
**IU4 dense = 185.2 TOPS (logged: 370.4); IU8 dense = 93.1 TOPS
(logged: 186.1)**. The sparse rigs' conversions and the dense-f16
conversion were correct. This error also fed the repo substrate
field and FORMAT-ROSTER §4 — corrections are filed with this log
(WHY-PHASE-LOG correction entry; roster note).

**B. Every WHY substrate Gops/s reading is uniformly ~1.67× below
what the identical original binaries produce today.** A/B in one
job: original swmma_main, dense_f16x16, and int4_v1 vs this rig
agree within ~4% of each other; ratios vs the logged session
values: sparse f16 1.69×, iu8 sparse 1.69×, iu4 sparse 1.62×,
iu4-64 1.73×, fp8 sparse 1.70×, dense f16 1.64×, dense iu4 1.64×,
dense iu8 1.65×. The WHY sessions carried NO clock stamps, so the
mechanism of the depression is NOT retroactively provable — the
absence of stamps is itself the finding, and is exactly what
VALIDITY.md now prevents. Today's stamped condition: pinned-high
holds sclk at 2,200 MHz flat on this stack (pinning does not force
max boost; the sustained-GEMM timing job reached 2,510–2,570 MHz).
Open WHY-OWED for the battery's later layers: the WHY-era clock
state question.

### Item 1 — integer sparse "cap": the premise dissolves

Grok's ratios (IU4 sparse/dense 1.12×, IU8 1.14×) divide correct
sparse TOPS by the 2×-inflated dense TOPS from discovery A.
Corrected session ratios: IU8 sparse/dense = 2.27×, IU4 = 1.28×.
Today, matched rig, 2,200 MHz: issue-rate ratios sparse/dense —
iu8 1.22×, iu4 1.29×, f16 1.01× — at 2× the K span, i.e.
effective-TOPS ratios 2.44× / 1.29× / 2.02×. **There is no
integer-specific sparse cap.** What does cap the integer matrix
path (both dense and sparse): all int ops plateau at ~19–28 Gops/s
in a dependent chain regardless of ILP (×2/×4) or waves
(960→3,072) — the matrix pipe's dependent-op turnaround.
Index-operand isolation (sparse iu8): constant index 22.84 Gops/s
vs accumulator-feedback 20.03 vs independent-ALU-advanced 20.97 —
a data-dependent index costs ~8–12% (iu4 feedback −15%): a small
tax from the extra chain op, not the cap. Verdict: (1) sparse int
is the better path wherever sparsity is real — it beats dense at
every dtype measured; (2) scope: register-resident dependent
chains, gfx1201, ROCm 7.2.4, 2,200 MHz pinned-high; (3) mechanism:
the "cap" was an artefact of the dense-side MAC error compounded
by the unstamped session condition (discovery B).

### Item 2 — dense F16 arm identified; F16-accumulate measured

The 49.9 TOPS arm used `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12`
— **F32 accumulate** (rig source: why2_swmma_fetch2.py). The
F16-accumulate spelling (`__builtin_amdgcn_wmma_f16_16x16x16_f16_w32_gfx12`)
measured today in the same rig: **81.8 TOPS (960 waves, ILP 1) vs
F32-acc 83.2**; at (3,072, ILP 4): F16-acc 105.4 vs F32-acc 102.4 —
the accumulate flavor is NOT the gap. The 49.9 figure itself does
not reproduce: the identical original binary reads 81.7–82.4 TOPS
today (discovery B). Against AMD's 195 TFLOPS spec: both flavors
are dependent-chain bounds; the fed-GEMM comparator (hipBLASLt FP16
at 4096³, this session's census) is 100.8 TF — the same band. The
spec peak is not reachable by this access pattern on either
accumulate flavor.

### Item 3 — occupancy check on dense INT4/INT8: the probe is not the limit

Full-occupancy + ILP variants today, correct MACs: IU4
309.7 (960,1) → 354.5 (3,072,1) → **374.0 TOPS (3,072,4)**; IU8
153.6 → 175.6 → **186.1 TOPS**. Occupancy and ILP buy a real but
small +21% each — fully occupied with 4 independent chains, both
land at ~48% of Grok's cited AMD peaks (779 / 389 TOPS) at
2,200 MHz stamped. (Caution: today's IU8 (3,072,4) figure of
186.1 TOPS is numerically identical to the WHY log's "186.1" by
coincidence — different quantities: 22.72 Gops/s × correct 8,192
vs their 11.36 Gops/s × wrong 16,384.) Verdict: (1) the
dependent-chain issue bound, not waves-in-flight, is the limit;
(2) scope: register-resident chains on gfx1201 as above; clock
-scaling to a 2.9 GHz boost would imply ~63% of peak — labelled
inference, not measured; (3) mechanism: per-CU matrix-pipe
dependent-op turnaround.

### Item 4 — packed-dot evidence: raw records EXIST; committed

Found at ~/workspace/anychip-probes/results-packeddot.json (+
results-census.json), job 20261226-090558-anychip-packed-dot-v2,
Dec 26, 2026, Vulkan lane on the Windows AMD driver stack, batched
dot 1024×4096×8, three devices. Both figures appear verbatim in
the raw JSON (int8_sdot 182.7, v2_fp4_e1m2 173.9 Gelem/s on the
9070 XT). Committed to the anychip repo main as
campaigns/packed-dot/{EVIDENCE.md (boundary fields), RESULTS-
packeddot.md, results-packeddot.json, results-census.json},
commit ac5696f, pushed; repo tests 38 passed. No re-measurement
was needed — each number took the records path. (A stray duplicate
JSON elsewhere in the workspace has a different hash; the
anychip-probes copy is canonical — it sits beside the results doc
that names it.)

### Item 5 — FP8 sparse 192.8: CORRECTED

Traced to WHY-PHASE-LOG.md (W-sparse session): the t_fp8s arm,
`__builtin_amdgcn_swmmac_f32_16x16x32_fp8_fp8_w32`, dependent-chain
issue-rate rig, effective-TOPS basis (full K=32 span). Its
conversion math was CORRECT — but the session's 11.77 Gops/s does
not reproduce. Today the ORIGINAL binary reads 20.0–20.3 Gops/s →
**327.4–333.1 effective TOPS**, and this session's rig reads
20.27–20.78 → **332–340 effective TOPS** (2,200 MHz pinned-high).
The other three pairings, measured today for the first time:
fp8_bf8 341.2, bf8_fp8 337.1, bf8_bf8 338.3 eff TOPS — fp8_fp8 is
mid-pack, not special. 192.8 stands only as that session's
unstamped reading and is superseded as a substrate figure.

---

## What remains for session 2+

- Layer 0/1 tails: the odd-split and block-scale reference builds;
  the integer reference; census rows for the long-tail formats
  (pos/log/takum share the accuracy-only session in Layer 2 per the
  suite plan); per-format transpose/LD ladders beyond spot checks;
  mixed fp8/bf8 WMMA pairings at the 16x16x16 naming (exposure
  refinement).
- Layer 2 (conversion faithfulness) opens on the subset set.
- Freed-item order continues: C2 end-task legs → C1 legs +
  native-FP8-shader grading → C4/C3/C5 → C7 fix → C6 source builds
  → C8 integration → 5700-emulated population → power legs →
  Windows-boot legs → #1766's MIGraphX legs in the LANE family's
  turn (testing only; no upstream submission).
- WHY-OWED (new): the WHY-era substrate clock-state question
  (discovery B) — mechanism open by the (better/scope/mechanism)
  rule; the better path and scope are established.
- Corrections flowing from this session: WHY-PHASE-LOG correction
  entry (appended, originals untouched); FORMAT-ROSTER §4 IU4
  substrate figure; the anychip repo's gfx1201 substrate field
  carries the same 370.4 figure and needs the same correction —
  flagged for Joe/Cory (repo edit not made by this session beyond
  item 4's evidence commit).

---

## Settlement session — Jan 1, 2027 (~12:56–1:05 PM ET)

Purpose: settle the counting basis behind the substrate numbers
after Grok's follow-up (relayed by Cory, ~12:54 PM ET) found basis
inconsistencies in the session-1 verification answers. His
arithmetic was right on every point; each point was settled
empirically, on the card, at stamped clocks. Rig: settlement rig
(PC `~/battery-out/settle/settle_rig.cpp`) — the session-1 verify
rig's op structs and chain kernel byte-identical, extended with an
ILP=8 rung, 3,072-block rungs for the sparse arms, and
single-feedback control arms. Raw records: PC
`~/battery-out/settle/settle_rig.json` (canonical run),
`settle_rig` attribution rerun (all 51 arms reproduced within
~2.5%), `fp16_gemm_clock.json`. Boundary for every number in this
section unless stated otherwise: gfx1201 (RX 9070 XT, PCI
0000:03:00.0), ROCm 7.2.4 (HIP 7.2.53211, clang 22.0.0git roc-7.2.4),
kernel 7.0.0-56-generic, perflevel pinned high, **sclk stamped
from the 9070's own hwmon (card1/hwmon7): median 2,516 MHz over
the rig loop (n=127 @ 10 ms; p90 2,530, max 2,541) and median
2,523 MHz during the sustained GEMM loops**.

### The single counting basis (settled, binding on all restatements)

TOPS = instructions/s × MACs_per_instruction × 2, where
MACs_per_instruction is the tile's **dense-equivalent span**:
wmma iu4 16x16x32 → 8,192 MACs (16,384 ops); wmma iu8 16x16x16 →
4,096 (8,192 ops); wmma f16 16x16x16 (either accumulator) → 4,096
(8,192 ops); swmmac 16x16x32 (iu8/iu4/f16/fp8/bf8) → 8,192
dense-equivalent MACs (16,384 effective ops; kept-only is half);
swmmac iu4 16x16x64 → 16,384 (32,768 effective ops). Gops/s =
aggregate instructions/s across all waves. Sparse figures are
effective (full-span) unless marked kept. Every ratio below is
computed from same-basis, same-config, same-clock pairs. Rig
source audit: the WHY int4 rig printed 16,384 MACs for iu4 and
8,192 MACs (then ×2) for iu8 — both exactly 2× the correct counts;
the WHY swmmac rig's effective counts (8,192 / 16,384) and the
dense-f16 count (4,096) were correct; **the session-1 verify rig
used the correct counts throughout (MACS 8,192/4,096 read directly
from verify_rig.cpp), so session 1's occupancy figures (IU4
374.0 / IU8 186.1) were already on the corrected basis.**

### Clock-stamp correction (session-1 stamps were the wrong device)

Session 1's clock sampling read
`/sys/class/drm/card3/device/hwmon/hwmon9/freq1_input`. The
attribution job in this session mapped every card by PCI endpoint:
card1 = 0000:03:00.0 = RX 9070 XT (hwmon7), card2 = 0000:07:00.0
= RX 5700 XT (hwmon8), **card3 = 0000:7f:00.0 = the iGPU (hwmon9)**.
The "sclk 2,200 MHz flat" in s1_verify_clock.json and in this
log's session-1 text is the iGPU's clock (2,200 MHz is its maximum;
the global perflevel pin holds it there). The 9070 itself, sampled
on its own path during identical rig executions, runs at median
2,516 MHz. Session-1 arm VALUES are unaffected (they never depended
on the stamp); every clock-normalized figure is recomputed here.
VALIDITY.md carries the matching correction note. This also
retires the "pinning holds sclk at 2,200" reading: pinned high,
the 9070 boosts to ~2.52 GHz under these loads — the same band
session 1's GEMM job showed (2,510–2,570 MHz).

### Point 1 — counting basis of the occupancy rerun; the 2.0× vs 1.67× question

The occupancy figures (IU4 374.0, IU8 186.1 at 3,072 blocks, ILP 4)
were computed on the **corrected** basis (verify_rig.cpp source,
above). The apparent contradiction — 374.0/185.2 = 2.02× vs
discovery B's ~1.67× — dissolves when the two changes are separated:
at the matched config (960 blocks, 1 chain), today's IU4 is 309.7
vs the WHY session's rebased 185.2 = **1.67×** (the clock-condition
factor, discovery B); the config change (960,1) → (3,072,4) adds
**1.21×**; 1.67 × 1.21 = 2.02. IU8 identically: 153.6/93.1 = 1.65
× 186.1/153.6 = 1.21 → 2.00. No mixed basis anywhere; the relay
text had compared across two changes at once. WHY-era figures
restated on the single basis (sessions' own Gops/s, clock
UNSTAMPED): D_IU4 11.30 Gops/s → **185.2 TOPS**; D_IU8 11.36 →
**93.1 TOPS**; D_F16 (F32-acc) 6.1 → **49.9 TF**; S_F16 5.94 →
**97.3 eff**; S_IU8 12.91 → **211.5 eff**; S_IU4_32 14.42 →
**236.3 eff**; S_IU4_64 12.70 → **416.1 eff**; S_FP8_FP8 11.77 →
**192.8 eff**.

### Point 2 — dense rerun with independent accumulator chains; the sparse ratios

The verify/settlement chain kernel's ILP is exactly Grok's
prescription: ILP separate op objects, each with its own
accumulator and operand registers — independent chains, issued
round-robin. Settlement ladder (Gops/s, run 1; run 2 within ~2.5%):

| arm | (960,1) | (960,4) | (960,8) | (3072,1) | (3072,4) | (3072,8) |
|---|---|---|---|---|---|---|
| D_IU4 | 18.62 | 19.96 | 20.60 | 22.39 | 22.44 | 22.84 |
| D_IU8 | 19.85 | 20.46 | 20.77 | 22.04 | 22.46 | 22.81 |
| S_IU8 | 22.70 | 26.06 | 26.30 | 25.29 | 28.09 | 28.23 |
| S_IU4_32 | 24.60 | 27.79 | 27.78 | 26.57 | 29.56 | 29.91 |
| S_IU4_64 | 23.19 | 25.91 | 25.93 | — | 27.63 | — |

**Independent chains do not close the gap**: ILP 1→8 buys IU4
+10.6% and IU8 +4.6% at 960 blocks, +2.0% / +3.5% at 3,072. The
settlement therefore added a control the original rigs lacked:
**single-feedback dense arms** (FB1 — identical to D_IU4/D_IU8
except the second accumulator-feedback add, `b[1] += (c[7]&1)`, is
dropped; the sparse arms and dense F16 carry only one feedback
add). FB1 at 960 blocks: IU4 25.52 (ILP1) / 27.01 (ILP4) Gops/s;
IU8 25.19 / 26.33 — **removing the second feedback add lifts the
dense integer arms' issue rate by 27–37%** (the add consumes
21–27% of the single-feedback rate), and with it removed, dense
integer issues at the sparse arms' rate. Effective
sparse/dense ratios (span factor × Gops ratio), standard rigs:
IU8 2.29–2.55×, IU4_32 1.31–1.39×, IU4_64 2.46–2.60×, F16
1.95–1.97×. **Feedback-matched (FB1) ratios: IU8 1.80× (ILP1) /
1.98× (ILP4); IU4_32 0.96× / 1.03×; IU4_64 1.82× / 1.92×** — every
one at or under its span ceiling (2.0× for the span-doubling
pairings, 1.0× at equal span). Verdict: (1) the better reading is
that sparse and dense issue at the same rate on this rig family;
the sparse advantage is exactly the 2:4 span factor — **the 2:4
ceiling holds, and there is no integer sparse cap**; (2) scope:
register-resident chain rigs, gfx1201, this toolchain and clock
stamp; the WHY-era IU8 ratio of 2.27× is the same artefact at the
WHY condition (span 2 × issue ratio 1.14 from the two-feedback
dense arm); (3) mechanism: each dense-integer step serializes
wmma → two VALU feedback adds → next wmma's operands; the sparse
and F16 steps serialize only one. The depression is a rig
construction property, not a silicon dense-integer deficit, and
not a chain-count deficit.

**The "IU4 1.28×" figure, settled explicitly:** it paired the WHY
**K=32** sparse arm (236.3 eff) with corrected dense IU4 (185.2):
236.3/185.2 = 1.28. Grok's 2.25× pairs the **K=64** arm
(416.1/185.2). Both are correct on the single basis; session 1's
text did not name the arm, so the figure is withdrawn as
unlabelled and replaced by the two labelled pairings (K=32: 1.28×
then, 1.31–1.39× today; K=64: 2.25× then, 2.46–2.60× today —
standard rigs; feedback-matched values above).

### Point 3 — FP16 percentages and shapes

The "54%" was **105.4 / 195** — the (3,072 blocks, ILP 4)
F16-accumulate arm against the UNSCALED 195 TFLOPS peak. Grok's
43% is **83.2 / 195** — the (960, 1) F32-accumulate arm, also
unscaled. Both arithmetics are right about different arms; neither
was clock-normalized. Settlement restatement (settlement run,
(960,1) F32-acc 86.6 / F16-acc 82.7 TF; (3,072,4) F32-acc 108.5 /
F16-acc 104.5 TF — session 1's arms reproduced within ~6%):
against the unscaled 195: 44.4% / 42.4% at (960,1), 55.6% / 53.6%
at (3,072,4); against the clock-scaled peak (point 4): 52.4% /
50.1% and 65.7% / 63.3%. The 100.8 TF figure was the session-1
census's torch-lane FP16 GEMM at **4096³**. Grok's card's 35.99 TF
at 2048³ is the repo's own fp16 cell: "Grid protocol (2048^3, TT,
stock pick): 35.99 TF" (discovery job04, Dec 12, 2026) — a
TT-orientation stock-pick figure, not the FP16 rate. Measured
today (torch lane, pinned, randn, event-timed loop, sclk ~2,523
during loops): **2048³ NN 110.64 TF, NT 111.71, TN 108.46, TT
38.25** — the TT arm lands in the cell's band (35.99, Dec) and the
NN arm in the band of the same cell's own torch-gate note
(104.2 TF). **4096³ NN measures 135.41 TF** (200-iter confirm run;
135.61 in the first run) — the session-1 census's 100.84 TF
(1.363 ms/GEMM) does **not** reproduce under this method
(1.015 ms/GEMM); BF16 shows the same gap (132.46 vs census
100.70), so the difference is method/condition-level, not
dtype-specific. The census record stores only ms + tflops (no
warmup/iteration/data detail), so the gap is not retroactively
adjudicable: the census FP16/BF16 4096³ cells are flagged here for
the Layer-1 tail recheck and are NOT silently overwritten.

### Point 4 — clock-normalized % of peak (stamps corrected)

Peaks as cited (AMD, at 2,970 MHz boost): FP16 195 TF, IU8 389
TOPS, IU4 779 TOPS. This session's stamped condition is sclk
median **2,516 MHz** (not 2,200 — see the stamp correction above),
so the scale is 2516/2970 = **0.847** and the clock-scaled peaks
are **FP16 165.2 TF, IU8 329.5 TOPS, IU4 659.9 TOPS** (sparse
ceilings 2× those). Headline percentages at the stamped clock:
D_IU4 best (3,072,8) 374.2 → **56.7%**; (960,1) 305.1 → 46.2%.
D_IU8 best (3,072,8) 186.9 → **56.7%**; (960,1) 162.7 → 49.4%.
D_F16 (3,072,4) F32-acc 108.5 → 65.7%, F16-acc 104.5 → 63.3%.
S_FP8 pairings at (960,1) 336.6–345.2 eff → 50.9–52.3% of the
clock-scaled sparse ceiling (660.8); at ILP 4, 380.6–382.6 →
57.6–57.9%. S_IU8 best 462.6 → 70.2% of its sparse ceiling;
S_IU4_64 best 905.4 → 68.6% (ceiling 1,319.8); S_IU4_32 best
490.1 → 74.3% of the (same-span) IU4 dense scaled peak; S_F16
best 213.7 → 64.7% of its sparse ceiling. FP16 GEMM: 2048³ NN
110.64 → 67.0% of the clock-scaled peak; 4096³ NN 135.41 →
81.7% (GEMM-loop stamp 2,523 MHz, scale 0.849, scaled peak
165.7 — percentages use each record's own stamp).

### FP8 sparse, four pairings (re-based check + settlement values)

The session-1 range (327–341 eff TOPS) was already on the settled
basis (swmmac MACS 8,192 dense-equivalent, read from
verify_rig.cpp); no re-basing was needed. Settlement run (960
blocks): ILP 1 — fp8_fp8 **336.6**, fp8_bf8 **339.3**, bf8_fp8
**337.4**, bf8_bf8 **345.2** eff TOPS; ILP 4 — **382.6 / 380.6 /
381.5 / 381.8**. The WHY-era 192.8 remains superseded (its
11.77 Gops/s does not reproduce; the arm reads 20.5–20.8 Gops/s
in both battery rigs).

### Settlement incidents (disclosed)

1. This session's first rig job keyed its sclk sampler by the
   first PCI address in each sysfs realpath (a root port), so the
   9070's series was mislabelled in that job's JSON. Caught because
   the rig's own DEVICE line (0000:03:00.0) matched none of the
   keys; the attribution job re-ran the identical binary with
   endpoint-keyed sampling (the mapping above) and is the stamp of
   record. No arm values were affected; both runs' arms agree
   within ~2.5%.
2. Session 1's clock stamps sampled the iGPU (above). The
   correction propagates to: s1_verify_clock.json's stamp,
   BATTERY-LOG session-1 text ("2,200 MHz flat"), the gfx1201
   profile's prepared correction wording (which quotes 2,200 —
   superseded by the settlement entries file), and VALIDITY.md's
   sampling procedure (correction note appended there).
3. The 2048³ GEMM arms' timed loops (~8–22 ms) are shorter than
   the 10 ms sampling interval can resolve per-arm; their clock
   stamp is the sustained-load plateau measured on the long loops
   in the same job (median 2,523 MHz), labelled as such.
4. The session-1 census FP16/BF16 4096³ figures do not reproduce
   under the settlement's stated GEMM method (point 3) — flagged,
   not overwritten.

## Settlement follow-up — Jan 1, 2027 (~1:15–1:17 PM ET)

Purpose: Grok's three follow-ups to the settlement (relayed by
Cory, ~1:11 PM ET): (1) restate the dense IU4/IU8 percentages on
the feedback-matched (FB1) rig; (2) test whether the F16 WMMA rig
can reach library-level issue when LDS-fed, and label rig rows
"rig-measured" everywhere; (3) ledger the 2048³ FP16 TT/NN cliff.
Rigs: PC `~/battery-out/followup/followup_rig.cpp` (chain kernel
and dense/FB1 op structs byte-identical to the verify/settle
rigs; FB1 = the settle rig's OpDIU4FB1/OpDIU8FB1, verified
against source) and `followup_rig2.cpp` (same arms behind a
~2.65 s sustained warmup). Raw records: PC
`~/battery-out/followup_rig.json` (run 1),
`~/battery-out/followup_rig2.json` (run 2, canonical for the FB1
figures). Jobs: 20270101-131506-followup-rig,
20270101-131641-followup-rig2, plus two small recon jobs.
Boundary unless stated otherwise: gfx1201 (RX 9070 XT, PCI
0000:03:00.0 — the rig's own DEVICE line confirms attribution),
ROCm 7.2.4 (HIP 7.2.53211, clang 22.0.0git roc-7.2.4), kernel
7.0.0-56-generic, perflevel pinned high. Run 1 sclk stamp:
median 2,514 MHz (card1/hwmon7). Run 2 sclk stamp: median
**2,535 MHz** (n=250 @ 10 ms, second-half median 2,536) — the
point-1 percentages use run 2's own stamp: scale 2535/2970 =
0.8535, clock-scaled peaks **IU4 664.9 TOPS, IU8 332.0 TOPS**.

**Labeling convention (point 2b, applies retroactively):** every
figure in this log sourced from the register-resident chain rigs
(the WHY substrate rigs and the verify / settle / follow-up rigs)
is **rig-measured**: an issue rate of that rig construction on
this card, not a library figure and not a silicon ceiling. The
repo's gfx1201 substrate entries and the roster's substrate rows
now carry the same label.

### Point 1 — FB1 (feedback-matched) dense percentages

FB1 arms at the occupancy sweep's winning configs, run 2
(warmed; Gops/s → TOPS on the settled basis):

| arm | (960,1) | (3072,4) | (3072,8) | % of scaled peak (best) |
|---|---|---|---|---|
| FB1_IU4 | 25.15 / 25.41 (anchors A/B) | 28.83 → 472.3 | **29.45 → 482.5** | **72.6%** of 664.9 |
| FB1_IU8 | 25.21 / 25.50 (anchors A/B) | 28.96 → 237.3 | **29.34 → 240.3** | **72.4%** of 332.0 |

The (960,1) anchors reproduce the settlement's FB1 controls
(25.52 / 25.19 Gops/s at stamp 2,516) within 1.5%. Same-run
two-feedback controls at (3072,8): IU4 376.6, IU8 188.7 TOPS
(settlement: 374.2 / 186.9 — agreement within 1.0%), so the
FB1 lift at the best config is +28.1% (IU4) / +27.3% (IU8),
consistent with the settlement's 27–37% band. Verdict:
(1) better — the feedback-matched dense figures are **IU4
482.5 TOPS = 72.6% and IU8 240.3 TOPS = 72.4% of the
clock-scaled peaks**, replacing the two-add rig's 56.7% as the
headline percentages; Grok's expected 72–78% band is met at its
low end. (2) scope — rig-measured, FB1 chain-rig construction,
gfx1201, stamped 2,535 MHz this run; the percentages are
properties of the matched rig pair, still not a silicon
ceiling (point 2). (3) mechanism — the second
accumulator-feedback add serializes every dense-integer step
(wmma → two VALU adds → next operands); dropping it lifts
issue ~27–28% at the best config, the same effect the
settlement measured at (960,1).

### Point 2 — LDS-fed F16 rig attempt; the rig is not a ceiling probe

Construction: per-wave private LDS region (2,048 halves; the
runtime reports 32,768 B of LDS per block), both operand
fragments loaded from LDS every step at a data-dependent offset
(the offset advances by an accumulator-derived amount each
iteration, so the loads cannot be hoisted out of the loop),
F32-accumulate wmma, stamped 2,514 MHz (run 1; these arms ran
late in that binary, on warmed clocks). Arms (TF):

| arm | waves | ILP | reuse | TF |
|---|---|---|---|---|
| LDS_F16 | 960 | 4 | 1 | 46.9 |
| LDS_F16 | 3072 | 4 | 1 | 50.4 |
| LDS_F16 | 3072 | 8 | 1 | 93.5 |
| LDS_F16 | 6144 | 4 | 1 | 52.0 |
| LDS_F16_RU4 | 3072 | 4 | 4 | **102.3** |

The scaling signature is a latency-bound load loop, not an
issue-bound one: doubling chains at fixed waves nearly doubles
the rate (50.4 → 93.5), doubling waves at fixed chains does
almost nothing (50.4 → 52.0), and quadrupling register reuse
per loaded fragment doubles it again (50.4 → 102.3). Even the
best LDS arm (102.3 TF) sits below the register-resident rig's
own best (108.5 TF, settlement) and at 75.5% of the torch
lane's 4096³ NN library figure (135.41 TF, settlement point 3,
stamp 2,523). Verdict: (1) better — nothing in this rig family
reaches library-level issue; the attempt's best is 102.3 TF,
and the honest label for every rig row is **rig-measured**
(point 2b, applied in the repo profile and the roster).
(2) scope — this construction family on gfx1201: register
chains, and LDS-fed chains with anti-hoisting data-dependent
addressing. (3) mechanism — the residual gap is scheduling
structure, not feed bandwidth or wave count: a library kernel
uses affine addressing, double-buffered LDS and cross-tile
software pipelining, none of which this probe expresses; the
anti-hoisting addressing this probe needs serializes address
generation on accumulator output, and reuse (RU4) shows the
feed itself amortizes when the construction lets it. The wall
is the result: the chain rig measures its own construction's
issue rate, full stop.

### Point 3 — findings ledger: the 2048³ FP16 TT/NN cliff

Duplicate search first (the ledger's discipline). In-ledger
queries over all 16 entries: "FP16 TT 2048", "orientation
cliff", "35.99", "layout cliff" — no entry records this defect.
F-18669 covers the hipBLASLt picker class at other named
shapes (#34/#37/#41/#42); its recorded matches name only
#14828's tiny-batch cliff. Upstream searches (GitHub connector,
ROCm/rocm-libraries): "FP16 TT 2048 hipBLASLt slow pick
gfx1201" and "gfx1201 FP16 TT orientation slow pick" returned
picker-class issues on other architectures (#18069 gfx1153
batch-one throughput; #15034 gfx1151 BF16 TN small-tile pick) —
adjacent class, different cards, shapes and orientations; no
upstream issue records the gfx1201 2048³ FP16 TT case. The
defect is therefore ABSENT from the ledger and was added as
entry **F-18669-fp16tt2048** (kind comment,
decision comment_on_existing — if it is ever posted it belongs
in the #18669 thread, per the F-18669-46/-48 precedent;
status RECORDED — NOT POSTED; posting remains Cory's call),
with the duplicate-search queries and matches recorded in the
entry. FINDINGS-LEDGER.md updated to match.

### Follow-up incidents (disclosed)

1. Run 1's FB1 (960,1)/(960,4) anchors read 5–6.5% UNDER the
   settlement's while its two-add (3072,8) controls read
   1.1–1.3% OVER. Cause: run 1 timed the FB1 arms in the first
   ~15 ms of GPU activity in a fresh process, clocks still
   ramping; the controls ran last, on a warm card. Run 2 (2.65 s
   sustained warmup first, anchors repeated at the end)
   reproduces every settlement anchor within 1.5% and is the
   canonical run for point 1. Run 1's (3072,*) FB1 values agree
   with run 2 within 1.3% and its LDS arms ran late/warm, so
   the point-2 verdicts stand on run 1 as recorded.
2. The in-job ISA check failed twice on tooling (llvm-objdump
   is at /opt/rocm/llvm/bin, not /opt/rocm/bin; plain -d on the
   fat binary and on the relocatable object disassembles only
   the host side; offload-bundler target listing came back
   empty). No ds_load instruction count was obtained. The
   claim that the LDS loads execute in the loop rests on the
   runtime-reported 32,768 B LDS allocation and the
   latency-bound scaling signature above (a hoisted kernel
   would run at register-rig speed on identical accumulators;
   it runs 2–4× slower) — stated as performance evidence, not
   disassembly evidence.
3. Run 1's clock sampler collected few samples (n=18; the
   binary's GPU work is short) including one 0 MHz idle read;
   the median (2,514) is unaffected. Run 2 collected n=250.

---

## Session 2 — 2027-01-01 ~14:05–14:30 EST (Layers 0/1 tails, Layer 2 opens, census recheck, C1/C2 legs)

Raw records on the PC: ~/battery-out/s2_census_tails.json, s2_tails2.json,
s2_census_recheck.json, s2_layer2.json, s2_c1.json, s2_c1_spv.json,
s2_gguf_oracle.json. Jobs in anychip-suite/jobs/s2_*.py; references in
anychip-suite/refs/ (VM).

### Layer 0 — reference builds COMPLETE (VM, exact arithmetic)

refs/genref.py (parameterized Fraction-exact float: GenFloat with
specials modes ieee/fn/fnuz/sat; 13 formats), refs/blockref.py (E8M0
+ MX block-32 + NVFP4 block-16 quantizers), refs/intref.py (signed/
unsigned ints with saturate/wrap policies, exact RNE scale quantize,
ternary + binary under stated house rules), refs/selfcheck.py —
47 checks, 0 fails after the FNUZ correction below. Cross-checks:
genref decode == campaign fp8ref on all 256 codes (E4M3STD/E4M3FN/
E5M2) + encode agreement on an exact sweep; FP4 decode == house
fmtquant packed tables on all 16 codes, both FP4 formats; every
roster format's finite codes roundtrip exactly.

Definition corrections recorded during the build (in the files):
E2M1 specials = 'sat' (no specials at all; the house packed decoder
treats its top field numerically); E1M2 = bias 0 + 'sat' (scalar
simulator deviation noted: the packed reference has no Inf code, so
encode clamps where the scalar sim would Inf); FP6 pair (E3M2/E2M3)
follows the splits-ladder house convention (ieee specials, standard
bias).

**GGUF oracle LIVE.** The house llama.cpp static build (C6 #1795)
links: ggml_get_type_traits()->to_float dequantizes synthetic
blocks exactly — Q8_0 (d=0.5, qs −16..15 → −8.00…7.50 step 0.5)
and Q4_0 (d=0.25, nibbles → −2.00… step 0.25) both hand-check
exact. Type census through ggml_type_name: 44 types (0–43),
including 43 = f8_e4m3 (a GGUF FP8 type exists in the house tree —
C8's premise improves), 39 = mxfp4, 40 = nvfp4, tq1_0/tq2_0,
q1_0/q2_0. Any GGUF type's dequant is now gradeable against an
independent implementation. (First link attempt missed -fopenmp;
the GOMP symbols named the fix.)

**CPU anchors bound.** libquadmath __float128 computes (1/3 + 2/3
= 1.000…e+00 at 30 digits); sizeof(long double) = 16 with FP80
1/3 = 0xa.aaa…p-5 — the FP128/FP80 exact-reference bindings the
Layer 0 audit leg named are live on the box's gcc.

### Layer 1 — census tails

- **Mixed FP8 WMMA 16x16x16: PRESENT and EXECUTING.** Both mixed
  spellings (__builtin_amdgcn_wmma_f32_16x16x16_fp8_bf8_w32_gfx12
  and _bf8_fp8_) pass __has_builtin, compile as calls, and a
  constant-fill kernel returns exactly 16.0 in both directions
  (all-ones fragments, layout-invariant). Refines session 1: the
  x32 mixed spellings are absent; the K=16 mixed spellings are
  real — silicon ✓ / compiler ✓ / library-callable class with
  fp8_fp8. Exposure census (#67) updated accordingly.
- **Integer shader GEMM exists (HIP lane), naive-kernel class:**
  1024³ tiled-naive — INT32 993.5 GOPS, INT64 758.9, INT16→i32acc
  1080.1, UINT8→i32acc 783.6 (tops_v1 basis: instr/s × MACs × 2 =
  plain ops/s here). Torch has no GEMM for these types (session 1);
  the shader class is their only compute path. Stamp caveat:
  freq1_input sampling over the bursty run caught mostly idle
  reads (median 0, peak 2,537 MHz) — rates are existence/class
  evidence, not sustained figures.
- FNUZ _scaled_mm: still NOT_SUPPORTED (session 1) — unchanged.

### Item 5 — the 4096³ census discrepancy RESOLVED (cell-identity error)

Session-1 census FP16 100.84 / BF16 100.70 TF vs settlement NN
135.41 / 132.46. Recheck arms (all 4096³, clock windows stamped
from card1/hwmon7): census method verbatim (median of 7 single
event pairs, NT) reproduces 100.6 / 99.0 TF; the settlement loop
method NN reproduces 135.1 / 133.2; the SAME loop in NT reads
88.8 / 88.5; census method after a 3 s sustained burn 104.0 /
103.3 (~+3% — clock residency is a minor term); census reps=50
101.9 / 101.3.
**Better:** the sustained NN figures (FP16 135.1, BF16 133.2 TF,
stamped ~2.54 GHz) are the 4096³ rates of record; the census
figures were NT single-call figures — correct for that cell,
mislabeled by omission (the census record stored ms+tflops only,
no orientation/method).
**Scope:** 4096³, torch lane, ROCm 7.2.4 / torch 2.11.
**Mechanism:** orientation is the dominant term (NN 135 vs NT 89
sustained at 4096³, vs no orientation gap at 2048³ in the
settlement) — consistent with the Infinity Cache footprint
boundary (4096³ FP16 operands are 33.5 MB each; A+B+C ≈ 100 MB
exceeds the 64 MB IC; 2048³ operands are 8.4 MB). Secondary:
single-call NT (100.6) vs sustained-loop NT (88.8) diverge ~13% —
named WHY-OWED (NT loop/single divergence at the IC boundary),
not chased this session. The s1 census record is superseded for
these two cells by s2_census_recheck.json (method-stamped);
BATTERY-LOG session-1 census line stands as the NT cell's record.

### Layer 2 — storage opens (subset set, real weights)

Tensors: Qwen4 UD-Q4_K_M GGUF, blk.10.ffn_gate_exps (T1) and
blk.24.ffn_gate_exps (T2), 4,199,936 values each, dequantized
with the campaign reader. T1 stats reproduce the S0 record
exactly (mean −0.000017 vs −0.00002, std 0.02718 vs 0.0272,
range [−0.511, 0.610]) — anchor gate passed before grading.
Glimmer tensors: NOT graded — the Linux side holds only quantized
Glimmer GGUFs (Particle Q3_K_M etc.); the F16 master is not on
this filesystem. Named gap, rides the C2 staging question.

rel-L2 vs the fp64 original (T1 / T2):
FP16 0.0002/0.0002 · BF16 0.0017/0.0017 · E4M3FN 0.0294/0.0297 ·
E5M2 0.0527/0.0527 · E4M3FNUZ 0.0269/0.0269 · E5M2FNUZ 0.0527/
0.0527 · INT8 per-tensor 0.0510/0.0323 · INT8 per-1024-block
0.0100/0.0088.
Cross-check: T1 E4M3FN 0.0294 and E5M2 0.0527 reproduce the
campaign S0 grades EXACTLY (independent quantizer path — the
session-2 tables come from refs/, the campaign's from fp8ref).
Notes: E4M3FNUZ beats E4M3FN ~9% on real weights (the bias-8
grid sits denser in the weight range); FNUZ grades identical
under clamp vs NaN-out overflow rules (no weight values reach
the overflow region — the rules differ only in the specials
table); INT8 per-block beats every FP8 (scale granularity, as
the campaign's block-scaling results predict); per-tensor INT8's
T1→T2 swing (0.051→0.032) is the amax sensitivity per-tensor
scaling is known for. Full splits (zero-round share, in-window
vs out-of-window-low error shares) in s2_layer2.json.

### Specials — native lane vs definition (torch cast lane, untimed)

FP16, BF16, E4M3FN, E5M2 cast lanes are definition-exact on the
14-probe directed set (Inf/NaN handling, RNE ties at 65520 and
at the E5M2 240 midpoint, subnormal ties 2^-25 → 0 in FP16,
−0.0 sign preserved). E4M3FN over-range (≥65520) produces the
NaN code 0x7F on this lane (the lane-schism behavior; the
448 < x < 65520 boundary between clamp and NaN-out is unprobed —
named micro-item).
**FNUZ correction (the session's sharpest find):** on the torch
lane, BOTH FNUZ formats map over-range values and all specials
to code 0x80, and 0x80 READS BACK AS NaN (decisive probe: batch,
scalar, and f64-source paths agree; E5M2FNUZ finite over-range
clamps to 57344 up to its top midpoint 61440, then NaN-outs —
one rule, both formats: FN-style RNE with NaN-out past the top
midpoint, NaN code = 0x80, no Inf, single zero at 0x00). This
corrects two standing records: session 1's "inf -> 0x80 (=0.0)"
gloss (the code was right, the =0.0 reading was wrong — session
1's own float readbacks, NaN at those positions, agree with
session 2), and refs/genref.py's first-cut FNUZ decode (0x80 as
zero), fixed in genref + selfcheck (47 checks, 0 fails). Hazard
restated: any code that decodes FNUZ 0x80 as zero silently turns
NaNs into zeros — the W36 erasure pattern in a new lane.

### Bit-flip family (Layer 2 leg; T1 sample, 262,144 values)

Per-bit flip → dequantize → relative-change classes
(catastrophic >10×, large 2–10×, graceful ≤2×):
- Every float format has exactly ONE catastrophic bit: the
  exponent MSB (FP16 bit14, BF16 bit14, E4M3FN bit6, E5M2 bit6)
  — 99.99% catastrophic, median relative change 263× (E4M3FN)
  to 65,535× (FP16) to 3.4e38 (BF16). Nonfinite share 0.0 on
  this sample: flips land on other finite binades, not on
  Inf/NaN codes.
- Sign flips are bounded negations (median exactly ~2.0×) in
  all float formats — never catastrophic.
- Mantissa bits are graceful (≥98% ≤2×) except E4M3FN's top
  mantissa bit (bit3: 4.9% catastrophic, 18.3% large — the
  subnormal-adjacent values, where +0.5 significand is a huge
  relative jump).
- INT8 code bits are the worst per-value citizens: sign bit
  31.8% catastrophic + 62.4% large (median 6.0× — a sign flip
  moves the value 128 grid steps); bit6 16.1% catastrophic;
  only bit0 is graceful (98.7%).
- **The FP32 block scale is the highest-leverage word in the
  block:** one flip in the scale's exponent MSB (bit30) is
  catastrophic for 98.7% of the block's 1024 values at once
  (median 3.4e38); the scale's sign bit negates the whole block;
  its top mantissa bit rescales the block ~2×. On non-ECC
  GDDR6, a 4-byte scale word carries more blast radius than
  any single value's bits — per-format verdicts and full tables
  in s2_layer2.json.

### Freed items — C1 legs (Vulkan)

LUT reference harness ran on the real card (RADV, device 0 =
9070 XT): CONVERT 4096/4096 exact, NaN codes preserved; GEMM
32³ max err 9.3e-08; ACCUM sweep — the FP8-accumulator
absorption wall measured on this lane (err vs exact: K=64
0.283, K=256 2.456, K=1024 11.05, K=4096 46.43; FP32-acc err
0.0000 throughout; the FP8 accumulator pins near ~1.0 while the
exact sum grows to 47.4). HOST PASS. Device census from the
same run: of 4 Vulkan devices, only the 9070 XT lists an
FP8-named extension (1 of 223).
**Native FP8 shader grading leg: WALLED at the compiler
column.** The driver advertises VK_EXT_shader_float8 (session
1), but both GLSL/SPIR-V front-ends on the box predate it:
glslangValidator 15.1.0 rejects GL_EXT_shader_float8
("extension not supported"), and spirv-as (SPIRV-Tools
v2025.1) knows neither the ShaderFloat8EXT capability nor the
E4M3 FPEncoding. Silicon ✓ / driver ✓ / compiler ✗ — the
three-column exposure story in one leg. The leg stays QUEUED;
unblock paths: a newer glslang/spirv-tools build (C6-class
gated install) or a hand-encoded binary SPIR-V module (the
numeric capability/encoding operands patched in directly).
C1 items: #270 (accum error-growth on this lane) is answered
by the ACCUM sweep above — ledger flip in the session-2
bookkeeping. The remaining C1 items (354 denormal flush, 447,
546, 547, 655, 708 + the rest of the 26) stay QUEUED — named,
not run: their legs need directed harness variants, not the
stock smoke.

### Freed items — C2 legs: vehicle wall (named)

#238 and #260 stay QUEUED. Reason, verified this session: there
is no complete HF vehicle checkpoint on the PC's Linux
filesystem — the two HF cache entries (Qwen2.5-3B-Instruct,
Qwen3-4B-Instruct-2507) are empty shells (refs/main only, zero
blobs, no snapshots), and the Glimmer HF checkpoint is not
staged on this side. The harness itself is ready (fq.py staged
at ~/fp8-2000-run-zb/c2_fakequant/, ActQuantizer carries the
rne/trunc/stochastic switch #260 needs; the transformers stack
lives in the exl3 vllm venv, torch 2.14.0+rocm7.2, and sees the
9070). Unblock: stage a small HF checkpoint (or the Glimmer HF
weights) on the Linux side — a download/staging decision for
Cory, not taken unilaterally.

### Incidents

- s2_layer2 failed twice on VM-side authoring bugs (numpy
  uint32 overflow literal; a reshape on a non-divisible length)
  before running clean; both fixes are in the job file. No
  verdict rests on the failed runs (they died before grading).
- s2_c1's first run missed the torch-venv numpy (system python
  has none in the job context); the re-exec shim fixed it.
- **LEDGER INCIDENT (session agent's own error, recovered in
  session).** The agent ran `build_ledger.py --help` to check
  its CLI; the script's `__main__` runs `build()`, which
  regenerated the campaign LEDGER.md from initial_status()
  (campaign-START state), erasing all 1,801 DONE flips. Caught
  on the next read (impossible counts), recovered the same
  hour: repo snapshot restored verbatim (1,793 of 2,000 lines
  byte-identical), apply_flips.py re-run deterministically
  (194 flips, 12 expected skips), 13 post-snapshot flips
  reapplied from their source logs. Final counts reproduce the
  pre-accident state exactly (below). Full record + the
  fidelity caveat for the 13 re-drafted lines:
  fp8-2000-run/LEDGER-RECOVERY-20270101.md. Rule: never execute
  build_ledger.py as a script; import update_status() only.

### Session-2 ledger flips

- #270 → DONE (C1 ACCUM sweep, this session).
- Recovery flips (statuses restored, not new verdicts): the 10
  WHY-session-2 DONE flips, #1766 → QUEUED (MIGraphX lift,
  session 1), #1917/#1795 → DONE (session 1) — see the incident
  note above and LEDGER-RECOVERY-20270101.md.
- End state: **DONE 1802 · ANSWERED 4 · QUEUED 194 ·
  BLOCKED 0 · NOT-RUNNABLE 0** (2,000 lines).

### Named for session 3+

- C2 end-task legs #238/#260 (+ the 26 remaining C2 items):
  need a complete HF vehicle checkpoint staged on the PC's
  Linux side (Cory's call — download/staging not taken
  unilaterally). Harness + transformers stack verified ready.
- Native-FP8-shader grading leg: needs a newer glslang or
  spirv-tools build (C6-class gated install) or a hand-encoded
  binary SPIR-V module.
- C1 items beyond #270 (354, 447, 546, 547, 655, 708 + rest):
  directed harness variants on the LUT lane.
- E4M3FN clamp-vs-NaN boundary probe (448 < x < 65520) — one
  micro-job when a leg needs it.
- WHY-OWED: NT loop-vs-single divergence at 4096³ (IC
  boundary), from the census recheck.
- Layer 2 continues: remaining subset formats (FP6/FP4/MX/
  NVFP4 storage grades vs the new refs), Glimmer tensors when
  a checkpoint is staged; Layer 3 (conversion) opens after.
- C7 iGPU fix + guarded retest, C4/C3/C5 legs, C6 source
  builds, C8 integration (premise improved: ggml type 43 =
  f8_e4m3 exists in the house tree), 5700-emulated population,
  power legs (Cory home), Windows-boot legs — all still
  QUEUED in the build-out's order.

---

## Session 3 — Jan 1, 2027 (~2:35–3:00 PM ET)

Scope per the session-2 named list: Layer 2 block-format storage
grades, the NT-divergence WHY leg, the remaining C1 harness items,
the C7 iGPU fix + guarded retest, and the C4/C5 vehicle legs. C2
end-task legs (#238/#260) and the native-FP8 shader grading leg
stayed QUEUED (Cory's calls — no checkpoint staged, no installs).
C3 legs (#1573/#1591/#1592) also stayed QUEUED: the fixes-first
gate is not lifted by the C3 build and no Glimmer HF checkpoint is
staged on the Linux side. Raw records: ~/battery-out/s3_layer2.json,
s3_ntwhy.json, s3_c1.json (+ s3_c1b.json), s3_c7.json,
s3_c4c5.json + s3_c4c5b.json.

### Layer 2 — block formats (job s3_layer2.py; record s3_layer2.json)

Same tensors as session 2 (Qwen4 UD-Q4_K_M blk.10 = T1, blk.24 =
T2, 4,199,936 values each), graded against the session-2 Layer 0
references. The job's vectorized fast paths (s3quant.py) were
proven exact against the Fraction references in-job before any
grading (scalar codes exact, MX dequant exact, NVFP4 codes exact,
dequant agreement 9.3e-17). Rel-L2, T1/T2:

- Bare: E3M2 0.6473/0.6628 · E2M3 **0.9447**/0.9572 · E2M1
  0.9990/0.9999 · E1M2 0.9990/0.9999. Verdict: bare FP4/FP6 without
  scaling is total loss on real weights (rel-L2 ≈ 1.0); E2M3's T1
  figure reproduces the roster §7 splits-ladder record exactly —
  the session-2 anchor carries into the block session.
- MX (block-32, E8M0): MXFP8-E4M3 0.0265/0.0265 · MXFP8-E5M2
  0.0527/0.0527 · MXFP6-E3M2 0.0527/0.0527 · MXFP6-E2M3
  0.0397/0.0386 · MXFP4 0.1194/0.1175 · **MXINT8 0.0086/0.0083 —
  the best block format measured**, beating session 2's best
  (INT8 per-1024-block 0.0100/0.0088) at 32-value blocks.
- **NVFP4 0.0955/0.0959 beats MXFP4 0.1194/0.1175.** Better:
  NVFP4. Scope: storage grade on these two tensors. Mechanism:
  the second scaling level (E4M3 block scale + FP32 global)
  pays exactly where 4-bit elements need it — two-level scaling
  is worth ~20% rel-L2 at 4 bits.
- **Boundary probe RESOLVED** (session 2's open micro-item):
  torch's E4M3FN cast, CPU and GPU lanes identical, clamps to
  448 (code 126) through **exactly 464.0** (the top midpoint)
  and NaN-outs (code 127) above 464. FNUZ asymmetry: E4M3FNUZ
  clamps through 247.9 but NaN-outs (0x80) **at** exactly 248.0
  — the midpoint itself is already NaN; E5M2FNUZ identical at
  61,440. Caveat recorded: genref's 'fn' encoder clamps all
  over-range values, so the reference deviates from the lane
  above the midpoint; no grade is affected (no real weight
  values reach that region).
- **2:4 skipping numerics (#956/#1018, storage level):**
  skip-only rel-L2 0.3549 for every format (same mask applied
  to the fp64 reference). Skip/dense error ratios: E4M3FN
  **12.05×**, E5M2 6.74×, FP16 **1710.9×**. Verdict: skipping
  carries ~99.5% of total error energy even in FP8 — the
  closed 2:4 verdict STANDS, and #1018's ratio question is
  answered (FP8's ratio is ~140× smaller than FP16's, but 12×
  is not "small").
- **Bit-flip leg, extended to block scale words:** the E8M0
  scale word is destructive at every exponent bit — bit7
  catastrophic for 100% of block values (median rel 3.4e38),
  bit3 cat 100% (median 254.8), bit2 cat 98.6% (median 15.0);
  bits 4/5/6 show median rel ≈ 1.0 (shrink flips — formally
  "graceful" in the class table, but they zero the block's
  information). NVFP4's E4M3 block scale is far tamer (worst
  bit5 cat 12.4%). **NVFP4's global FP32 scale, bit30: cat
  93.2%, median rel 3.3e38 — one bit, whole tensor; the
  largest blast radius per word in the battery.** Bare small
  formats keep the session-2 pattern (one catastrophic bit =
  exponent MSB; E2M1's single mantissa bit is cat 90.9%).
  MXFP8 element flips are TAMER than bare FP8 (worst bit5 cat
  17.5%, bit6 1.2%) — block scaling civilizes element bits;
  the risk concentrates in the scale word. Reservoir fields
  recorded (T1 top_share_of_energy 0.00012).

### WHY-OWED resolution — 4096³ NT loop-vs-single (job s3_ntwhy.py)

Filed by session 2 (census recheck): 4096³ NT single-call
~100.6 TF vs sustained-loop ~88.8 TF. Session-3 arms (FP16):
single NT 98.2 TF; loop NT steady 85.9 with **first-10 already
86.4 (instant onset, not thermal soak)**; single NT immediately
after the loop recovers to 100.5; after 5 s idle 99.4. Loop NN
134.0 > single NN 127.9 (NN does not diverge). Discriminators:
512 MB copy between iterations → GEMM est 73.4 TF (eviction
does NOT cure it; it makes it worse); rotating 8 fresh B
operands → 86.2 (no restore); alternating NN/NT → NT iterations
still 85.9. Size ladder (FP16 NT): 2048³ loop 115.9 > single
111.8; 3072³ loop 123.0 > single 120.0; **only 4096³ diverges**
(operand footprint 33.5 MB each, A+B+C ≈ 100 MB > the 64 MB
Infinity Cache). BF16 shows the identical pattern. Clock: loop
phase sclk median 2,462 MHz from card1/hwmon7 (the 9070's own
sensor, PCI-endpoint resolved) — no clock collapse; power read
−1 (power1_input absent on hwmon7, recorded as absent, not
estimated). **Verdict — better:** the isolated post-sync NT
rate is the rate of record at 4096³. **Scope:** 4096³ FP16/
BF16 NT, torch lane, gfx1201. **Mechanism:** back-to-back
queueing overlap — at footprints beyond the Infinity Cache,
NT's transposed-B DRAM read stream is the only orientation
that feels adjacent kernels' writeback/prefetch traffic;
isolated launches start drained. WHY-OWED entry CLOSED.

### C1 — Vulkan LUT harness items (jobs s3_c1.py, s3_c1b.py)

Lab host vk_lab.c: device selected by name ("9070"), push-
constant and combined-buffer/misalign variants, subgroup-size
requests. All timed cells at 1024³ unless noted; the lane runs
~1.83 GFLOP/s (scalar LUT decode — every element decode is a
storage-buffer load, so the lane is decode-load-bound
throughout; rates are the lane's, not the silicon's).

- **#354 (denormal/boundary test set):** Vulkan LUT convert
  matches the Layer 0 definition on all 25,515 probes (0
  mismatches); torch GPU also 0 vs definition. **#1916 (lane
  identity):** the only divergences anywhere are two explained
  classes — the −0.0 sign code (LUT 0x80 vs definition 0x00,
  value-identical) and values above 464.0 (LUT built from the
  CPU cast clamps at 126; the GPU cast NaN-outs at 127) — the
  second class is exactly the boundary S3-1 resolved.
- **#447 (orientation ranking):** at 1024³, TT 1055 ms <
  NN 1171 ≈ NT 1172 < TN 1183 ms — **the scalar lane's ranking
  inverts the library lane's** (ROCm 2048³: NN 110.64 / NT
  111.71 / TN 108.46 / TT 38.25 TF, TT catastrophic). Verdict:
  orientation ranking is a property of the memory path, not
  the math; on scalar loads TT's pattern happens to stream
  best. Scope: this harness, this stack.
- **Dispatch-length wall (found by the 2048³ legs):** every
  2048³ single dispatch died with VK_ERROR_DEVICE_LOST
  ("CS has been cancelled… guilty of a hard recovery").
  Bisected: successful dispatches ≤ 1.20 s; failures at
  ≥ ~1.9 s expected duration across shapes (1024×1024×2048,
  ×4096, ×8192, 1536³, 1280³, 2048×2048×512 all lost at
  ~2.0–2.1 s wall including ~0.35 s process startup);
  2048×2048×128 (585 ms) completes. **Law for this stack: a
  single Vulkan compute dispatch is capped at roughly 2 s
  wall (~1.7 s GPU); longer kernels must be split.** The
  2048³ C1 cells are recorded as walled by this cap, not
  unmeasured. The card recovered after every loss (later
  processes dispatch fine; health checks green).
- **#547 (push constants vs descriptors):** 512³ medians
  147.03 vs 146.98 ms — Δ 0.03%. No measurable difference at
  20 B of parameters on this lane.
- **#546 (arrangements):** separate vs combined buffers
  identical (1170.78 vs 1170.90 ms). Misalign probe: a
  +2-byte SSBO offset against minStorageBufferOffsetAlignment
  = 4 was **accepted and completed by RADV** (spec-invalid
  usage; no fault; post-run health green; the misaligned
  run's C values were not graded — accept-vs-fault was the
  question).
- **#655/#708 (cold decomposition):** PIPECREATE ≈ 0.07 ms
  with or without a pipeline cache (cache = 8,200 B); the
  first-dispatch penalty at 256³ is ≈ 3.0 ms over steady
  (21.6 vs 18.6 ms) and sits in first execution, not pipeline
  creation — cache-load cuts ~1.2 ms of it (FIRST 20.4), a
  prewarm dispatch lands the same place (20.2). Verdict:
  RADV defers real compile cost to first use; the cache
  helps a little, creation itself is free.
- **#1755 (tile/workgroup variants):** all five shapes within
  ±1% at 1024³ (1170.8–1192.2 ms); the 2×2 register-tile
  variant is the slowest (+1.8%) — tile shape is a no-op on a
  lane with no shared memory or vector loads to feed.
- **#1754 (subgroup size):** required-subgroup 32 vs 64 both
  accepted and run (1196.6 vs 1170.7 ms, within run variance
  of the 1171 ms base) — no measurable sensitivity here.
- **#1792 (shader variants):** the FP16 shader runs at exactly
  the FP32 rate (1170.77 ms both) — arithmetic width is
  irrelevant under the decode load. **BF16 shader: compile
  WALL** — glslang 15.1.0 reports GL_KHR_shader_bfloat16 not
  supported; same compiler column as the FP8 grading leg
  (silicon ✓ / driver ✓ / shader compiler ✗). Native anchor
  for scale: torch `_scaled_mm` 2048³ NN = 114.6 TF.
- **#1860 (reproducibility):** 5 runs of the FP8 GEMM dump,
  **1 unique sha256 — bit-exact** across runs on this lane.
- **#1793/#1700 (disassembly census):** instruction mixes
  counted for all four shaders (record s3_c1.json);
  cooperative-matrix ops appear **0 times** in every compiled
  variant — the LUT shaders are scalar end to end.
- NOT run: the llama.cpp-backend cluster (1108, 1345, 1374,
  1487, 1621, 1661, 1709, 1767) — needs a dual-backend
  llama.cpp FP8 vehicle; stays QUEUED. #1701/#1791 stay
  QUEUED: no session-3 leg demonstrably answers them (their
  question texts are not in the recoverable record), and
  flips are not made blind.

### C7 — iGPU alternate lane: fix + guarded retest (job s3_c7.py)

Root cause of the zero-blocked smoke fault, confirmed link by
link: the original host set apiVersion = VK_API_VERSION_1_1
while creating the device with a pNext chain of 1.2-era
feature structs (16-bit storage + shaderFloat16) and **no
device extensions enabled** — the chain could be silently
ignored, leaving the features OFF while the SPIR-V declared
Float16/16-bit-storage capabilities → GPUVM protection fault
at dispatch. Fixed host (igpu_host_fixed.c): apiVersion 1.3;
features **queried first** via vkGetPhysicalDeviceFeatures2
and the create chain built from the queried values only
(exits with a WALL message before device creation if either
feature is unsupported); device selected by name
(INTEGRATED_GPU, "Graphics" — gfx1036, RADV
RAPHAEL_MENDOCINO). **Guarded retest: PASS.** Features
queried shaderFloat16=1, storageBuffer16BitAccess=1; device
created; single dispatch returned; FP16 GEMM 256³ max err
4.773e-08; guard stop honored; health green before and after
(vulkaninfo 4 devices, rocm-smi 3 GPUs, torch GEMM on the
9070 ok at every checkpoint).

- **#1876/#1939 (timing curve + smallest useful tile):**
  naive FP16 shader on the iGPU: 64³ 0.039 ms (13.4 GFLOP/s,
  launch-bound) · 128³ 29.2 · **256³ peak 47.8** · 512³ 33.8 ·
  1024³ 32.5 · 2048³ 26.7 GFLOP/s. The lane's ceiling on this
  shader is ~48 GFLOP/s; below 128³ the launch, not the math,
  is the cost.
- **#1875 (FP8-via-FP16 emulation vs native FP8):** at 512³,
  rel-L2 vs the FP64 reference of the decoded operands —
  iGPU emulation 2.83e-04…3.43e-04 across four distributions
  (normal 0.05, normal 1.0, heavy-tail, lognormal) vs native
  `_scaled_mm` on the 9070 at 2.7e-08…1.7e-07. Verdict: the
  emulation lane is correct but lossy at the **storage step**
  — decoding FP8 into FP16 storage rounds the operands
  (~3e-04), ~3,000× the native lane's arithmetic error. The
  gap is the FP16 container, not the iGPU's math.
- Side note: the raw-HIP fallback build failed at setup
  (clang++ --offload-arch=gfx1036 link error). Not pursued —
  the primary lane landed; the fallback exists to be tried
  only if Vulkan faults.

### C4/C5 — vehicle legs (jobs s3_c4c5.py, s3_c4c5b.py)

Random-init vehicles, FP32 (their design dtype), FP8 arms via
C2 fake-quant substitution (per-row E4M3FN). Architecture-
shape answers only — never trained-model claims.

- **#1134 (enc-dec splits):** cross-attention-only FP8 damage
  0.0062 < self-attention-only 0.0090 < all-FP8 0.0169
  (logit rel-L2). Damages are near-additive (0.0062 + 0.0090
  ≈ 0.0152 vs 0.0169 measured). Cross-attention is the
  cheaper FP8 site in this vehicle.
- **#1133 (encoder vs decoder):** FP8 encoder → logit damage
  0.0033 (encoder-state damage 0.0120, top-1 agreement
  0.969); FP8 decoder → 0.0163 (top-1 0.938). **Decoder-side
  FP8 costs ~5× encoder-side** — encoder damage is filtered
  through the decoder; decoder damage lands on the logits.
  Output entropy is unmoved in both arms (6.0505 vs 6.0505
  ref): at vehicle scale the damage shows as top-1 flips,
  not entropy shift. (Proxies labelled as such in the
  record.)
- **#1298 (written-once vs feedback quantization):** cross
  channel quantized once → damage flat, final 0.0027 at step
  16. Self-feedback channel quantized every step → **0.9948
  — total divergence** (control arm 0.0000, sanity clean).
  The vehicle's feedback channel is the generated prefix
  embeddings (no KV-cache object — stated in the record).
  Same shape as the campaign's router finding: write-once
  channels tolerate FP8; feedback channels compound it.
- **#1117 (multimodal splits):** FP8 vision → logit damage
  0.0020 (seam damage 0.0126); FP8 language → 0.0139 (seam
  untouched, 0.0); FP8 projector alone → seam damage 0.0251
  (the highest per module — one Linear concentrates the seam
  error) but logit damage only 0.0021: the decoder absorbs
  most seam error. Language-side FP8 is the expensive site,
  as in #1133.
- **#1160 (per-position profiles):** image-side damage flat
  ≈ 0.0026 across all 16 positions; text-side 0.0117–0.0188,
  highest at position 0, ~5× the image side at every
  position, no positional blow-up.
- **#1341 (MLA latent vs expanded):** latent FP8 damage
  0.002489 at 32 B/token vs expanded-K/V FP8 damage 0.002509
  at 256 B/token — **equal damage at 1/8 the bytes**
  (damage/byte 7.78e-05 vs 9.80e-06, 7.9× in the latent's
  favor). The compressed cache is not the fragile point.
- **#1107 (split execution):** medians — split BF16 0.320 ms
  (attn 0.098 + transfer 0.055 + CPU FFN 0.110 + return),
  split FP8-attention 0.312 ms, all-GPU 0.214 ms, all-CPU
  0.318 ms. At vehicle scale (d=128, 64 tokens) splitting
  buys nothing: the transfer eats the FFN gain, split ≈
  all-CPU, and fake-quant FP8 attention changes nothing
  (0.312 vs 0.320, within noise).
- **#1604 (C5 mixed batch):** BF16 slot latency ~2.14–2.23 ms
  in every arm — mixing does not tax the BF16 tenants. FP8
  (fake-quant) slots run ~3.2–3.3 ms/step: on the emulation
  vehicle an FP8 slot is ~50% SLOWER than a BF16 slot
  (dequant overhead — an emulation-cost measurement, not a
  native-FP8 serving claim). Wall for 10 steps: bf16×16
  0.043 s vs mixed 8+8 0.097 s.

### Incidents

- C1's 2048³ legs produced repeated VK_ERROR_DEVICE_LOST
  hard recoveries (the dispatch-cap bisect above). No other
  work was running; the card verified healthy after each
  loss and the session's later jobs ran clean. The wall is
  recorded as a lane result, not retried around.
- C4/C5 first pass (s3_c4c5.py) failed five legs on a dtype
  mismatch — the session worker cast the vehicles to BF16;
  the vehicles are FP32 by design (their causal mask is
  FP32). Worker's error, owned here; the FP32 rerun
  (s3_c4c5b.py) ran every leg clean. #1604 had already landed
  in the first pass and was carried over, not rerun.
- s3_fetch3's tail-truncated output hid the C1 sections; the
  numbers were re-read from s3_c1.json on the PC. No verdict
  rested on the truncated output.

### Session-3 ledger flips (import update_status only)

354, 447, 546, 547, 655, 708, 956, 1018, 1700, 1754, 1755,
1792, 1793, 1860, 1916 (C1) · 1875, 1876, 1939 (C7) · 1107,
1117, 1133, 1134, 1160, 1298, 1341 (C4) · 1604 (C5) — 26 flips.
End state: **DONE 1828 · ANSWERED 4 · QUEUED 168 ·
BLOCKED 0 · NOT-RUNNABLE 0** (2,000 lines).

### Named for session 4+

- Layer 2 remainder: Glimmer tensors when a checkpoint is
  staged (Cory's call); the posit/log/takum shared accuracy
  session. Layer 3 (conversion lanes) opens after.
- Layers 4–6 in the audit's order.
- C1 leftovers: #1701/#1791 (question texts unrecovered —
  recover or re-derive before any leg), the llama.cpp-backend
  cluster (1108, 1345, 1374, 1487, 1621, 1661, 1709, 1767 —
  needs the dual-backend FP8 vehicle), the native-FP8 shader
  grading leg (C6-gated toolchain), K-split variants if a
  >2 s dispatch is ever needed on the Vulkan lane.
- C2 end-task legs #238/#260 + the 26 remaining C2 items
  (checkpoint staging is Cory's call); C3 legs #1573/#1591/
  #1592 (fixes-first gate + a staged Glimmer checkpoint).
- C6 source builds; C8 integration (2–4 days, sized in the
  zero-blocked record).
- The 5700-emulated population (emulated paths only,
  board-only), power legs (Cory home, non-degenerate data),
  Windows-boot legs, #1766 MIGraphX legs in the LANE turn
  (testing only, nothing upstream).
- Capstone: the fresh-run validation of the rebuilt suite
  against the hand-built map (Cory's sequence: battery
  completes, all reports land at once, then one consolidated
  rebuild).

---

## Session 4 — Jan 1, 2027 (~2:58 PM ET) — OPENED, RECON COMPLETE, PC LEGS HELD AT A SAFEGUARD

Scope as briefed: Layer 2 remainder (posit/log/takum accuracy),
Layer 3 opens (conversion lanes), the llama.cpp-backend cluster,
#1701/#1791 question recovery, C6 source builds, the 12 power
legs, the 5700-emulated population. **No PC job ran this
session.** At session start, the runtime's execution-risk check
flagged the content of ~/workspace/joe-link/ls-submit.py (the
standard submission tool every prior session used) when its
head was displayed by a read. Per the safeguard's terms the
session did not run, reproduce, or route around that tool, and
did not submit jobs by any substitute path. The PC legs below
are prepared, not executed; they wait on Cory's explicit
go-ahead for the submission tool. Everything in this entry is
VM-side read-only recon (plain file reads + JSON/grep queries).

### Item 4 — #1701/#1791 question recovery: RECOVERED (record-level)

Session 3 recorded their question texts as "not in the
recoverable record." That was wrong — ideas.json
(~/workspace/anychip-probes/fp8-2000-run/ideas.json) holds every
campaign question verbatim by number; it was not consulted.
Recovered verbatim:

- **#1701 (LANE):** "When cooperative matrix FP8 is unavailable
  in Vulkan, does the lane silently use a slower shader path or
  refuse the operation, measured by run outcome and TFLOPS with
  the verdict naming the behaviour?"
- **#1791 (LANE):** "Does the Vulkan lane support FP8 storage
  buffers for weights even where FP8 arithmetic is emulated,
  measured by memory savings and speed of an emulated kernel
  with the verdict stating whether storage-only FP8 pays?"

Both stay QUEUED (no leg ran; no flip made — the #1701/#1791
discipline cuts both ways). Note for the leg design when they
run: session 2/3 evidence already bears on both — the C1 LUT
lane ran FP8 end-to-end with cooperative-matrix ops appearing
0 times in every compiled shader (#1793/#1700 census), and the
native-FP8 shader path is walled at the compiler column; a
directed leg on the C1 harness can now be written against the
recovered texts. Session 3's "unrecovered" statement is
corrected here, in place, originals untouched.

### Item 3 — llama.cpp-backend cluster: texts recovered, vehicle defined

All eight question texts read verbatim from ideas.json before
any leg design (the standing no-blind-flip rule): #1108
(MIXED — Vulkan-prefill + ROCm-decode hybrid serving vs either
lane alone, tok/s), #1345 (ATTN — HIP vs Vulkan FP8 attention
divergence, identical inputs), #1374 (ATTN — FP8 attention HIP
vs Vulkan at long context, damage + speed by length), #1487
(MODEL — worst-tensor identity agreement across backends),
#1621 (SERVE — FP8 HIP vs Vulkan lane, tok/s + output
divergence), #1661 (SERVE — cross-lane output match rate, same
prompt + seed), #1709 (LANE — llama.cpp Vulkan FP8 layer
outputs vs raw library GEMM, max error; does the framework add
error beyond the lane), #1767 (LANE — same layer, Vulkan vs
ROCm lane speed, tok/s + TFLOPS). Vehicle as briefed: the house
static llama.cpp build (C6 #1795, HIP backend) plus a second
build of the same tree with the Vulkan backend, one FP8 GGUF
model (ggml type 43 = f8_e4m3 exists in the house tree —
session 2), identical prompts/seeds across backends. Not
built, not run — PC-held per the safeguard note above.

### Item 6 — power population enumerated (the 12)

The ledger's "runs when Cory is home" population is exactly
12: #667, #668, #669, #683, #699, #700, #701, #716, #717,
#726 (ENV), #1798 (LANE), #1827 (DETERM). Adjacent and NOT in
the 12: #702/#728 (ENV) — coarse rocm-smi power-trace legs
whose fast-trace half closes wall-as-result (instrument
absent). All 14 stay QUEUED; no power leg ran (PC-held).
VALIDITY §1 binds when they run: non-degenerate data only,
clock-stamped from card1/hwmon7, pinning is the house method,
anything beyond measurement is recorded as the leg's wall.

### Item 7 — 5700-emulated population enumerated

QUEUED with the emulated-paths run path (fix state verified
first; board-only, never the repo profile): the EMUL/MULTI
block #1877–#1949 — 30 items by ledger line (1877, 1878, 1879,
1882, 1890, 1891, 1892, 1895, 1900, 1902, 1903, 1904, 1905,
1907, 1909, 1910, 1911, 1918, 1921, 1924, 1932, 1940, 1941,
1942, 1943, 1945, 1946, 1947, 1948, 1949). None ran (PC-held).

### Item 5 — C6 state against the manifest order

Manifest (zero-blocked/c6_installs/MANIFEST.md) order: 1917
check → 1795 → aiter (1704+1705) → hipBLASLt pair
(1796+1797+1861) → MIOpen (1756) → ASAN (1746+1757) → 1580.
1917 and 1795 are DONE (session 1). Everything after them is
doubly gated: install.sh is dry-run by default and executes
only with --go, AND the manifest's own terms require Cory's
download okay on record (tool-shelf rule) — no such okay is on
record for the aiter/rocm-libraries/MIOpen source pulls or the
unsloth pip install. No C6 build ran or was staged further
this session; the gate is named here so a future session does
not mistake "manifest order" for permission.

### Items 1–2 — prepared, not run

- **Posit/log/takum accuracy session:** tensors are the same
  Qwen4 blk.10/blk.24 dequantized sets sessions 2–3 graded;
  refs/genref.py has no posit/log/takum decoder yet — the
  session's first build is the LUT decode reference
  (definition-exact, self-checked against published posit
  tables before grading, per the Layer 0 pattern). Glimmer
  tensors: still not staged on the Linux side — skipped, as
  briefed.
- **Layer 3 (conversion lanes):** the lane matrix is defined
  by sessions 2–3 evidence (torch-GPU / torch-CPU / Triton /
  HIP intrinsic / Vulkan-LUT, per format incl. the FNUZ pair);
  the session-2/3 boundary results (E4M3FN clamp-through-464,
  FNUZ NaN-at-midpoint, FNUZ 0x80 = NaN) are the first cells
  the sweep must reproduce before it extends.

### Session-4 end state

Ledger untouched this session: **DONE 1828 · ANSWERED 4 ·
QUEUED 168 · BLOCKED 0 · NOT-RUNNABLE 0** (2,000 lines).
Nothing remains *unprepared*: every scope item has its
question text read, its vehicle named, and its gates stated.
What remains for session 5+ is the session-4 scope itself,
unexecuted, plus the standing named list from session 3
(C2/C3 legs on Cory's staging call, C8 integration, Windows
legs, #1766 in its LANE turn, the capstone).

## Session 5 — Jan 1, 2027 (~3:07–4:05 PM ET) — EXECUTED, THEN STOOD DOWN BY CORY'S ORDER

Cory lifted the session-4 safeguard stop at ~3:05 PM ET
("Run jobs via ls-submit.py as usual"), and at ~4:05 PM ET
ordered the remaining measurement legs stood down: the
program moves to fresh-run prep, and the remaining hand-run
legs duplicate what a fresh full-suite run through AnyChip's
own scheduler will produce. This section records what
landed, what was stopped mid-scope, and the vehicle/reference
state the fresh run consumes. Records on the PC under
~/battery-out/s5_*.json; job sources in jobs/s5_*.

### Item 1 — Layer 2 remainder: posit / log / takum — LANDED

References built first, per the Layer 0 pattern:
refs/positref.py (Posit standard; linear Takum per Hunhold
Def. 2, arXiv:2404.18603 as restated in arXiv:2408.10594;
LOG8 = sign + 7-bit index, 8 steps/octave, bias 64; LOG4 =
sign + 3-bit, 2 steps/octave, bias 4 — battery
parameterizations, stated in the file header).
refs/selfcheck.py extended (§7): all checks PASS, 0 fails
(75 total after the session-5 additions). Ladder artifact:
refs/s5_luts.json (via refs/make_s5_luts.py).

Graded on T1/T2 (Qwen4 blk.10/blk.24 gate, 4,199,936 values
each; S0 anchor gate passed). rel-L2 T1/T2:
POSIT8es0 0.1660/0.1701 (zero-round 23.6% — minpos 1/64
flushes the weight floor) · POSIT8es1 0.0512/0.0521 ·
POSIT8es2 0.0478/0.0485 · POSIT16es1 0.0002 · POSIT16es2
0.0002 · TAKUM8 0.1037/0.1041 · TAKUM12 0.0066/0.0067 ·
TAKUM16 0.0004/0.0004 · LOG8 0.0394/0.0402 (zero-round
12.5%) · LOG4 0.9990/0.9999 (total loss; zero-round 99.99%
— its parameterized range sits above the weight scale).

**8-bit ranking on real weights: E4M3FN 0.0294 < LOG8
0.0394 < POSIT8es2 0.0478 < POSIT8es1 0.0512 ≈ E5M2 0.0527
< TAKUM8 0.1037 < POSIT8es0 0.1660 < LOG4 ≈ 1.0.** No
8-bit posit or log format beats E4M3FN bare on weights;
LOG8 beats E5M2 and every posit8. (Feeds DZX's
lookup-table idea: LOG8 is a real second place.)

### Item 2 — Layer 3 conversion lanes — LANDED

Probe set: refs/make_s5_probes.py → refs/s5_probes.json
(4,956 probes: specials, exact ladder values, all
midpoints, top-boundary and subnormal ladders, directed
f16/bf16 values, four seeded random classes). Definition =
refs/genref.py (OCP semantics) plus the sessions-2/3 FNUZ
ladder rule. All 7 must-reproduce gate cells PASS on torch
GPU before the matrix ran (E4M3FN 448→0x7E, 464.0→0x7E,
>464→0x7F NaN-out; E4M3FNUZ 244→0x7F, 247.99975→0x7F,
248.0→0x80 NaN-out, 0x80 reads back NaN).

**Reference bug found and fixed (ours):** genref's FNUZ
encoder emitted the NaN pattern 0x80 for negative
underflow-to-zero and clamped finite over-range; the lanes
proved the definition is 0x00 for the zero and NaN-out at
the midpoint. genref.py corrected (fnuz zero rule, fnuz
over-range → (0x80,'nan'), fnuz Inf → 0x80); three
self-checks added. Before the fix the FNUZ "mismatches"
(238/114) were the reference's fault, not the lanes'.

Lane matrix (mismatches vs definition, of 4,956):
- torch CPU ≡ torch GPU, identical on every format.
  FP16/BF16/E5M2/FNUZ pair: 0. E4M3FN: 614 — the single
  schism class (finite x > 464 and +Inf → NaN-out where
  OCP saturates).
- Triton: E4M3FN 0 (saturates per definition). E5M2 257
  (saturates to max finite 0x7B where the definition
  Inf-outs at ≥61,440, and clamps genuine +Inf). The
  "FNUZ" dtypes are NOT FNUZ semantics: tl.float8e4b8
  saturates at its top code (957 mismatches vs the FNUZ
  ladder rule), tl.float8e5b16 likewise (266, plus a
  bottom-subnormal flush). FP16/BF16: 0.
- HIP intrinsic (__hip_cvt_float_to_fp8, ROCm 7.2.4):
  NOSAT E4M3FN 614 (torch's schism signature), E5M2 0.
  SATFINITE E4M3FN: only ±Inf diverge (→ NaN codes;
  finite over-range saturates per definition). SATFINITE
  E5M2 255 (finite over-range clamps to 0x7B where the
  definition Inf-outs). **Both FNUZ interpretations FAULT
  the queue on gfx1201** (HSA_STATUS_ERROR_EXCEPTION
  0x1016, every arm, both saturation modes) — the header's
  FNUZ cvt path traps on RDNA4; the card recovered each
  time (health verified after).
- FP64-source arm: 0 of 860 directed probes differ from
  the f32-source casts on any FP8 format (no double-
  rounding divergence in torch).
- Vulkan-LUT: definition-exact by construction (session
  3: 25,515/25,515 probes). Vulkan native FP8: compiler
  wall (sessions 2–3).

The lane schism is now fully characterized: saturate vs
NaN-out is a per-lane × per-format × per-mode choice; no
lane is uniformly "the OCP one." This completes the
four-lane sweep the held lane-schism write-up needed.

### Item 3 — #1701 / #1791 directed legs — LANDED

#1701: VK_KHR_cooperative_matrix on the 9070's RADV
enumerates F16/BF16/I8/U8 configs only — **zero FP8
cooperative-matrix configs** (raw enum 1000141000 in two
configs is BF16 per VK_KHR_shader_bfloat16, verified
against the tree's bundled headers). On the 5700 the
extension is absent entirely. Behaviour leg: the
llama.cpp Vulkan backend RUNS the FP8 GGUF (no refusal)
on its non-coopmat dequant path (its own device print
reports fp8: 0) — and on the tiny model it is FASTER
than the HIP lane (below). The cost of the fallback is
accuracy, not speed: ggml-Vulkan FP8 mul_mat rel-L2
2.6e-2 vs HIP 2.1e-4 (item 4). Verdict: silently uses a
slower-class shader path — "slower" is wrong for speed
at this model size; the lane trades ~100× mul_mat error
for the run.

#1791: storage-only FP8 on the emulated scalar Vulkan
lane (C1-family harness, shaders written this session:
jobs/fp8w.comp / fp16w.comp; correctness PASS at 64³,
max rel 6e-7, NaN masks exact): FP8-stored weights work
and halve the bytes (1 vs 2 B/elt), but do NOT pay in
speed at cache-resident sizes — FP8-stored is SLOWER
(1024³: 4.19 vs 3.85 ms; 512×1024×2048: 5.75 vs 4.62 ms;
~0.51 vs ~0.56 TF). LUT decode + byte extraction costs
more than the saved traffic while B fits the 64 MB
Infinity Cache. The DRAM-bound regime (B ≫ 64 MB at low
arithmetic intensity) is unreachable on this lane inside
the ~2 s dispatch cap — recorded as the result's
boundary, not run.

### Item 4 — llama.cpp cluster — LANDED

Vehicle built: ~/wave4-llama/src/build-s5 — ONE binary
with both backends (GGML_HIP=ON + GGML_VULKAN=ON, shared;
GGML_STATIC is refused with HIP by this tree, and a
failed configure poisons CMakeCache — fresh dir per
attempt). Devices enumerate as ROCm0/1/2 + Vulkan0/1/2.
Synthetic FP8 GGUF (145 MB, 2 layers, hidden 512, Llama-3
BPE vocab 128,256): F8_E4M3 for every MUL_MAT weight,
token_embd in F16. Format findings from the loader
itself: tokenizer.ggml.model must be "gpt2" ("llama-bpe"
is the pre-tokenizer name); **every F8 tensor requires a
companion weight-scale tensor** (scalar or per-output-
channel; llama-model-loader.cpp) — codes pre-scaled,
scale = 1.0; the embedding tensor REJECTS a scale
companion ("not used by this architecture"), hence F16
embd. Scaled types in ggml must go through
ggml_mul_mat_ext — plain ggml_mul_mat aborts by design.

Legs (ROCm0 = HIP lane, Vulkan0 = Vulkan lane, 9070 XT):
- Rates (#1621/#1767): llama-bench pp512 189,066 ±
  42,577 (ROCm) vs 217,693 ± 12,767 t/s (Vulkan);
  tg128 1,358 ± 17 vs 2,433 ± 145 t/s. **Vulkan is the
  faster FP8 lane on this model (+15% pp, +79% tg).**
  Scope: 137M-param random-weight model.
- Generation (#1661): greedy 64-token completions share
  NOTHING past the prompt — divergence from the first
  generated token, match rate 0% on this vehicle.
- Perplexity proxy (#1345/#1374): ROCm 236,904.7 /
  Vulkan 236,479.8 at c512 (rel Δ 1.8e-3); 237,984.2 /
  238,012.3 at c2048 (rel Δ 1.2e-4). Whole-model NLL,
  labelled proxy; PPL is random-model scale.
- Per-tensor mul_mat (#1487/#1709; ggml harness
  jobs/ggml_mm_test.cpp on the GGUF's real tensors,
  M=32, vs FP64 exact-dequant reference): worst tensor =
  output.weight on EVERY lane (agreement on identity).
  rel-L2 per tensor: CPU ~1e-7, ROCm ~2.0e-4, Vulkan
  ~2.6e-2, torch _scaled_mm (FP8×FP8) ~2.6e-2. #1709:
  the Vulkan lane's error equals the raw library GEMM's
  — the framework adds ~nothing beyond the lane; the
  HIP lane is ~100× tighter than both. Mechanism hunts
  for Vulkan's 2.6e-2 (FP8-activation RNE/RZ references,
  FP16-path simulation) all failed to reproduce it —
  WHY-OWED (joins the W-list).
- #1108: the literal form (prefill on Vulkan / decode
  on HIP, per-phase dtype split) is NOT EXPRESSIBLE in
  llama.cpp — no phase split exists; --split-mode splits
  by layer/row within every phase. Nearest leg run:
  layer-split across ROCm0+Vulkan0 — Prompt 396 t/s,
  Generation 1,037.7 t/s, slower than either solo lane
  at this model size.

### Item 5 — power legs (12) — 10 LANDED, 2 WALLS

All on the 9070 XT (card1/hwmon7), non-degenerate data,
clock-stamped, every knob restored and verified after
each leg (final readback: cap 340 W, perflevel auto,
fan auto, OD nominal). Records s5_power.json +
s5_power2.json + s5_701fix.json.
- #667/#668 cap sweep (4096³ _scaled_mm): 340 W —
  e4m3 233.8 / e5m2 232.0 TF (sclk ~2,370); 300 W —
  235.6 / 235.7 (flat: no throughput loss); 260 W —
  218.4 / 221.3; 238 W — 203.3 / 206.7. **Ranking
  inverts: e4m3 leads at 340, tie at 300, e5m2 leads at
  260 and 238.** Throughput steps down between 300 and
  260 W.
- #683: TFLOPS tracks sclk smoothly across caps; no
  discontinuity indicating a different algorithm pick in
  the torch lane (indirect evidence — no solution-ID
  readout exists on this lane).
- #699: locked-high (perflevel high) mean 194.6 TF,
  std 0.59; auto mean 193.9, std 0.15 (2048³). **Locking
  clocks did NOT reduce variance** — auto was tighter.
- #700: WALL. No voltage-offset interface exists on
  this stack (pp_od_clk_voltage absent on both cards;
  rocm-smi exposes no voltage control). Undervolt
  margin is not measurable here — recorded as result.
- #701: WALL, verified. `rocm-smi --setoverdrive`
  reports "set_overdrive_level_sclk, Not supported on
  the given system" for every GPU. An earlier ladder
  (+1..5%) showed identical hashes because the knob
  never moved — that ladder is VACUOUS and superseded
  by this verification. Overclock margin is not
  expressible on this stack.
- #716: cap stepped 340→240 W mid-run: throughput
  settled 245→204 TF (sclk 2,239→1,726 MHz) within one
  measurement window (≤ ~11 s at the resolution the
  launch-queue artifact left; finer resolution not
  claimed).
- #717: bursty-load sclk std — fan auto 147 MHz vs
  fixed-70% 157 MHz. No stability gain from fixed fan.
- #726: six cap alternations (340↔260): ranking flips
  = 0 (e5m2 led at both caps at 2048³ — note the
  shape-dependence vs the 4096³ sweep).
- #1798: lane ranking FP8 > BF16 ≈ FP16 at BOTH
  profiles (340 W: 237.7 / 130.7 / 129.3 TF; 238 W:
  200.0 / 99.0 / 98.2). Profile-stable; FP8's relative
  lead grows as the cap tightens (1.82× → 2.02×).
- #1827: FP8 GEMM output hashes at perflevel low vs
  high are BIT-IDENTICAL. Clock-stable.
- #669: leg ran but its headline metric FAILED BY
  DESIGN — the time-to-throttle detector fired during
  the boost ramp (0.04 s on both policies), so no
  time-to-throttle difference is claimed. What the run
  does show: after 75 s sustained FP8 at the 340 W cap,
  both fan policies settle at the same power-bound
  clock (fixed-100%: 2,362 MHz / 91 °C; auto: 2,340 MHz
  / 93 °C) — no throttle divergence inside 75 s.
  **#669 is NOT flipped**; the metric needs a redesign
  the fresh run can carry.

### Item 6 — 5700 population — PARTIAL, VEHICLE WALL

Fix state verified before all 5700 work (power/control
= on on all four PCI functions). **Vehicle finding:
torch has NO gfx1010 kernels on this box** — torch
2.11's arch list omits gfx1010 (venv-torch62 2.5.1 also
reports none); with ROCR_VISIBLE_DEVICES=1 the 5700
enumerates, but even torch.ones faults the process.
The prepared torch-lane legs cannot run; the population
ran on the working emulated vehicles (HIP hand kernels
via hipcc --offload-arch=gfx1010; the C1-family Vulkan
harness). Records s5_5700a.json (died at the torch
wall), s5_5700b.json. Results are for the suite records
and the Findings Board ONLY — never the repo profile.

Landed:
- #1878: arithmetic decode cost e4m3 59.97 vs e5m2
  59.35 G elem/s — conversion cost difference ≈ nil;
  the split is all error (Layer 2: e4m3 rel-L2 0.0294
  vs e5m2 0.0527). E4m3 emulates cheaper overall.
- #1910: emulation kernels are register-light
  (dec_lut 4 regs, gemm_emul 10 regs, 8 blocks/SM) —
  occupancy lost ≈ 0 for this kernel class; the cost
  of emulation here is not register pressure.
- #1924: wavefront-shuffle FP8 dot 326.6 vs plain
  scalar 11.2 Mmac/s — **29× for the shuffle path**.
- Conversion data feeding #1907/#1909 (NOT flipped —
  the kernels measured decode, the questions ask
  encode/vectorization): scalar LUT decode 44.4 <
  arithmetic 60.0 < packed-4 LUT 77.6 G elem/s.
- #1877 partial (NOT flipped — baseline arm was FP32,
  the question names BF16): naive-kernel emulated FP8
  GEMM beats the FP32 scalar GEMM at 1024³ (0.34 vs
  0.25 TF) and loses at 2048³ (0.11 vs 0.22 TF).
- llama.cpp ROCm1 (5700 HIP) on the FP8 GGUF:
  llama-bench and llama-perplexity ABORT (core dump)
  on this model — the earlier build-job smoke rc was
  pipeline-masked and is NOT evidence of a run.
  #1891/#1892 NOT flipped; the crash is the recorded
  state of that lane for FP8 GGUF work.

Not run (stood down / vehicle wall; stay QUEUED for
the fresh run): #1879, #1882, #1890, #1895, #1900,
#1902, #1903, #1904, #1905, #1911, #1918 (lane-level
census only), #1921, #1932, #1940, and all MULTI
#1941–#1949 (the MULTI job was written-ready but never
submitted when the stand-down landed).

### Excluded scope — untouched, as ordered

C6 source builds (no download okay), C2/C3 end-task
legs (no checkpoint staged), C8, Windows legs, #1766 —
all stay for their turns.

### Session-5 end state

Ledger flips this session (update_status only): 24
items → DONE (667, 668, 683, 699, 700, 701, 716, 717,
726, 1108, 1345, 1374, 1487, 1621, 1661, 1701, 1709,
1767, 1791, 1798, 1827, 1878, 1910, 1924). New ledger
state: **DONE 1852 · ANSWERED 4 · QUEUED 144 · BLOCKED
0 · NOT-RUNNABLE 0** (2,000 lines). #669 and the
unfinished 5700/MULTI items stay QUEUED with their run
paths rewritten by this session's vehicle findings
(no torch on gfx1010; HIP-hand-kernel and Vulkan
harnesses are the 5700 vehicles; ggml-HIP FP8 GGUF
work on the 5700 currently aborts).

Vehicle/reference state left for the fresh run:
refs/positref.py + extended refs/selfcheck.py (75
checks, 0 fails) + refs/s5_luts.json + refs/s5_probes.json
+ corrected refs/genref.py (FNUZ encode rules); the
dual-backend build ~/wave4-llama/src/build-s5 and the
FP8 GGUF ~/battery-out/s5/fp8_test.gguf on the PC;
jobs/s5_* sources incl. the ggml harness and the two
storage shaders. PC left with no job running; Q-tip
down (never loaded this session).
