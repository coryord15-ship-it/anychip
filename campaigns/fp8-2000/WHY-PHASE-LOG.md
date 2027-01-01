# FP8 campaign PHASE 2 — WHY phase log

**Order:** Cory, Jan 1, 2027, ~10:26 AM ET: "Start the WHY phase (W1–W36) now."
**Framing correction (Cory, Jan 1, 2027, ~10:30 AM ET), binding on every verdict:**
"not sure if a why list is correct wording — we were just supposed to find the
better, right? If broken here, [it's] not broken [everywhere]." Each item's
deliverable is, in order: (1) WHAT'S BETTER — the better pick / format / lane /
setting / route around the behaviour; (2) SCOPE — where the behaviour holds and
where it does not; (3) MECHANISM — only as deep as (1) and (2) need. An item
closes as "better path + scope established, mechanism open" when (1) and (2)
are measured even if (3) is not. "Broken here" is never recorded as "broken"
full stop.

**Session 1** — Jan 1, 2027, ~10:30 AM ET → (coordinator subagent). Work order:
the shared substrate three first (W23, W20, W3), then W1, then W36, per the
order audit. All GPU work on the RX 9070 XT (gfx1201), Linux, stock ROCm
7.2.4, one job at a time via ls-submit. Q-tip down throughout. Nothing posted
anywhere. W1 stays off GitHub per the standing decision.
Tools built this session: `whybench` (PC ~/why-phase/whybench.cpp — Prob-pattern
hipBLASLt bench generalised to FP16/BF16/FP32/E4M3/E5M2 with FP32 or
input-dtype output; modes cands/wscurve/runidx) alongside the campaign's
fp8bench and the wave-2/3 bench (wave2_bench_v2). Job scripts in jobs/why_*;
raw outputs on the PC in ~/fp8-2000-run-out/why_*.

---

## W36 — CPU emulation lane silently erases NaN — CLOSED (better path + scope + mechanism)

Evidence: jobs/why_w36_trace.py + why_w36_results.json (VM-side trace of the
campaign's own harness, harness/fp8bulk.py + the q8() wrapper pattern from
jobs/emul_vm1.py, the #1884 construction).

**What's better.** (a) For any NaN-sensitive check, use the native lane —
torch GPU cast emits the format's NaN code and the GEMM confines NaN to its
row (LANE #1725 record); that was already Cory's standing rule and it stands.
(b) Inside our own emulation lane, the erasure is cheaply avoidable: a single
`np.isnan` pre-check in quantize() routes NaN to the NaN code (verified in the
trace: FN → 0x7F, kind=2, dequantised NaN; IEEE formats → canonical NaN
pattern), and the amax stage must propagate-and-flag NaN instead of defaulting
the scale. The patch is demonstrated in the trace script; applying it to the
harness is a code change for a later word (this phase measures, it does not
rewrite the campaign harness mid-record).

**Scope.** The erasure is a property of OUR numpy bulk lane's construction —
not of CPU emulation in general. The exact reference (fp8ref) refuses NaN
outright (Fraction(NaN) raises), torch CPU/GPU lanes propagate NaN (LANE
record), Triton saturates. Boundary: any bulk-lane verdict over tensors that
could carry NaN is void; all-finite sweeps are unaffected (#1888: 35,717
finite values, 0 mismatches vs the exact reference).

**Mechanism (established).** Two independent stages, both the same root cause
— every IEEE-754 comparison with NaN is False, and the lane's guards are all
comparisons. (1) Cast stage, fp8bulk.quantize_mag: `np.searchsorted(vals, nan)`
returns len(table)=127 (NaN sorts past the top); the bracket clamps to the
last entry; d_lo/d_hi are NaN so choose_hi and tie are both False → the pick
is the last index = the max-finite code (E4M3FN 0x7E → +448.0; E4M3-STD 0x77
→ 240.0; E5M2 0x7B → 57344.0). The overflow guard `x > max_finite` is False
for NaN, so kind stays 0 (finite) even in the IEEE formats, whose NaN codes
the bulk lane therefore never emits from a NaN input. Sign is also erased
(sign test is False for ±NaN; −NaN emerges as +448.0). Contrast: +Inf in IEEE
formats DOES take the overflow branch (kind=1) — NaN is the only input class
that falls through every guard. (2) Scale stage, the q8() wrapper pattern:
`amax = np.abs(x).max()` propagates NaN, then `a > 0` is False → scale
silently defaults to 1.0 — the NaN is swallowed a second, independent time.
Output: an emulated GEMM with NaN planted at A[3,5] produced 0 NaN positions
out; row 3 all-finite, max |value| 522.8 — plausible-looking garbage, which is
exactly the "certifies poisoned tensors clean" hazard, mechanised. The exact
reference never showed this because its domain is finite rationals only; the
bulk lane silently extended the domain with a fabricated value instead of
failing.

## W23 — torch fp8 transpose at ~6 GB/s — CLOSED (better path + scope + mechanism)

Evidence: job 20270101-102851-why-w23-transpose; jobs/why_w23_transpose.py;
PC ~/fp8-2000-run-out/why_w23_results.json.

**What's better.** Don't materialise a transpose through torch's `.t().contiguous()`
for FP8 (or any dtype) when a lane that fuses the transpose exists: the
campaign's Triton legs already load transposed operands at full rate via
strided loads (LAYOUT #513/#527 — orientation-conversion break-even ~22 GEMM
calls was computed against this wall), and hipBLASLt takes orientation as a
descriptor flag at no cost. If torch must convert, the conversion belongs
inside the GEMM call, not as a standalone pass.

**Scope.** This is a torch-dispatch property on this stack (torch 2.11.0+rocm7.2),
not a hardware limit and not FP8-specific: copy (clone) bandwidth for the same
tensors is 589–1,299 GB/s. Every dtype hits the same wall through the same
path — transpose GB/s at 4096×4096 / 2048×4096 / 1024×1024: fp8_e4m3fn 14.6 /
19.4 / —, fp8_e5m2 17.1 / 21.8 / 58.6, int8 19.7 / 24.7 / 64.5, uint8 21.7 /
26.2 / 70.5, bf16 32.8 / 58.1 / 99.3, fp16 35.7 / 62.7 / 103.8, fp32 13.5 /
85.8 / 204.2, int32 14.6 / 86.6 / 207.4, int64 33.9 / 138.7 / 351.3. FP8 is
worst in absolute GB/s because the per-element overhead dominates at
1 byte/element. A sub-pattern (observed, labeled consistent-with, not
separately proven): square power-of-two shapes are disproportionately bad
for wide types (fp32 at 4096² = 13.5 GB/s vs 85.8 at 2048×4096) — stride-induced
cache-set aliasing at power-of-two strides.

**Mechanism (established).** There is no transpose kernel on this path:
`.t().contiguous()` dispatches to the generic TensorIterator elementwise copy
(`at::native::float8_copy_kernel_cuda` for FP8, `at::native::direct_copy_kernel_cuda`
for the other dtypes, both via `elementwise_kernel_manual_unroll<128, 8,
gpu_kernel_impl_nocast<...>>`), with the transpose expressed purely as
iterator strides. No shared-memory tiling exists on this path, so one side of
the transfer is fully strided scalar traffic. `out.copy_(x.t())` (2.489 ms)
vs `.t().contiguous()` (2.475 ms) at fp8 4096² — same path; allocation is not
the difference. Honest discrepancy: today's sweep reproduces the effect at
14.6–21.8 GB/s vs #526's recorded 6 GB/s — same kernel, same ~two-orders
gap to copy bandwidth; the absolute number varies with measurement
construction, the mechanism does not. The 6 vs ~15–20 difference is an open
sub-point, mechanism unaffected.

## W20 — LD+1 on B costs FP8 +25% — CLOSED (better path + scope + mechanism)

Evidence: job 20270101-103210-why-w20-ldpad (fp8bench `ldpad` mode, per-candidate
timing); PC ~/fp8-2000-run-out/why_w20_ldpad.txt. Shape: the #452/#453 cell,
E4M3 TN 1024×1024×1024, dyadic fill.

**What's better.** Pad B's leading dimension to a multiple of 16, not by 1:
offsets 8/16/24 cost nothing (#454), and LD+1 is the single bad offset. If an
odd LD is forced, the fast solutions are still there — the best candidate at
padB=1 (9573, 0.024968 ms) is as fast as the best at padB=0 (9563,
0.025261 ms); it is the heuristic's pick that degrades, not the shape. A
caller who can override the pick loses nothing.

**Scope.** hipBLASLt lane, this build, TN 1024³ measured. The candidate set
and the heuristic's ranking are IDENTICAL at padB=0 and padB=1 (24 candidates,
pick 9564 both times) — the heuristic is pad-blind. The penalty is
per-solution: pick 9564 +24.1% (0.039103 → 0.048516 ms, reproducing #453's
+25%), 9565 +31%, 9586 +80%, 9554 +17%, the rest flat within noise, including
both best solutions. BF16 at the same shape is NOT entirely flat per-candidate
(its pick 6383 +13.8%; several candidates +40–50%; its best degrades ~8%)
— this refines #455's "BF16 flat" (a pad-sweep average) to: the effect is
per-solution in both formats; at this shape FP8's pick is hit hardest and
FP8's best is untouched, BF16's best is mildly touched. The torch lane is
immune (byte-offset views flat, #453).

**Mechanism (established to the depth the boundary needs).** The fast family
does not exit and the shape does not slow: specific kernels' B-load path
assumes aligned rows (LD a multiple of the vector width); at LD+1 every row
start misaligns and those kernels lose their wide-load path, while
LDS-staged / scalar-load kernels are indifferent. The +25% headline is the
pick's kernel being in the alignment-sensitive subset while the heuristic
ranking does not model LD alignment.

## W3 — workspace-size pick flips — CLOSED (better path + scope + mechanism)

Evidence: job 20270101-103617-why-w3-wscurve (whybench `wscurve` mode:
pick-vs-workspace ladder {0, 4 KiB, 64 KiB, 256 KiB, 1, 4, 16, 32, 64, 128,
256 MiB} + full candidate workspace table); PC
~/fp8-2000-run-out/why_w3_wscurve.txt. Shapes: FP16 TN 16×2×1048576; FP32 TN
K=16384 family (1×1 … 512×512, 1×4096); BF16 TN 128×128×16384 cross-check;
E4M3 TN 128×128×16384 FP8 control.

**What's better.** Give the GEMM call workspace. The fast winners need only
64 KiB–4 MiB: every flip in the family happens the moment the allowance
crosses the winner's requirement (max winner requirement measured: 4 MiB at
FP32 512×512×16384). A caller passing workspace=0 — or a framework defaulting
to none — silently eats the slow pick: up to ~9.8× on the FP32 K=16384 family
(1×1: 0.4425 ms at ws=0 vs 0.0451 ms with workspace) and ~34–70× on the FP16
skinny shape. The campaign-standard 32 MiB allowance clears every winner
measured. (Absolute times and the FP16 ratio differ from wave-2's bench —
6.50 vs 0.0925 ms today against 1.999 vs 0.058 recorded; the flip structure
and the winner's identity class are the stable facts, same measurement-construction
caveat as W23.)

**Scope.** hipBLASLt heuristic lane on this stack/build: FP16, FP32 and BF16
all flip (BF16 at 128×128×16384: pick 6356, 0.0583 ms → 6377, 0.0375 ms once
ws ≥ 256 KiB admits the 128 KiB winner). FP8 (e4m3) at the tested shape does
not flip — pick 9583 (workspace requirement 0) at every rung, 0.0319–0.0347 ms.
The flip also needs the winner to exist in the library: on the merge-base
build the FP16 shape's ≥4 MiB alternative does not exist and nothing flips
(wave-2 record). Magnitudes are shape-local; the eligibility rule below is
the general part.

**Mechanism (established).** The heuristic treats MAX_WORKSPACE_BYTES as an
eligibility filter, not a preference: a candidate whose declared workspace
exceeds the allowance is ABSENT from the returned list, and the pick is the
top-ranked survivor. Verified at every rung of every shape: the first flip
rung is exactly the first allowance ≥ the winner's declared workspace
(64 KiB winner → flips at 64 KiB; 512 KiB → at 1 MiB; 2 MiB → at 4 MiB;
4 MiB → at 4 MiB). The ws=0 pick is not merely demoted — at FP32 1×4096 it
does not appear in the 256 MiB list's top 24 at all. FP8's immunity, refined:
FP8 candidates DO declare workspace (up to 2 MiB in the control shape's
table), but the FP8 pick declares 0, its returned set is ws-invariant, and
the pick times identically with a ~0-byte workspace — FP8's top solutions
treat workspace as optional split-K scratch, so the filter never binds on
the pick. The immunity is a property of FP8's winner, not of the FP8 lane's
bookkeeping.

## W1 — FP16 NT long-K input fragility (wave-3 #44) — CLOSED as better path + scope; denorm mechanism established; hang mechanism OPEN (bounded)

Evidence: jobs 20270101-103730-why-w1-hang (whybench per-candidate sweep),
20270101-103951-why-w1-replica (v2-configuration replica), 20270101-104023 /
104031-why-w1-v2bench + 20270101-104125-why-w1-seqtest (the ORIGINAL
wave2_bench_v2 binary, fresh and persistent processes), 20270101-104043 /
104055-why-w1-rawcheck (the Dec-31 raw result files), 20270101-104311-why-w1-denorm.
Raw: PC ~/fp8-2000-run-out/why_w1_*.json/txt. **Stays off GitHub (standing decision).**

**What's better.** FP16 NT 128×128 at K=65536 is healthy on the current stack
through every route tested: all 16 top heuristic candidates complete in
0.23–1.24 ms with correct results (rel-L2 ~8.7e-05, FP32 output). For
denormal-range outputs specifically: the danger is the OUTPUT path, not the
input — use FP32 output, or a solution whose FP16 store does not flush (see
mechanism); the wave-3 bench's pick zeroes denormal-range results entirely.
And the operational lesson, worth more than the cell: a "hang" recorded by a
timeout-guarded persistent bench process is not necessarily a kernel hang —
today the identical cells complete in ≤1.5 s in the identical binary.

**Scope.** The >240 s stalls are bounded to the Dec-31 wave-3 sessions: they
do NOT reproduce today (Jan 1) on the same bench binary, the same stock
library (/opt/rocm prefix, explicit HIPBLASLT_TENSILE_LIBPATH), the same
cells — fresh process, persistent process with a heavy prior sequence
(including 30 s host-bound K=1048576 rows), FP32-out or FP16-out, heuristic
want=1 or 24, workspace 32 or 256 MiB, all 16 top candidates, all input
classes, boundary Ks 16384/32768/49152/65536. The Dec-31 raw record is real:
genuine TimeoutErrors (not crashes — the runner's error string distinguishes
them) on FP16 {rand, wide} rows in two runs on two stacks (PR build and
system), five rows in the PR run (wide@4096, rand+wide@65536, rand+wide@1048576),
one in the system spot run (rand@65536); floor/denorm/BF16/FP32 rows completed
in the same processes. The denorm rel-L2 = 1.0 result, by contrast, reproduces
exactly today (see mechanism) — it is a standing property of one solution,
not a Dec-31 transient.

**Mechanism — denorm leg: established.** The wave-3 bench's pick at this
shape (solution 10812 in its enumeration) flushes denormal-range outputs to
zero: today's v2-bench denorm rows return rel-L2 = 1 exactly with
max_abs_err ≈ the full reference magnitude (got ≈ 0 everywhere the true
outputs sit in the FP16-denormal range, ~1e-6). Other solutions preserve the
same outputs (whybench pick: rel-L2 1.97e-04, d_max 3.9e-04 intact, FP16
output). So the zeroing is a property of specific FP16-output solutions'
epilogue (an FTZ FP32→FP16 store), not of FP16 NT, not of the input class,
and not of the card. Input-flush vs output-flush is settled by construction:
the inputs are denormal-magnitude but the OUTPUTS are what vanish, and a
different solution with the same inputs returns them correctly.

**Mechanism — hang leg: OPEN, narrowed with the remaining unknown named.**
Ruled out by today's measurements: the cell, the fill class, the output
dtype, the candidate set (top 16), the library build (stock and, by the
Dec-31 record, the PR build hung identically — while today neither the
stock library nor the original binary hangs), bench-process history of the
tested kinds, and host-side cost (the heaviest host component, the FP64
full reference check, costs ~0.5 s at K=65536 and ~30 s at K=1048576 with
the GPU at 3–11% during the wait — two orders under the 240 s deadline at
the K where stalls were recorded; wide@4096's check is ~0.04 s). Remaining
unknown: what in the Dec-31 sessions blocked exactly those rows — the named
suspect is device/queue state from the wider job mix running on the box that
day (the wave-3 processes were long-lived and shared the GPU with the day's
validation traffic), which is not retroactively testable. If the stall ever
reproduces, the hunt resumes from the GPU-util sample: spin vs stall was
never captured because no live hang occurred today.

---

## W2 — the 17.1× worst pick (FP16 NN 4×4×65536) — CLOSED (better path + scope + mechanism)

Evidence: job 20270101-104504-why-w2-cands (whybench `cands`, want=256);
PC ~/fp8-2000-run-out/why_w2_cands.txt.

**What's better.** For tiny-output long-K shapes, do not take the heuristic
pick — time the candidate list (the top5pick pattern) or force a split-K
candidate. The best candidate here (idx 12222) runs 0.0222 ms against the
pick's 0.5563 ms — 25.0× today (the wave-2 record's 17.1× is the same species;
magnitude varies with bench construction). Any caller whose candidate
request is small (wave-2's bench asked for 8) never even receives the fast
family.

**Scope.** hipBLASLt heuristic ranking on this build, tiny-MN/long-K shape
class. The candidate GENERATION is healthy — the heuristic returns 196
candidates for this shape and the fast family is among them. At ordinary
model shapes the same ranking is sane (campaign picks typically within
1.1–1.6× of best); the disease is concentrated where the output tile count
is ~1 and K is huge.

**Mechanism (established to the depth the boundary needs).** The failure is
the static ranking, compounded by small-want truncation. The fast cluster
(0.022–0.036 ms) sits at heuristic ranks 81–96 and consists entirely of
split-K solutions (all declare workspace, 128 KiB–1 MiB); the pick (rank 0)
times at rank 155 of 196. The heuristic's cost model evidently does not price
split-K parallelism for a 16-output problem — a non-split kernel serialises
the whole K=65536 reduction in one workgroup — so it ranks the plain family
first and the split-K family as if its reduction overhead dominated. The
ranking is a logic/table model, not a measurement; for this shape class its
order is nearly uncorrelated with timed order.

## W11 — FP8's lead over BF16 grows with K, no crossover — CLOSED (better path + scope + mechanism)

Evidence: job 20270101-104535-why-w6-w11 (whybench `cands`, TN 128×128,
K = 1024…524288, both formats); PC ~/fp8-2000-run-out/why_w6_w11.json.

**What's better.** At long K, take the split-K candidate, not the pick — in
BOTH formats, and the point is sharpest for FP8: its pick's deficit grows
from 1.06× at K=1024 to 5.20× at K=262144. If a caller can only take picks,
BF16's pick is actually the safer long-K choice at 128×128 (it beats FP8's
pick at K=65536 and K=524288).

**Scope.** TN 128×128 on this build, hipBLASLt lane. The headline depends
entirely on which solutions are compared — see mechanism. Best-vs-best and
pick-vs-pick give OPPOSITE headlines at long K, so any future statement of
"FP8 vs BF16 at long K" must name its comparison basis or it is meaningless.

**Mechanism (established).** The Hammer's "lead grows with K" (to 6.0× at
K=524288) is a best-vs-best fact, and it is real: best-candidate lead
(BF16 best / FP8 best) grows 1.08 → 1.16 → 1.46 → 1.85 → 5.70 → 2.70 across
the ladder, because FP8's library carries split-K solutions (ranks 11–22 in
its candidate list) whose advantage compounds with K — more reduction length
to parallelise, on half the operand traffic — while BF16's best saturates
earlier. But the PICKS tell the opposite story: FP8's pick (9583, a non-split
kernel) serialises K on a single-tile grid and degrades to 4.57–5.20× off its
own best at long K, while BF16's pick (6377, the workspace split-K winner of
W3) scales — pick-vs-pick lead is 0.91× at K=65536 and K=524288 (BF16 ahead).
The naive crossover expectation failed because it assumed both formats'
chosen kernels scale alike; neither the picks nor the bests scale alike, in
opposite directions.

## W34 — e4m3/e5m2 error anti-correlation (ρ = −0.239) — CLOSED (better path + scope + mechanism)

Evidence: jobs/why_w34_vm.py + why_w34_results.json (VM-side, campaign bulk
lane — proven identical to the exact fp8ref on finite values, #1888; no GPU).

**What's better.** The anti-correlation is real and usable: averaging an
e4m3 and an e5m2 quantisation of the same tensor genuinely cancels part of
the storage error (the errors are not independent — any joint-error model
that assumes independence overstates the combined error). Where two casts
are affordable, dual-format averaging is a legitimate error-reduction trick.
This also supports (does not prove) W9's mixed-operand reading: the mixed
GEMM's error landing between the two pure errors is consistent with
partially cancelling operand errors.

**Scope.** A property of the two OCP code tables in their normal ranges:
ρ ≈ −0.25 uniformly across binades 2^-8…2^6, fading toward 0 in the deep
subnormal binades (2^-12…2^-9) where the grid nesting breaks. Lane- and
tensor-independent — it reproduces from the definitions alone.

**Mechanism (established).** Nested grids. In the normal range e5m2's grid
is a sublattice of e4m3's (2 vs 3 mantissa bits: every e5m2 point is an
e4m3 point, at every second e4m3 step). A value near an e4m3-only grid point
has near-zero e4m3 error and near-maximal e5m2 error; a value near a shared
point has both errors small — the two error functions seesaw. Measured:
sweep ρ = −0.2470 (campaign's tensor measurement: −0.239); by position
within the e4m3 cell, ρ is strongest at the cell edges (−0.43 / −0.47) and
weakest mid-cell (−0.16); raw sign agreement is only 0.529 — the
anti-correlation lives mostly in the error magnitudes, not the signs.

## W6 — the mid-K valley — CLOSED (better path + scope + mechanism), with a correction note

Evidence: jobs 20270101-104535-why-w6-w11 (whybench TN), 20270101-104616-why-w6-fp8bench
(fp8bench NN+TN), 20270101-105746-why-w6-nt (fp8bench NT — the Hammer F3 lane).
The torch-lane check (job 20270101-104635-why-w6-torch) produced NO data —
the agent killed it after 600 s without output (see incidents); no torch-lane
claim is made. Raw: PC ~/fp8-2000-run-out/why_w6_w11.json + job outputs.
**Correction (entered when the late job deliveries landed):** an earlier
draft of this entry cited torch-lane ratios and best-vs-best figures that
the delivered job outputs do not support; the numbers below are the
delivered ones.

**What's better.** At the valley coordinates, time the FP8 candidate list
instead of taking the NT pick, or use TN orientation, whose picks are sane
at the same shapes (1.25–1.41×). Even timed, FP8's best at the single deep
geometry is only at 0.85× of BF16's best within the top-8 candidate set —
so at 256×256×2048 NT specifically, BF16 is simply the better pick today;
the FP8 route-around is orientation (TN), not candidate shopping.

**Scope.** The valley reproduces today at exactly one deep geometry on the
NT lane: 256×256×2048, pick ratio 0.80× (the Hammer's exact depth), with a
mild 0.97× at 128×128×2048. The Hammer's shallower 512×512 band (0.96–0.99
at K≈4096–5120) does NOT reproduce today — NT at 512×512×4096/5120 measures
1.02×/1.11× (picks) and 1.10×/1.11× (bests), i.e. no valley. TN (1.25–1.41×)
and NN (1.53–2.00×) show no valley at the same coordinates. Torch lane:
untested (job died, above).

**Mechanism (established to the depth the boundary needs).** Mostly a pick
artefact with a small genuine residue at the one deep geometry. At
256×256×2048 NT the FP8 pick (0.0238 ms) is ~25% slower than BF16's pick
(0.0191 ms), AND FP8's best timed candidate (0.0224 ms) is still 0.85× of
BF16's best (0.0191 ms) within the top-8 heuristic set — so at this single
geometry the NT FP8 candidate family itself is thin, not just its ranking.
Everywhere else measured, best-vs-best FP8 ≥ BF16 (512² NT: 1.10–1.11×).
Same disease family as W2/W3 (static ranking + shape-class-thin candidate
families), localised to NT FP8 at small geometry / mid K. Wave-4 #8's
104-vs-133 TF pair was this same phenomenon, as the Hammer suspected. Any
postable form of the valley claim must carry this framing: predominantly a
pick/candidate map, not a silicon FP8 deficit.

## ADDED ITEM — INT4 WMMA on gfx1201 (Grok's claim, relayed by Cory Jan 1, 2027, ~10:50 AM) — CONFIRMED, verdict shape (a)

Claim under test: INT4 WMMA exists on gfx12 silicon but is not exposed by
rocBLAS/hipBLASLt, which would explain why our library-level record never
saw it. Evidence: jobs 20270101-105708-why-int4-recon (__has_builtin probe),
20270101-105949/110002/110011-why-int4-main (build iterations + run; PC
~/why-phase/int4/int4_results.txt), 20270101-110028-why-int4-disasm
(disassembly). Toolchain: ROCm 7.2.4 clang/hipcc, gfx1201.

**Verdict: the claim is TRUE on this stack.** All three gates pass:
1. **Compiles.** `__builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12` exists
   (device-pass __has_builtin) and builds. Its signature is the rocWMMA
   interleaved form — (bool signA, <2×i32> A, bool signB, <2×i32> B,
   <8×i32> C, bool signAccum) — with the sign flags required to be
   compile-time constants (taken verbatim from rocWMMA's own iu8 call site,
   wmma_impl.hpp line 981; rocWMMA itself has NO iu4 instantiation in the
   7.2.4 headers — the library-unexposed part of the claim checks out at
   every level we tested: no hipBLASLt path in the campaign record, no
   rocWMMA wrapper, raw builtin only).
2. **Instruction present.** The gfx1201 device disassembly contains
   `v_wmma_i32_16x16x32_iu4` (5 instances: the templated correctness
   kernels + the throughput kernel), alongside `v_wmma_i32_16x16x16_iu8`.
3. **Correct.** Layout-free constant-fill checks (every A element = a,
   every B element = b, so every C element must equal K·a·b + C0 in all 256
   fragment slots): (1,1,0) → 32 ✓; (3,2,0) → 192 ✓; (15,15,0) unsigned →
   7200 ✓; (0,5,0) → 0 ✓; (2,3,C0=7) → 199 ✓; signed arms: signA=signB=1
   with 0xF nibbles → 32 = 32·(−1)·(−1) ✓; signA=1, signB=0 → −480 =
   32·(−1)·15 ✓. IU8 controls: 16 ✓, 96 ✓. Min == max in every arm (no
   lane/fragment stragglers).

**Throughput (matrix TOPS, kept separate from shader-core packed-dot
Gelem/s per the test spec):** IU4 **370.4 TOPS** vs IU8 **186.1 TOPS**
(960 waves × 20,000 dependent iterations, register-resident operands — an
issue-rate upper bound, not a fed-from-memory GEMM rate). Ratio 1.99×:
the iu4 op retires the same accumulator tile at twice the K per issue.

**Scope.** gfx1201 + ROCm 7.2.4 toolchain, wave32. Nothing here speaks to
other RDNA generations or to a future library release exposing it.

## ADDED ITEM — 2:4 sparse WMMA (SWMMAC) on gfx1201 — NOT EXPOSED in this toolchain (capped)

Companion claim: gfx12 has 2:4-sparse WMMA variants in LLVM. Attempt:
__has_builtin probes over both naming families —
`__builtin_amdgcn_swmma_{f32_16x16x32_f16, f32_16x16x32_bf16, i32_16x16x32_iu8,
i32_16x16x32_iu4}_w32_gfx12`, the same four without the `_gfx12` suffix, and
the `..._f16_sparse_w32_gfx12` suffix form. **None exists in ROCm 7.2.4's
clang** (all probes answered NO, both clang -E and hipcc passes; jobs
20270101-105708-why-int4-recon and 20270101-105949-why-int4-main stage 1).
That is the exact failure point: no sparse-WMMA builtin name is accepted by
this toolchain, so no kernel, disassembly, or correctness run was possible.
Capped here per the companion brief (INT4 was the priority of the pair). If
LLVM carries the sparse intrinsic under a spelling outside the probed
families, it is not reachable through the documented builtin names on this
stack — recorded as toolchain-not-exposed, not as a silicon verdict either
way.

## Session-1 incident disclosure

- W1's first-pass framing in this session initially assumed the hang would
  reproduce; it did not, in any configuration. No results were harmed — the
  non-reproduction IS the result, and it is recorded with its full test
  matrix above rather than smoothed over.
- The W6 torch-lane check (job 20270101-104635-why-w6-torch) was killed by
  the agent's stall watchdog after 600 s with NO output (its venv re-exec /
  torch import path never produced a line). No torch-lane data exists for
  W6; the W6 entry was corrected to remove a torch-lane claim that had been
  drafted from the session summary before the delivery landed. All other
  W6 numbers come from completed, delivered jobs.
- No job failures, no device wedging: every W1 leg ran as an isolated
  subprocess under a hard timeout with a device-health check armed; it never
  fired.

---

**Session 2** — Jan 1, 2027, ~11:04 AM ET → (coordinator subagent). Continues
the WHY phase under Cory's Jan 1 authorization. Framing per the header
(better / scope / mechanism). Same discipline: RX 9070 XT, stock ROCm
7.2.4, one job at a time via ls-submit, Q-tip down, nothing posted.
Tools: session 1's whybench (PC ~/why-phase/whybench) reused for W7; the
session-1 INT4 direct-builtin rig pattern reused for the SWMMAC added
item. Job scripts in jobs/why2_*; raw outputs on the PC in
~/fp8-2000-run-out/why2_* and ~/why-phase/swmma/.

## W7 — FP8 Hammer: the TT pick species — CLOSED (better path + scope + mechanism)

Evidence: job 20270101-110417-why2-w7-tt (whybench `cands`, want=24) +
20270101-110453-why2-fetch-w7 (list comparison); PC
~/fp8-2000-run-out/why2_w7.json. Shapes: the Hammer F1 worst cells —
e5m2/e4m3 at 1×6656×4096, 1×4096×6656, 1×256×6656, e4m3 512×4096×6656 —
each in TT/TN/NT/NN, plus operand-swapped TN/NT equivalents of the M=1
cells.

**What's better.** At FP8 TT shapes, time the candidate list (the
top5pick pattern) or reformulate as TN with operands swapped where the
caller controls layout. The TT best is as fast as TN's best (1×256×6656
e5m2: TT best 0.0147 ms vs TN best 0.0151 ms), so candidate timing loses
nothing; TN's pick at the same shapes is 1.0–1.94× off its best against
TT's 3.01–5.87×.

**Scope.** hipBLASLt FP8 on this build, TT orientation only. The disease
reproduces at every Hammer worst cell today: e5m2 TT ratios 5.87 / 5.16 /
5.00, e4m3 TT 3.90 / 3.01 / 5.76. The same shapes in TN run 1.0–1.94×;
NT and NN return thin candidate lists (4–6 at the M=1 shapes vs 24 for
TT/TN) but their picks are sane (1.0–1.75×). Operand-swapped TN/NT
equivalents of the TT cells are all ≤1.49×. Both FP8 formats affected;
the 512×4096×6656 prefill shape shows it too (5.76×), so it is not only a
decode-row phenomenon, though decode rows dominate the Hammer's worst
list.

**Mechanism (established to the depth the boundary needs).** TT is
served by a DISJOINT solution family: at every shape compared, the TT
candidate list shares ZERO solution indices with the TN list (e5m2
1×6656×4096: TT indices 1274–1471, TN 1501–1539; e4m3: TT 9327–9521, TN
9551–9589). So TT is not "TN in a different order" — it has its own
library family, and that family's static heuristic order is
shape-insensitive across the skinny range: the e5m2 TT pick is index
1274 at all three M=1 shapes, the e4m3 TT pick is 9327 at both, and the
fast family members sit at heuristic ranks 5–18. The top-ranked TT
kernel is simply a poor skinny-shape kernel, and the ranking does not
adapt until shapes grow (at 512×4096×6656 the pick moves to 9336 and is
still 5.76× off). Same root disease as W2 — static ranking, healthy
candidate generation — but orientation-local: the TT family's table
order was evidently never tuned at skinny shapes.

## ADDED ITEM — 2:4 sparse WMMA (SWMMAC) on gfx1201 (Grok's signatures, relayed by Cory Jan 1, 2027, ~11:05 AM) — CONFIRMED, all 11 variants, verdict shape (a)

Claim under test: gfx12 has 2:4-sparse WMMA builtins spelled WITHOUT the
`_gfx12` suffix and with a trailing sparsity-metadata `index` argument
(11 signatures supplied verbatim). Session 1's companion attempt probed
names via `__has_builtin` and reported none existed; this session tested
with real compiles. Evidence: jobs 20270101-110751/110809-why2-swmma-probe
(__has_builtin + per-variant hipcc compiles), 20270101-110828/110846/
110900/110913-why2-swmma-diag* (disassembly pathfinding),
20270101-111026→111041-why2-swmma-main (correctness + throughput),
20270101-111111/111129-why2-swmma-fetch* (dense f16 counterpart),
20270101-111139-why2-swmma-census (per-variant instruction census).
Toolchain: ROCm 7.2.4 clang/hipcc, gfx1201. Raw: PC ~/why-phase/swmma/.

**Verdict: the claim is TRUE on this stack, for every variant.** All
three gates pass, all 11 variants:
1. **Compiles.** Every signature builds for gfx1201 exactly as Grok
   spelled it: f32_16x16x32 over f16 / bf16, f16 and bf16 accumulations,
   i32 over iu8 and iu4 (16x16x32 and 16x16x64), and the four fp8/bf8
   pairings (fp8=e4m3, bf8=e5m2). The device-pass `__has_builtin` probe
   also answers HAS for all 11 names.
2. **Instruction present.** Each variant's device assembly contains
   exactly one real sparse instruction — v_swmmac_f32_16x16x32_f16,
   v_swmmac_f32_16x16x32_bf16, v_swmmac_f16_16x16x32_f16,
   v_swmmac_bf16_16x16x32_bf16, v_swmmac_i32_16x16x32_iu8,
   v_swmmac_i32_16x16x32_iu4, v_swmmac_i32_16x16x64_iu4,
   v_swmmac_f32_16x16x32_fp8_fp8 / _fp8_bf8 / _bf8_fp8 / _bf8_bf8
   (spelled v_swmmac_* in the assembly). Census via --save-temps .s
   files — the reliable disassembly path on this stack (the fatbin
   unbundler cannot find its bundles under either target spelling;
   session 1's INT4 disassembly evidently came through a path that did
   not reproduce here, and the .s route is now the house method).
3. **Correct.** Layout-free constant-fill checks (uniform compressed A
   value a, uniform dense B value b, so every C element must equal
   (K/2)·a·b + C0 — the 2:4 kept count): exact on every arm of every
   variant, min == max over all 256 outputs throughout. Arms include
   (1,1,0)→16, (3,2,0)→96, C0 accumulation (→23), zero-operand arms
   (→C0 exactly), iu8 (200,2,0)→6400, iu4 (15,15,0)→3600 (K=32) and
   →7200 (K=64), and signed arms (sa/sb): (−1,−1)→16·(+1) and
   (−1,15)→−240 for both iu8 and iu4. The index argument demonstrably
   steers selection: with A uniform and B filled with per-element
   codes, changing only the index constant changed all 256 outputs
   (0x44444444 vs 0xEEEEEEEE and vs 0x88888888 arms). Every index
   constant tried (including 0x00000000 and 0xFFFFFFFF) yields exactly
   the K/2 kept count under uniform fill — as expected, since any
   2-per-group selection sums identically on uniform operands; the
   exact nibble-to-position encoding and the fragment layout were NOT
   mapped (not needed for this verdict; named here as the remaining
   unknown if a production sparse kernel is ever built).

**Throughput (matrix TOPS, register-resident dependent-chain issue-rate
bounds — same rig and caveats as session 1's INT4 numbers; kept
separate from shader-core packed-dot Gelem/s):** sparse ops issue at
roughly the dense op rate while covering twice the K span, so effective
(full-K) TOPS ≈ 2× the dense counterpart at the same span class:
- f16 sparse 5.9 Gops/s → **97.3 effective TOPS** (48.6 kept-only) vs
  dense f16 16x16x16 measured today in the same rig: 6.1 Gops/s,
  49.9 TOPS. (Dense f16 WMMA on gfx12 is a K=16 op — clang itself
  suggested the 16x16x16 name when the 16x16x32 name was tried.)
- iu8 sparse **211.5 effective TOPS** (105.8 kept) vs session 1's dense
  iu8 (K=16) 186.1 TOPS.
- iu4 sparse K=32 **236.3 effective TOPS**; iu4 sparse K=64 **416.1
  effective TOPS** (208.0 kept) — the fastest matrix rate measured on
  this card, above dense iu4's 370.4 (session 1).
- fp8/bf8 sparse (fp8_fp8 measured) **192.8 effective TOPS**.

**Scope.** gfx1201 + ROCm 7.2.4 toolchain, wave32. Library exposure:
NONE at the wrapper level — rocWMMA 7.2.4 headers contain zero swmma
mentions (grep over /opt/rocm/include/rocwmma/), and no hipBLASLt path
exists in our record; raw builtin only, exactly parallel to INT4 WMMA.

**Correction to session 1 (entered plainly, per the house standard).**
Session 1's SWMMAC entry reported the sparse builtins as not existing
in this toolchain. That was a probe artifact: the `__has_builtin` sweep
read the host-pass side of the preprocessor output (the -E output
carries a NO line from the host pass and a HAS line from the device
pass for every name; the recon kept the NO). With Grok's spellings the
device pass answers HAS for all 11, and real compiles + assembly +
execution confirm all 11. Session 1's entry stands in this log as
written; this entry supersedes its verdict.

**Session-2 incident disclosure (so far).** The SWMMAC probe job's
first stage-2 run reported all 11 compiles as FAIL — the probe sources
had no `main()`, so every build died at host link (undefined symbol:
main) without testing the builtins at all. Caught because the failure
mode was identical across variants and unrelated to the device pass;
fixed by adding a trivial main and rerun. No results were harmed — the
failed run is in the record above as jobs 20270101-110751 (fail) →
20270101-110809 (rerun). Two further build failures in the main job
(hipcc output truncated by head -30 hiding the real error; then
c++11-narrowing errors in the job's own index-sweep array) were
harness-side, fixed, and rerun; all correctness numbers come from the
final build.

## W4 — FP32 NN batch cliff at exactly B=139,776 — CLOSED (better path + scope + mechanism)

Evidence: jobs 20270101-111324-why2-batch-build (new tool: batchbench,
PC ~/why-phase/batchbench — strided-batched hipBLASLt bench with bsweep /
bpick modes; session 1's whybench had no batched mode),
20270101-111336-why2-w4-cliff, 20270101-111409-why2-fetch-w4. PC
~/fp8-2000-run-out/why2_w4.json. Shape: FP32 NN 16×1×3 batched.

**What's better.** There is no threshold to aim for. Per-GEMM cost on the
generic pick falls gently and monotonically with B (0.0129 µs at 65,536 →
0.0097 at 262,144), so batch tiny GEMMs as large as convenient — and do
not chase B=139,776 unless your problem is literally FP32 NN 16×1×3, the
one tuple with a tuned entry waiting there. If it is, the tuned entry is
worth ~3.5–4× (wave-2's 0.0025 µs/GEMM; 0.00258 in today's bsweep).

**Scope.** The flip exists ONLY at the exact tuple (FP32, NN, M=16, N=1,
K=3, B=139776) on this build: six neighbour shapes (32×1×3, 16×2×3,
16×1×4, 8×1×3, 16×1×6, 24×1×3) and two other dtypes (FP16, BF16) at the
same shape show no pick change at that B, and at B=139,777 the pick is
already back to the generic 13894. Workspace is not part of the key
(the ws=0 arm is identical; every candidate here declares 0 workspace).
Correctness is exact (rel-L2 = 0) on every arm including the tuned one.

**Mechanism (established).** The heuristic consults a tuned-solutions
table keyed on the FULL problem tuple, batch count included. Solution
13861 is ENTIRELY ABSENT from the returned candidate list at B=139,775
and B=65,536; at exactly B=139,776 it appears at rank 0. Nothing in tile
or workspace arithmetic derives 139,776 — it is an arbitrary workload
constant (the same count appears in upstream issue #14828's table
because a real prefill workload's batch was measured there; wave-2's
record ties the entry to that tuning). The "cliff" is a single-point
exact-key match, not a threshold — B−1 and B+1 both miss the key, which
is why the number factored against nothing.

## W26 — batched per-GEMM time non-monotone in B (session-7 #554) — CLOSED (better path + scope + mechanism)

Evidence: jobs 20270101-111427-why2-w26-batch (batchbench bpick,
want=12, per-candidate timing at 18 batch counts),
20270101-111508-why2-fetch-w26 (per-candidate curves),
20270101-111526-why2-w26-edge (B = 65/72/80 boundary pin). PC
~/fp8-2000-run-out/why2_w26.json. Shape: e4m3 TN 128×128×4096 batched;
correctness exact (rel-L2 = 0) at every B.

**What's better.** Time candidates per B, or chunk the batch so the
operand footprint stays cache-resident: at this shape the per-batch
operand footprint is 1 MiB, so B ≤ 64 keeps A+B inside the 64 MB
Infinity Cache and the pick costs 1.645 µs/GEMM (best ~1.31). At B=128
the pick costs 5.813 µs/GEMM while the best candidate at the same B
costs 2.187 — a 2.66× self-inflicted penalty for taking the pick in the
hump zone.

**Scope.** This shape and build for the exact numbers; the structure
generalises by footprint, not by B: the effect tracks (batch ×
per-batch operand bytes) against the 64 MB Infinity Cache, so the B at
which it bites moves with shape size. #554's pick series (1.87 µs at
B=34, 5.45 at B=100, 2.48 at B=2000) reproduces today within
measurement-construction variance (1.71 / 4.60 / 2.64), and the pick
churn reproduces index-for-index: 9583 → 9576 → 9587 → 9564 → 9573
settling at B=89.

**Mechanism (established to the depth the boundary needs).** Two
stacked effects, neither of them heuristic noise. (1) A shared,
progressive rise in every timed candidate's per-GEMM time once the
batched operand footprint passes the 64 MB Infinity Cache: flat through
B=64 (64 MiB), rising from B=65 (65 MiB) onward in proportion to the
overshoot — cache-capacity misses, gradual, not a strategy switch.
9564/9565/9582 plateau at ~1.9–2.3 µs. (2) The pick-to-be, solution
9573, has its own deep hump on top of that rise: its per-GEMM time
climbs 1.645 µs (B=64) → 3.358 (89) → 5.813 (128), then recovers to
2.635 at B=2000 even though the footprint there is 2 GB — recovery with
growing B at fixed spill is latency hiding (more independent work per
launch), so 9573's tile schedule is at its worst exactly in the
moderate-B spilled regime. The heuristic then compounds it: it switches
the pick to 9573 at exactly B=89, inside the hump, which is why the
pick's series (all #554 measured) shows the full swing while the
best-candidate series declines monotonically (12.6 → 1.93 µs, no hump).

## W9 — mixed e4m3×e5m2 error "set by the worse operand" — CLOSED (better path + scope + mechanism; hypothesis disproven)

Evidence: jobs/why2_w9_vm.py + why2_w9_results.json (VM-side, campaign
bulk lane — proven identical to the exact fp8ref on finite values,
#1888; float64 accumulation). Synthetic grid-alignment experiment:
operand streams constructed random / on the e4m3 grid / on the e5m2
grid / at e4m3 cell midpoints, crossed with all four format pairings;
dot products (K=1024, 1500 trials per cell) against the first-order
independent-error prediction built from the SAME realized operand
errors (R = measured / predicted).

**What's better.** Budget mixed-format GEMM error as independent
quadrature of the two operand errors — on realistic streams it
predicts the mixed number to ~1% (predicted 0.0576 vs measured 0.0578;
the construction reproduces the Hammer's own trio first: 0.0371 /
0.0743 / 0.0578 against the Hammer's 0.037 / 0.074 / 0.059). There is
no mixed-format penalty or bonus to budget. To move a mixed error, cut
the WORSE operand's error: quadrature is dominated by it (halving the
e4m3 side's error would move the mixed figure 0.0578 → ~0.054; halving
the e5m2 side's → ~0.037).

**Scope.** Random/realistic value streams in the formats' normal
ranges — the Hammer's regime. One boundary measured: in the saturation
regime (operands beyond the other format's range, from the on52-grid
construction), the two error contributions correlate at +0.9995
through identical clamping and R drops to 0.71 — decorrelation dies
there too, for the opposite reason. Grid-aligned constructions
(on-grid, cell-midpoint streams) otherwise behave identically to
random streams (R = 0.99–1.03), including a nested-grid curiosity: at
e4m3 cell midpoints all four pairings give the identical dot error
(0.06199, R = 0.998).

**Mechanism (established).** "Grid decorrelation" is disproven as the
explanation: there is no correlation to decorrelate. The two
first-order error contributions to a two-operand product (eA·B and
A·eB) are empirically independent — correlation ≈ 0.000–0.007 — for
same-format and mixed pairings alike, and measured dot errors match
the independent prediction at R = 0.96–1.02 in every non-degenerate
cell. W34's anti-correlation (ρ = −0.25) is real but is a property of
ONE value read through two formats; a GEMM's operands are different
values, so it never enters the product. The mixed error landing
"symmetrically" between the pure errors is quadrature dominance:
sqrt(0.0265² + 0.0528²) is necessarily much closer to the larger term.
