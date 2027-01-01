# FP8-2000 — STATE family (#551–650), session 7, Jan 1, 2027

Lanes: raw hipBLASLt via fp8bench + statebench (new session-7 harness:
`~/fp8-state/statebench` on the PC, source assembled from fp8bench.cpp +
statebench_modes.inc), torch 2.11.0+rocm7.2 `_scaled_mm` (tensor scales),
Triton. All on the RX 9070 XT (gfx1201), ROCm 7.2.4, Linux boot. #551 and
#560 were already ANSWERED before this session and were not re-run.
Raw data: `~/fp8-2000-run-out/state_bench1.json`, `state_torch1.json`,
`state_torch2.json`, `state_torch3a.json`, `state_torch3b.json` on the PC.

**The family headline:** on this stack FP8 GEMM picks are *stateless*. The
pick is a pure function of (shape, format, layout, batch, library build) —
not of workspace (every FP8 pick on the panel declares 0 workspace bytes),
stream, handle, history, neighbours, memory pressure, or process company.
Everything stateful lives at the edges: a ~225–240 ms first-call candidate
benchmarking spike per process, a ~5 ms first-concurrent-use cost for a
fresh stream pair, and a 15.6× penalty for hipMalloc-per-call workspace
handling. Details per idea below.

### #552
**Q:** Does the FP8 batch cliff move when workspace is enlarged, with verdict as cliff batch count at several workspace sizes for the same shape?
**Verdict:** There is no cliff to move. On 16×1×3 the pick (9579) is constant
at B = 1…200,000 for workspace caps 0, 32 and 256 MB, and per-GEMM time
falls smoothly (19.44 µs at B=1 → 0.0026 µs at B=200,000) with no step at
the FP32 cliff batch 139,776. On 128×128×4096 the pick changes with B
(see #553/#554) identically at caps 0/32/256 MB. Workspace size moves
nothing at any batch count.

### #553
**Q:** Does the FP8 batch cliff move when the shape grows, with verdict as cliff batch count tracked across a shape family?
**Verdict:** No cliff anywhere; the pick's first change with batch is
shape-dependent: 16×1×3 never changes (B to 200,000); 128×128×4096 first
changes at B=3 (9583 → 9576, fine ladder in #554) and settles at B=89;
512×512×512 first changes at B=10 (9587 → 9572, then 9570 from B=100);
1024×1024×1024 first changes at B=10 (9564 → 9570); 2048×2048×4096 never
changes (9570, B to 50). Per-GEMM time improves monotonically with B on
every shape except the 128×128×4096 hump in #554.

### #554
**Q:** Is the FP8 batch pick change a smooth slowdown or a sudden step, with verdict as per-batch time curve shape around the cliff?
**Verdict:** Neither smooth nor a single step — a churn zone plus a hump.
Fine ladder on 128×128×4096 (batchws): picks at B=1,2: 9583; B=3: 9576;
B=5,8: 9587; B=13: 9564; B=21: 9575; B=34,55: 9564; B≥89: 9573 (six picks
across B=1…89 — the batched heuristic's internal timing is noise-dominated
at small total work). Per-GEMM time of the pick falls 13.17 µs (B=1) to a
local minimum 1.87 µs (B=34), RISES to 5.45 µs at B=100 after the pick
settles on 9573, then falls again to 2.48 µs (B=2000) — a real
non-monotone hump straddling the pick transition. Mechanism not
established (per-candidate times at each B not captured) → WHY-OWED W26.

### #555
**Q:** Does batched FP8 beat the same work as a loop of single GEMMs beyond a certain batch count, with verdict as the crossover batch count and speed ratio there?
**Verdict:** There is no positive crossover — batched wins from B=1.
128×128×4096: single GEMM 13.83 µs vs batched B=1 per-GEMM 13.17 µs, and
batched pulls away immediately (B=100: 4.66 µs). 512×512×512: single
15.29 µs vs batched B=1 15.15 µs, B=10 already 3.73 µs per GEMM. A loop of
singles only wins when shapes differ and batching is impossible.

### #556
**Q:** Does a batch of mixed shapes grouped into one FP8 call beat separate calls per shape, with verdict as total time for grouped versus separate?
**Verdict:** NOT-RUNNABLE on this stack — the grouped call does not exist.
torch `_scaled_mm` rejects 3-D input outright ("RuntimeError: mat1 must
be a matrix"), so there is no batched FP8 in the torch lane at all, and
hipBLASLt batched matmul requires one uniform (M,N,K) for all batch
items. The padded-to-common-shape grouped form therefore has no entry
point in either lane. Missing piece: a mixed-shape grouped FP8 GEMM API.

### #557
**Q:** Does uneven batch where one matrix is much larger than the rest waste the batched FP8 kernel, with verdict as total time versus splitting the large one out?
**Verdict:** NOT-RUNNABLE as posed — same missing piece as #556. A
hipBLASLt batched call fixes one (M,N,K) for every batch item, so an
uneven batch cannot be expressed as a call; the waste question cannot
arise in this API. Splitting the large one out is not an optimisation
here, it is the only form available.

### #558
**Q:** Does workspace size change the FP8 pick in steps or smoothly, with verdict as pick and time at finely spaced workspace sizes around each step?
**Verdict:** Neither — the pick is workspace-flat. At caps 0, 1, 2, 4, 8,
16, 32, 64, 128, 256 MB the pick and time are constant on all three panel
shapes (512³: 9587, 0.0153 ms; 2048×2048×4096: 9570, ~0.209 ms;
256×256×2048: 9576, ~0.0119 ms). The heuristic does return candidates
with nonzero workspace on some shapes (256×256×2048: 512 KB and 1 MB
candidates; 1×6656×4096: 832 KB), but no candidate that needs workspace
ever wins, so there are no steps to find on the pick path.

### #559
**Q:** Does FP8 need less workspace than BF16 to reach its best kernel on the same shape, with verdict as the workspace where each format first reaches its fastest pick?
**Verdict:** Tie at zero. Both formats reach their fastest pick at a
workspace cap of 0 bytes on both panel shapes (FP8 512³: 9587 at
0.0154 ms; BF16 512³: 5831 at 0.0146 ms; FP8 2048×2048×4096: 9570 at
0.208 ms; BF16: 5834 at ~0.44 ms) and neither pick changes at any larger
cap. On this library build the workspace-to-fastest question is empty
for both formats.

### #561
**Q:** Does giving zero workspace force an FP8 fallback kernel or an error, with verdict as outcome and speed at zero workspace per lane?
**Verdict:** No fallback, no error, no cost. Raw lane: cap 0 returns the
same 16 candidates and the identical pick at the identical speed on
512³, 2048×2048×4096 and BF16 512³ (the picks declare 0 workspace, so
zero is their native state). Torch lane: workspace is library-internal,
not user-controlled; calls run normally. Triton lane: kernels take no
workspace argument by design. Nothing degrades in any lane.

### #562
**Q:** Does giving far more workspace than requested change the FP8 pick anyway, with verdict as pick and speed at requested size versus double and ten times that size?
**Verdict:** No. Requested size is 0 bytes on the panel; caps of 1 MB
(∞×), 2 MB and 10 MB return the identical pick at the identical speed
(512³: 9587, 0.01532/0.01531/0.01534 ms; 2048×2048×4096: 9570,
0.2075/0.2086/0.2144 ms). Excess workspace is ignored.

### #563
**Q:** Does reusing the same workspace buffer across consecutive FP8 calls beat allocating a fresh one each call, with verdict as total time for both patterns over many calls?
**Verdict:** Reuse wins by 15.6× over true fresh allocation — but the
buffer itself is decorative. At 2048×2048×4096 (200 calls, wall per
call): shared persistent buffer 0.2071 ms; hipMalloc+hipFree around
every call 3.2408 ms; rotating pre-allocated buffers (fresh address, no
driver call) 0.1323 ms (a queueing artefact of the loop — the pick's
reported workspace is 0, so no arm's buffer is ever read or written by
the kernel). The entire effect is allocation strategy: never hipMalloc
per call.

### #564
**Q:** Does reusing a workspace that still holds data from a previous different-shape FP8 call change results, with verdict as correctness with dirty versus zeroed workspace?
**Verdict:** No effect. With the workspace buffer pre-filled with NaN
bit patterns, random bytes, or a previous different-shape call's
leftovers, outputs are bitwise identical to the zeroed-workspace
reference on 512³ and 2048×2048×4096 (rel 0.0, run status 0). Consistent
with #558: the FP8 picks do not touch the workspace buffer at all.

### #565
**Q:** Does sharing one workspace between two streams running FP8 GEMMs corrupt results or serialize them, with verdict as correctness and total time for shared versus separate workspaces?
**Verdict:** Neither corruption nor serialisation. Shared vs separate
workspace: both streams' outputs bitwise equal to their solo references
on 1024³ and 2048×2048×4096; concurrent wall vs sum of solos: 0.0741 vs
0.0956 ms (1024³, shared), 0.4890 vs 0.4944 ms (2048×2048×4096, shared)
— separate-workspace arms are the same within noise (0.0722/0.4832 ms).
The workspace is unused (0 bytes), so sharing is trivially safe here.

### #566
**Q:** Does the workspace requirement reported before the call match the workspace actually used, with verdict as reported versus peak-used bytes measured during the call?
**Verdict:** Match at zero. Reported workspace = 0 bytes for every FP8
pick on the panel; the functional minimum (largest candidate available
below the reported size — none exists; the pick runs with a 0-byte
workspace argument) is also 0; and the canary test (#628) shows the
kernel writes nothing into an attached buffer. Reported = used = 0.
No hidden workspace consumption on this panel.

### #567
**Q:** Do two FP8 GEMMs on separate streams run truly concurrently or serialize on the 9070 XT, with verdict as combined time versus the sum of solo times?
**Verdict:** They overlap but gain nothing at saturation — and fresh
streams carry a trap. Pre-created streams, two 2048×2048×4096 GEMMs:
0.562 ms combined vs 0.520 ms for the same two serialised on one stream
(solo 0.296 ms each): the GEMM saturates the GPU, so concurrency adds
~8%, not parallelism. BUT with a fresh stream pair created per
repetition the same work costs 5.36 ms (10.1 ms in the first lab's
construction) while stream creation alone costs 0.003 ms and a fresh
stream's solo first GEMM is normal (0.276 ms) — the ~5 ms cost attaches
specifically to the first *concurrent* use of newly created streams.
Mechanism not established → WHY-OWED W27. Practical rule: pre-create
streams.

### #568
**Q:** Does concurrent FP8 GEMM throughput scale with the number of streams up to a clear ceiling, with verdict as total throughput at one through eight streams and the ceiling point?
**Verdict:** The ceiling is one stream. 64 small (512³) GEMMs spread
round-robin: 1 stream 68,829 GEMM/s; 2 streams 66,959; 4 streams
63,723; 8 streams 58,326 (−15%). At launch-bound sizes more streams
only add launch contention; no stream count beats one.

### #569
**Q:** Does a large FP8 GEMM on one stream starve small FP8 GEMMs on other streams, with verdict as small-GEMM latency with and without the large one running?
**Verdict:** Yes, by resource saturation, not by priority. Small 512³
GEMM: solo 0.0183 ms. With four K=32768 GEMMs queued on another stream,
the small GEMM's event window stretches to 0.132 ms (7×) and its wall
latency to ~1.07–1.11 ms across the chain (first rep 2.12/2.04 ms
includes the fresh-stream cost of #567). The small kernel waits for
compute, not for permission.

### #570
**Q:** Do concurrent FP8 GEMMs on different streams ever produce different numerics than the same GEMMs run alone, with verdict as bitwise or error comparison between concurrent and solo runs?
**Verdict:** Never in 20 rounds. Two streams, distinct inputs, 1024³:
0 mismatch rounds, max rel difference 0.0 — concurrent outputs are
bitwise identical to solo outputs.

### #571
**Q:** Does stream priority change FP8 GEMM completion order or speed under contention, with verdict as per-stream time at high versus low priority?
**Verdict:** No measurable effect. Device priority range is 3 levels
(greatest −1 … least +1). torch honours a −1 request (verified via
hipStreamGetPriority) but silently clamps a +1 request to 0. With
pre-warmed streams, short GEMMs under a long-GEMM chain measure
0.0993–0.1011 ms on the high-priority stream vs 0.0940–0.0958 ms on
the default-priority stream — high priority is, if anything, ~5%
slower (noise-level). (The first lab's 2.12 ms "high priority" arm was
the #567 fresh-stream artefact hitting the first arm run; the warmed
redo is the verdict.) Priorities do not buy FP8 anything on this stack.

### #572
**Q:** Does launching FP8 GEMMs in a different stream order change which one gets the fast kernel under memory pressure, with verdict as per-call pick for each launch order?
**Verdict:** No. With 70% of VRAM held by a filler allocation, the
profiler shows the identical kernel for each shape in both launch
orders (512³ → the MT64x64x64 FP8 kernel; 1024³ → MT128x128x64) in
XY and YX order alike. Launch order under pressure changes nothing.

### #573
**Q:** Does an event dependency between streams change FP8 pick or only timing, with verdict as pick and time with and without the event wait?
**Verdict:** Only timing, and only by construction. 10+10 GEMMs of
1024³: dependent (stream B waits on A's event) wall 0.672 ms ≈ serial
(20 × 0.0358 = 0.715 ms); independent streams overlap partially at
0.519 ms. The event wait serialises exactly as asked; kernel choice is
not involved (same shape, same kernel throughout).

### #574
**Q:** Does the first FP8 call in a fresh process pay a one-time cost that later calls do not, with verdict as first-call time versus steady-state time per lane?
**Verdict:** Yes — the largest single number in the family. Torch lane,
fresh process (512³): import 0.558 s; first call 224.7 ms event time;
then 0.146, 0.021, steady 0.0187 ms. Raw lane, fresh process: heuristic
call ~36–37 ms at every shape plus first-run wall ~5 ms vs steady
0.0074–0.209 ms. The spike is the library's first-use candidate
benchmarking/module load, paid once per process per lane.

### #575
**Q:** Does the first FP8 call for each new shape pay a separate warm-up cost even in a warm process, with verdict as first-versus-second call time per shape?
**Verdict:** Yes, a small one — two tiers. In a warm process, six fresh
shapes: first calls 0.070–0.121 ms vs second 0.021–0.044 ms vs steady
0.017–0.042 ms (first-call premium ≈ 2–3.5× steady, ~0.03–0.08 ms
absolute). (The panel's first shape additionally paid the 238.6 ms
process-level spike of #574.) Per-shape benchmarking is real but
cheap; the process-level spike is the expensive tier.

### #576
**Q:** Does the first FP8 call for each new orientation pay its own warm-up cost, with verdict as first-call penalty per orientation in a warm process?
**Verdict:** Yes, per orientation, in both lanes. Triton (warm process,
each orientation constexpr variant compiles separately): first calls
331 ms (first variant in process), then 65–103 ms per new variant;
steady 0.0180–0.0239 ms with orientation itself ~free (TA arms
0.022–0.024 vs non-TA 0.018–0.019). Raw lane (fresh process per
orientation): heuristic ~36 ms for NN/NT/TN but 43.8 ms for TT, and
first-run wall 2.9–5.0 ms for NN/NT/TN vs 43.4 ms for TT — TT's first
launch pays ~10× the others. Picks are orientation-specific (512³:
NN 9322, NT 9278, TN 9587, TT 9450).

### #577
**Q:** Does Triton FP8 pay JIT compile time on the first call per shape and tile config, with verdict as compile time and how it is keyed across shapes?
**Verdict:** Keyed on constexpr config, not on shape. First call with a
config: (in a warm process) 0.039 ms when the config was already
compiled by an earlier cell; new shape with the same config (768×512×512):
0.0319 ms — no recompile; new K with the same config: 0.0240 ms — no
recompile (K is a runtime loop bound); new tile config
(BM/BN/BK 128/128/32): 101.9 ms — full recompile; returning to the
first config: 0.133 ms (in-process cache hit). Compile cost ~100 ms
per distinct (BM, BN, BK, TA, TB) key.

### #578
**Q:** Does a warm Triton cache in one process carry into a new process through the on-disk cache, with verdict as first-call time with cold versus warm disk cache?
**Verdict:** Partially. First-call wall in a fresh process (same 512³
kernel): cold cache dir 451 ms; warm dir, first run 408 ms; warm dir,
second run 189 ms. The on-disk cache eventually saves ~58% of the
first-call cost, but the first run against a warm dir barely improves
on cold — a large fixed cost (runtime setup + module load) is not
cacheable, and the cache appears to need one full run to become
effective.

### #579
**Q:** Does hipBLASLt heuristic search on first use of a shape cost more than the GEMM itself for small FP8 shapes, with verdict as first-call overhead ratio across shape sizes?
**Verdict:** By orders of magnitude. Raw lane, fresh process:
heuristic wall ~36.9 ms + first-run 5.1 ms vs steady GEMM time —
128³: steady 0.0074 ms → overhead ≈ 5,700× the GEMM; 512³: 0.0153 ms
→ ≈ 2,700×; 2048×2048×4096: 0.209 ms → ≈ 200×. Heuristic wall time is
nearly shape-independent (~37 ms); the ratio is set by how small the
GEMM is.

### #580
**Q:** Does pre-warming with a dummy FP8 call remove the first-real-call penalty in each lane, with verdict as real-call time with and without pre-warm?
**Verdict:** Only a same-shape pre-warm works. Torch lane: target shape
first call with no pre-warm 0.0661 ms; a different shape's first call
after a dummy call on a third shape: 0.0556 ms, still ~2× its own
second call (0.0287 ms) and steady (0.0236 ms). The dummy absorbs the
process-level tier (#574) but each shape keeps its own per-shape
premium (#575). Pre-warm with the exact shape, or not at all.

### #581
**Q:** Does allocator state change FP8 speed when buffers come from a caching allocator versus fresh allocations, with verdict as time for cached versus fresh buffers at the same shape?
**Verdict:** The GEMM doesn't care; the host side does. 1024³ with
cached buffers: 0.0354 ms. Building fresh operands each call
(allocate + generate + cast): 0.2259 ms per call — 6.4×, but that arm
includes data generation, so it is an upper bound on pure allocation
cost. A full allocate→GEMM→empty_cache cycle costs 0.351 ms wall.
Kernel time itself is allocator-independent (see #582/#599).

### #582
**Q:** Does a fragmented allocator change FP8 kernel pick through buffer addresses it hands out, with verdict as pick and speed before and after deliberate fragmentation?
**Verdict:** No. After allocating 120 × 8 MiB blocks and freeing every
other one, the 1024³ GEMM runs the identical kernel at 0.0353 ms vs
0.0356 ms clean; operand addresses remain 512-byte aligned in both
states (a_ptr mod 512 = 0). Fragmentation changes neither pick nor
speed.

### #583
**Q:** Does freeing and reallocating FP8 buffers between calls change speed through address changes, with verdict as time spread across reallocation rounds?
**Verdict:** No. 30 rounds of alloc→GEMM→free with varying K: the
allocator recycles aggressively (only 3 distinct A addresses across
all 30 rounds) and per-round times show no trend (first five
0.033–0.052 ms, last five 0.028–0.049 ms — same spread). Address
churn is a non-event because there is barely any churn.

### #584
**Q:** Does allocation size rounding in the caching allocator change FP8 alignment and therefore speed, with verdict as speed for request sizes that round to different alignments?
**Verdict:** Alignment is a non-issue at every level. torch storages
report exactly the requested bytes (1000→1000, 1025→1025,
100000→100000 — rounding is internal to allocator blocks, bases stay
512-aligned), and the kernel itself tolerates any operand alignment:
a B operand viewed at byte offsets 0, 1, 2, 4, 8, 16, 256 all run
correctly (rel 0.0) at the same speed (0.0186–0.0194 ms). No rounding
choice can change FP8 behaviour.

### #585
**Q:** Does capturing an FP8 GEMM in a HIP graph work in each lane, with verdict as capture success and replay time versus direct launch?
**Verdict:** Capture works everywhere; replay is SLOWER than direct
for a single GEMM. Raw lane: capture succeeds in global, thread and
relaxed modes (1 node, replay rel 0.0 vs the FP64 reference); replay
0.053–0.059 ms vs direct 0.0154 ms. Torch lane: torch.cuda.graph
captures _scaled_mm cleanly; replay 0.0209 ms vs direct 0.0148 ms.
Graphs tax, not reward, a one-GEMM graph on this stack (see #634).

### #586
**Q:** Does HIP graph replay of an FP8 GEMM keep the same kernel pick as direct launch, with verdict as kernel name and time for replay versus direct?
**Verdict:** Yes — the graph freezes the pick by construction, batched
included. The captured node IS the heuristic's chosen algorithm
(512³: index 9587 in capture and direct alike); replay reproduces the
direct result bitwise (raw batched arm: B=16 at 128×128×4096, 1 node,
replay bitwise vs the direct batched run, rel 0). Torch arm: a graph
holding 8 sequential FP8 GEMMs replays with all 8 outputs bitwise
equal to direct calls. Replay time is the #585 tax.

### #587
**Q:** Does changing the input data without changing pointers require graph re-capture for FP8, with verdict as correctness of replay after in-place data updates?
**Verdict:** No re-capture needed. After copying entirely new input
data into the graph's static tensors in place, replay produces the
new correct result bitwise (mutated_replay_rel 0.0, bitwise equal to
a direct call on the new data). Pointers are the contract; data is
free.

### #588
**Q:** Does a graph containing mixed FP8 and BF16 GEMMs replay correctly, with verdict as per-node correctness and total replay time versus un-graphed?
**Verdict:** Yes. A torch graph chaining an FP8 _scaled_mm into a
BF16 matmul replays with the FP8 node's output bitwise equal to its
direct result and the chained output matching the un-graphed
computation (the only difference is the deliberate BF16 cast between
nodes). Per-node correctness holds; replay carries the single-GEMM
graph tax of #585.

### #589
**Q:** Does graph capture fail or fall back when the FP8 call uses workspace, with verdict as capture outcome with workspace sizes zero, small and large?
**Verdict:** Capture succeeds at workspace caps 0, 32 and 256 MB in
all three capture modes — with the caveat that the FP8 pick's declared
workspace is 0 bytes, so capture never actually has to carry a
workspace-using FP8 kernel on this panel. No failure or fallback is
observable because the precondition (an FP8 kernel that uses
workspace) does not occur here.

### #590
**Q:** Does a persistent FP8 kernel that keeps tiles resident beat repeated launches for a stream of small GEMMs, with verdict as total time for persistent versus launched versions?
**Verdict:** By 31.6×. 64 batched 128×128×128 FP8 GEMMs in Triton:
64 separate launches 0.7014 ms vs one persistent launch (64 programs
looping over work items) 0.0222 ms. Outputs bitwise identical between
arms and matching torch (rel 8.4e-8). At small sizes the launch is the
entire cost; persistence deletes it. The single biggest speed lever
measured in the family.

### #591
**Q:** Does keeping FP8 weights resident in cache across calls help the next call, with verdict as second-call time when the same B is reused versus a cold B of the same shape?
**Verdict:** Barely — residency is worth a few percent, eviction costs
~7%. At 1024×2048×4096 (B = 8 MiB): same-B series settles at
0.188 ms; rotating among 16 B tensors (128 MiB working set) settles
at 0.193 ms — no measurable residency premium; after a 160 MiB
cache-thrashing write between calls, the next call runs 0.199–0.218 ms
vs the ~0.188–0.204 matched-position range, ≈ +6–8% for one call.
Cache state is a small effect on this card (64 MB Infinity Cache
absorbs the rotating set).

### #592
**Q:** Does interleaving BF16 GEMMs between FP8 GEMMs on one stream slow the FP8 calls, with verdict as FP8 time alone versus interleaved at several mix ratios?
**Verdict:** No. FP8 512³ call time: alone 0.01816 ms; with 1 BF16
GEMM between FP8 calls 0.01832 ms; with 4 between 0.01816 ms. The
reverse direction is equally flat (BF16 alone 0.02132 ms vs 0.02160 ms
with FP8 between). No interleave tax at any ratio tested.

### #593
**Q:** Does interleaving FP8 and BF16 work on one stream change either format pick, with verdict as picks for pure versus interleaved sequences?
**Verdict:** No. Raw lane, 512³: alternating e4m3/bf16 pick queries
return 9587/5831 every time — identical to the pure sequences (six
each, constant). Format neighbours do not contaminate picks.

### #594
**Q:** Does a BF16 call between two identical FP8 calls reset any FP8 warm state, with verdict as second FP8 call time with and without the BF16 call in between?
**Verdict:** No reset. Second FP8 call: after a BF16 call 0.01812 ms;
after an FP8 call 0.01852 ms — the BF16-separated call is, if
anything, marginally faster (noise). Whatever warm state exists is
not format-scoped.

### #595
**Q:** Does running an FP8 GEMM after a large BF16 GEMM suffer from cache eviction, with verdict as FP8 time after BF16 work versus after idle at matched gaps?
**Verdict:** The apparent 13× slowdown is a measurement artefact, not
eviction. First measurement: FP8 call after 10 × 4096³ BF16 GEMMs
reads 0.269–0.280 ms (vs steady 0.0208 ms) on reps 2–5, while
after-idle reads 0.023–0.031 ms. Diagnostic redo: with an explicit
synchronise after the BF16 burst, the first FP8 call reads
0.0216–0.0345 ms — normal; without the sync it reads 0.268–0.284 ms
consistently. The inflation exists only when the timed call is
enqueued behind unfinished work; the event window absorbs queue time
on this stack. No durable post-BF16 penalty exists (the residual
question of exactly how the event window inflates is WHY-OWED W29).

### #596
**Q:** Do two library handles used alternately for FP8 keep separate warm state, with verdict as call time when alternating handles versus using one handle?
**Verdict:** Warm state is not per-handle. Handle 1 first call
4.706 ms (512³, includes the process-level spike); handle 2, created
afterwards in the same process, first call 0.024 ms — it inherits the
warm state. Alternating handles: 0.0224/0.0223 ms per call vs
~0.0154 ms steady single-run event time on one handle (single-run vs
median timing difference; the two handles are equal to each other).
No alternation penalty, no separate warm-up.

### #597
**Q:** Does creating a second context or handle change the FP8 pick for the same shape, with verdict as pick per handle and time for each?
**Verdict:** No. Pick on handle 1 = pick on handle 2 on both panel
shapes (512³: 9587; 2048×2048×4096: 9570), steady times equal within
noise (0.0154 vs 0.0151 ms; 0.2083 vs 0.2130 ms). The pick lives in
the loaded library, not in the handle.

### #598
**Q:** Does destroying and recreating a handle reset FP8 warm-up costs fully, with verdict as first-call time after recreation versus in the original handle?
**Verdict:** No — recreation is nearly free. After destroying handle
1 and creating handle 3, the first call costs 0.034 ms (512³) /
0.342 ms (2048×2048×4096) vs the original first calls of 4.706 /
4.568 ms, and the pick is unchanged (9587 / 9570). Module and
heuristic state survive handle destruction; only a process restart
(#574) repays the full cost.

### #599
**Q:** Does memory pool pressure from other allocations change the FP8 kernel choice, with verdict as pick and speed at low versus high pool occupancy?
**Verdict:** No. The torch-lane kernel for 1024³ is identical at
0/50/80/85/90/95% VRAM occupancy, and times stay in a flat band
(0.0357 → 0.0223 ms across the ladder — drift is clock variance, the
kernel never changes). The Triton fixed-pick arm is in #601.

### #600
**Q:** Does nearing device memory capacity force a smaller-workspace FP8 kernel, with verdict as pick change as free memory is deliberately consumed?
**Verdict:** No pick change up to 95% occupancy (same ladder as
#599): the kernel is constant and the FP8 picks declare 0 workspace,
so there is no smaller-workspace kernel to fall back to. The 98%
rung failed in the harness, not the library (a single 15.60 GiB
filler request exceeds what the allocator can reserve — the ladder
effectively reached 95%). At the true limit the failure mode is
#641's hard OOM, not a pick change.

### #601
**Q:** Does memory pressure change FP8 speed even when the pick stays the same, with verdict as time under pressure versus without at a fixed pick?
**Verdict:** No. Triton fixed-config kernel at 512³: 0.01728 ms clean
vs 0.01728 ms with 85% of VRAM held — identical to five digits. The
torch-lane ladder (#599) shows the same flatness. Pressure that
doesn't change the pick doesn't change the speed either.

### #602
**Q:** Does setting a memory pool limit change FP8 behavior before the limit is actually hit, with verdict as pick and time at several pool limits above the working set?
**Verdict:** No. set_per_process_memory_fraction at 0.5 and 0.25
(working set ~200 MB, far below both caps): kernel identical, times
0.0239/0.0237 ms vs 1.0-fraction arm in the same band. A limit that
isn't hit is invisible. (A limit that IS hit is #641.)

### #603
**Q:** Does the order of prior FP8 shapes in a process change the pick for a later shape through heuristic caching, with verdict as pick for the target shape run alone versus after other shapes?
**Verdict:** No. Target 256×256×2048: pick 9576 run alone; after
512³ (9587) and 1024³ (9564) queries in the same process: still
9576. Prior shapes leave no trace on later picks.

### #604
**Q:** Does running many different FP8 shapes evict heuristic or JIT entries for earlier shapes, with verdict as re-run time for the first shape after many others versus immediately after itself?
**Verdict:** No eviction. After 60 intervening shape queries, the
target shape's pick is unchanged (9576) and its full re-pick (fresh
heuristic + timing) costs 0.0119 ms — in line with its fresh-process
pick time (~0.0120 ms at cap 32). Nothing was forgotten.

### #605
**Q:** Does the FP8 pick for a shape depend on the library build loaded in the process, with verdict as pick comparison across builds in separate fresh processes?
**Verdict:** Completely. Loading Cory's side build
(~/hipblaslt-gfx1201-install/lib, verified by ldd resolving
libhipblaslt.so.1, libtensilelite-host and librocroller from that
tree instead of /opt/rocm-7.2.4) changes every pick: 512³ 9587 →
43837; 256×256×2048 9576 → 43888; 2048×2048×4096 9570 → 44092;
1024³ 9564 → 43699. The side build carries a different, much larger
solution library (index space ~44k vs ~9.5k). A "pick" is only
meaningful relative to a named build.

### #606
**Q:** Does mixing two library versions in one process through different handles cause either to change FP8 behavior, with verdict as pick and correctness per handle versus isolated processes?
**Verdict:** NOT-RUNNABLE as posed. Both builds export the same
SONAME and symbols; a process binds exactly one libhipblaslt (ldd
resolves one path per process — see #605), and handles are objects
inside whichever library is loaded (#597: handles share the loaded
library's state and picks). There is no per-handle library-version
axis to mix. Isolated-process comparison is #605.

### #607
**Q:** Does environment state set before process start change the FP8 pick, with verdict as pick under each relevant environment setting in fresh processes?
**Verdict:** No setting tested moves any pick. Fresh processes with
TENSILE_AUTO_GSU_ALGO=0, =1, HIPBLASLT_TUNING_MODE=0, =1, and unset:
identical picks on all three panel shapes (9587 / 9576 / 9570).
First-call profile under TUNING_MODE=1 is also unchanged (heuristic
35.8 ms, first run 4.9 ms). Whatever these variables steer on this
build, it is not the FP8 TN pick on these shapes (contrast: the Zinc
GSU guard matters for FP16 legs in the wave record — format-specific).

### #608
**Q:** Does changing an environment setting after process start have any effect on FP8 picks, with verdict as pick before and after the change in the same process?
**Verdict:** No. In-process setenv after the library is loaded and a
pick has been taken: TENSILE_AUTO_GSU_ALGO=0 → pick 9587 before,
9587 after set, 9587 after unset; HIPBLASLT_TUNING_MODE=1 → same
9587 throughout, with post-set steady time unchanged (0.0153 ms).
The library reads its environment at load (or not at all); mid-process
changes are inert.

### #609
**Q:** Does the number of prior warm-up calls needed to reach steady FP8 speed vary by lane, with verdict as calls-to-steady per lane at a fixed shape?
**Verdict:** Both lanes settle in ~3 calls once their one-time costs
are paid. Torch, fresh shape 448³: 0.0942, 0.0286, then 0.0171–0.0176
flat — steady by call 3. Triton, same shape: 0.0415, 0.0281, then
0.0164–0.0173 — steady by call 3 (its compile was already paid;
a cold config adds the #577 compile to call 1). Raw lane profile is
the #579 shape: one ~37 ms heuristic + ~5 ms first run, then steady
from the first timed run.

### #610
**Q:** Does steady-state FP8 speed drift over thousands of calls in one process, with verdict as time trend across call blocks with temperature noted?
**Verdict:** No drift. 3,000 consecutive 1024³ calls in 12 blocks of
250: block medians 0.0344–0.0354 ms (±1.5%, no trend); GPU edge
temperature 34 °C → 36 °C across the run. Steady state is steady.

### #611
**Q:** Does a long idle gap between FP8 calls bring back a warm-up penalty, with verdict as post-gap call time at gap lengths from milliseconds to minutes?
**Verdict:** A small one, growing with gap length, gone by the next
call. First call after the gap vs steady 0.0187 ms: 10 ms gap
0.0195; 0.1 s 0.0212; 1 s 0.0239; 10 s 0.0226; 60 s 0.0307 (+64%).
The following calls are back at 0.0184–0.0197 ms in every arm. Idle
costs at most ~12 µs on the first call back — nothing like the
process-start spike.

### #612
**Q:** Does clock or power state at process start change FP8 speed for the whole run, with verdict as steady time for runs started under different initial load?
**Verdict:** No. A fresh timed process started while a burner process
was mid-run: first call 226.6 ms (vs 224.2 ms solo — the #574 spike
is in-process benchmarking, indifferent to company), steady calls
0.0148–0.0311 ms vs solo 0.0187–0.0207 ms — noisier under load, no
systematic shift, nothing that persists "for the whole run".

### #613
**Q:** Does another process running FP8 work change this process pick or only its speed, with verdict as pick and time with and without the competing process?
**Verdict:** Neither, materially. With a competitor process running
an FP8 loop (1,184,912 GEMMs over the window): this process's 1024³
time 0.0308 ms during vs 0.0351 before and 0.0443 after (all one
noise band), and a raw-lane pick query issued during competition
returns the shape's normal pick (9564). The GPU time-slices; picks
are per-process library state and don't notice.

### #614
**Q:** Does another process holding most of device memory change this process FP8 workspace behavior, with verdict as pick, workspace granted and time under external pressure?
**Verdict:** No. With a second process holding 80% of VRAM: the
heuristic still returns 16 candidates, pick 9587, workspace granted
0 bytes — identical to the unpressured arm — and this process's GEMM
time is unchanged (0.0119 vs 0.0238 ms baseline; the pressured arm
measured faster, i.e. noise dominates and there is no penalty to
find). External memory pressure does not reach the pick.

### #615
**Q:** Do two processes capturing HIP graphs with FP8 ops at the same time interfere, with verdict as capture success and replay time for simultaneous versus solo capture?
**Verdict:** No interference. Solo capture: CAPTURE_OK in 8.76 ms,
replay bitwise. Two processes capturing simultaneously: both
CAPTURE_OK, 9.58 and 9.73 ms, both replays bitwise. Graph capture is
process-local state.

### #616
**Q:** Does stream capture mode block any FP8 lane from running, with verdict as which lanes capture, error or silently synchronize during capture?
**Verdict:** No lane is blocked in any mode tried. Raw hipBLASLt:
capture succeeds under global, thread-local and relaxed modes
(begin/end status 0, no error, no fallback observed). Torch lane:
CUDAGraph capture of _scaled_mm succeeds. Triton lane: a Triton FP8
kernel captured inside a torch graph succeeds and replays bitwise.
No silent synchronisation was observed in any arm (capture APIs
returned immediately with status 0 throughout).

### #617
**Q:** Does a default stream versus a non-blocking stream change FP8 concurrency with legacy stream work, with verdict as overlap measured for each stream kind?
**Verdict:** Masked by saturation. With a 6×K=32768 chain running on
a created stream (~1.52 ms), a small GEMM launched on the legacy
default stream completes at 1.77 ms wall; on a second created stream,
1.51 ms. Both wait out the chain — at full GPU saturation the
legacy-default implicit-sync distinction has nothing to act on. No
overlap difference is measurable in this regime.

### #618
**Q:** Does using the legacy default stream for FP8 serialize it against all other streams, with verdict as total time for a mixed workload on default versus named streams?
**Verdict:** Barely, for this mix. 20 FP8 GEMMs (1024³) + 20 large
elementwise passes: all-serial 18.80 ms vs split across two named
streams 18.53 ms — the split recovers roughly the GEMM time
(0.458 ms) hidden under the dominant elementwise work (18.26 ms).
Serialisation costs the smaller workload's duration, no more.

### #619
**Q:** Does synchronizing the device between FP8 calls change the next call pick or speed, with verdict as time with a sync before each call versus back-to-back launches?
**Verdict:** Speed only: sync-per-call quadruples wall time, pick
untouched. 100 × 512³ back-to-back: 1.106 ms total; with a device
sync after each call: 4.371 ms (~33 µs of pipeline drain per sync).
Kernel identity is the same in both patterns (cf. #622/#646).

### #620
**Q:** Does synchronizing only the stream versus the whole device change FP8 restart cost, with verdict as next-call time after each sync kind?
**Verdict:** No difference. Next-call event time after stream sync:
0.01884 ms; after device sync: 0.01876 ms. With one stream of work
in flight the two sync kinds are the same operation in effect.

### #621
**Q:** Does launching many FP8 GEMMs without sync overflow any queue or change behavior, with verdict as correctness and time at increasing launch-ahead counts?
**Verdict:** No overflow, no change, to 50,000 deep. Enqueue cost per
call is flat ~9 µs at depths 10 / 100 / 1,000 / 10,000 / 50,000
(11.3 µs at depth 10, 8.7–9.0 µs thereafter); the final GEMM's output
is bitwise correct at every depth. The launch queue does not push
back at any depth a serving loop would plausibly reach.

### #622
**Q:** Does back-pressure from a full launch queue change FP8 kernel choice, with verdict as pick for calls launched into an empty versus a deep queue?
**Verdict:** No. The profiler shows the identical kernel
(MT128x128x64 FP8) for a 1024³ GEMM launched into an empty queue and
for the same GEMM launched behind 2,000 queued small GEMMs. Queue
depth is invisible to kernel choice.

### #623
**Q:** Does batch count interact with stream count so batched FP8 on one stream beats singles across streams only past a point, with verdict as the crossover in the batch-by-stream grid?
**Verdict:** No crossover exists in either direction. Torch lane
(batched unavailable — #556): 64 × 512³ singles across streams take
0.917 ms (1 stream), 0.935 (2), 0.977 (4), 1.070 (8) — streams only
lose. Raw lane batched: the same 64 GEMMs as one batched call cost
≈ 64 × 3.25 µs ≈ 0.21 ms (B=100 rate) — ~4.4× faster than the best
singles arm before any stream is added. Batched-on-one-stream
dominates the whole grid; the interaction the idea asks about never
gets started because the two axes don't trade off.

### #624
**Q:** Does workspace sharing across a batched FP8 call differ from workspace sharing across separate calls, with verdict as total workspace needed and time for both forms?
**Verdict:** The sharing question degenerates: total workspace needed
is 0 bytes in both forms. Batched calls at workspace caps 0/32/256 MB
are identical (#552) and singles are identical at cap 0 (#561) —
neither form requests workspace, so there is nothing to share and no
sharing cost. Times are #555's (batched wins from B=1).

### #625
**Q:** Does a single large workspace shared by a sequence of FP8 shapes beat per-shape workspaces, with verdict as total time and peak memory for shared versus per-shape?
**Verdict:** The two policies coincide, because every shape's
requirement is 0 bytes. Across the heur panel (5 shapes × 2 formats)
and every wsmin/wsdirty cell, reported workspace is 0 for all picks;
peak workspace memory under either policy is therefore 0 bytes, and
the shared-buffer pattern (the raw harness's own design: one 256 MB
buffer serving every shape and call) shows no per-shape cost. There
is no workspace economy to optimise on this panel.

### #626
**Q:** Does workspace handedness matter where the workspace buffer sits relative to the data buffers in memory, with verdict as speed across controlled workspace placements?
**Verdict:** No measurable effect. Allocating a 32 MB workspace
buffer before vs after the data buffers: 0.015255 vs 0.015247 ms.
(The allocator placed the buffer below all data addresses in both
arms — allocation order doesn't even control placement here — and
with the pick using 0 workspace bytes there is nothing for placement
to act on.)

### #627
**Q:** Does zeroing the workspace between FP8 calls ever change the result, with verdict as output comparison for zeroed versus dirty workspace across shapes?
**Verdict:** Never on this panel. The #564 arms are exactly this
comparison: NaN-filled, random-filled and previous-call-leftover
workspace contents all produce outputs bitwise identical to the
zeroed-workspace run on 512³ and 2048×2048×4096. Zeroing is free to
skip — the kernel doesn't read the buffer.

### #628
**Q:** Does the FP8 kernel write outside its declared workspace size, with verdict as guard-page or canary check result around the workspace buffer?
**Verdict:** No writes detected. Canary bytes placed immediately
after the declared workspace region are unchanged after runs on
512³, 2048×2048×4096 and 256×256×2048 (0 bytes changed in every
cell) — with the standing caveat that the declared size is 0 and the
kernel appears not to use the buffer at all, so the canary guards an
empty region. No out-of-bounds write is observable.

### #629
**Q:** Does concurrent use of one workspace by an FP8 and a BF16 call corrupt either result, with verdict as correctness for both calls versus separate workspaces?
**Verdict:** No corruption. FP8 (pick 9564) and BF16 (pick 6383)
GEMMs at 1024³ running concurrently on two streams against one
shared workspace buffer: both outputs bitwise equal to their solo
references (rel 0.0 both). Both picks declare 0 workspace; the
shared buffer is a bystander.

### #630
**Q:** Does allocator caching across a shape change keep an FP8 kernel fast or pin it to old addresses, with verdict as time and pick after shape changes with cache on versus cleared?
**Verdict:** No steady-state difference — and the headline number
was an artefact. Sequence A(512³)→B(2048×2048×1024)→A ×6: cache-kept
total 243.09 ms vs cache-flushed 0.736 ms in the first lab. The
diagnostic redo localises the entire 237 ms to ONE call (the first
call of the sequence in that process state — the #574-class
first-call benchmarking spike, landing in whichever arm runs first;
in the redo, keep-arm calls after the first are 0.019/0.085 ms,
identical to flushed, and holding outputs doesn't change it:
0.549 ms total). Once warm, kept vs flushed per-call times are the
same and the kernel never changes. What re-armed the spike in the
original cell (it followed the #641 OOM + memory-fraction reset) is
not established → WHY-OWED W28.

### #631
**Q:** Does clearing the allocator cache between FP8 calls cost more than it saves in fragmentation, with verdict as total time over a mixed-shape sequence for both policies?
**Verdict:** A wash. 8 shapes × 10 rounds: cache-kept 2.690 ms vs
empty_cache between every call 2.699 ms. Clearing costs nothing
measurable here and saves nothing measurable either (fragmentation
never bit — #582). Either policy is fine at this scale.

### #632
**Q:** Does a memory pool grown by earlier large allocations change later small FP8 GEMM speed, with verdict as small-GEMM time in a fresh process versus after large allocations were freed?
**Verdict:** No. Small 512³ GEMM: 0.01888 ms before and 0.01888 ms
after allocating and freeing 4 × 1 GiB (the pool afterwards holds
41 segments / 4.9 GiB reserved). A grown pool is not a slower pool.

### #633
**Q:** Does pinning FP8 buffers in a dedicated pool isolate them from fragmentation elsewhere, with verdict as speed stability for pooled versus unpooled buffers over a long sequence?
**Verdict:** The pool works but buys nothing here. torch.cuda.MemPool
allocations run the GEMM bitwise-identically; over 50 rounds
interleaved with fragmentation elsewhere, pooled mean/stdev
0.0215/0.0172 ms vs default-pool 0.0205/0.0109 ms — the dedicated
pool is, if anything, slightly noisier. Isolation is available;
stability was never under threat (cf. #582).

### #634
**Q:** Does graph instantiation cost for FP8 repay itself after a certain replay count, with verdict as break-even replays versus direct launches?
**Verdict:** Never, for a single-GEMM graph on this stack. Capture +
instantiate (torch lane, 128³): 0.229 ms. Per-call launch wall:
direct 0.00874 ms vs graph replay 0.01411 ms — replay is SLOWER per
call, so the saving is negative (−0.0054 ms) and no break-even count
exists. Graphs repay only when they fuse many launches into one
replay (cf. #586's 8-GEMM graph) — per-launch savings were not
measured for that case and are not claimed.

### #635
**Q:** Does updating graph node parameters for new FP8 pointers work or require full re-capture, with verdict as correctness and update cost for parameter update versus re-capture?
**Verdict:** Re-capture is the only route — the public HIP graph API
cannot even enumerate the node. Capturing a hipBLASLt matmul
(512³, pick 9587): hipGraphGetNodes with a null array reports
1 node; hipGraphGetNodes with a caller array returns 0 nodes, and
hipGraphGetRootNodes also returns 0. The node's parameters are
therefore unreachable — no inspection, no re-pointing, no
hipGraphExecKernelNodeSetParams path. (HIP also lacks the
exec-node getter functions entirely.) Update cost via the only
available route = full re-capture (#615: ~9 ms in the torch lane).

### #636
**Q:** Does a captured FP8 graph keep its original workspace even if a larger workspace is later available, with verdict as replay pick and time versus a fresh direct call?
**Verdict:** Moot on this panel, and stable where testable. Graphs
captured at workspace caps 0, 32 and 256 MB all carry pick 9587 —
the same pick a fresh direct call takes at cap 256 (heuristic
identical), because the pick never uses workspace. Replay times are
flat across capture caps (0.053–0.059 ms). The graph does freeze
whatever it captured; here there is nothing for a larger workspace
to change.

### #637
**Q:** Does process restart change the FP8 pick for the same shape and build, with verdict as pick agreement across many fresh processes?
**Verdict:** Perfect agreement. 10 fresh processes each: 512³ →
9587 ten times; 256×256×2048 → 9576 ten times. Same build, same
pick, every process (build-dependence is #605's axis, not this one).

### #638
**Q:** Does the FP8 pick vary run to run within one process for borderline shapes, with verdict as pick distribution over repeated calls for shapes near a known cliff?
**Verdict:** No variation. 30 consecutive pick queries in one
process: 256×256×2048 (mid-K valley shape) → 9576 thirty times;
1×6656×4096 TT e5m2 (the Hammer's worst-pick shape) → 1274 thirty
times. Within a process the heuristic is deterministic on
borderline shapes too. (The batch axis is where small-B churn
lives — #554.)

### #639
**Q:** Does call order of two FP8 shapes change either pick when they alternate, with verdict as picks in alternating order versus each shape run in a solid block?
**Verdict:** No. Alternating 512³/1024³ queries: 9587, 9564, 9587,
9564, …; blocked: 9587 ×4 then 9564 ×4. Identical picks in both
patterns.

### #640
**Q:** Does a failed FP8 call leave state that changes the next call, with verdict as pick, speed and correctness of the call after a deliberate failure versus after a success?
**Verdict:** No residue in either lane. Raw lane: after a degen
cell whose heuristic returns success with zero candidates (M=0), the
next pick cell is identical to a fresh-process pick (9587, rel 0.0,
same candidate table). Torch lane: after a _scaled_mm call rejected
with a clean validation error ("Invalid scaling configuration…
scales should be float and singletons"), the next good call is
bitwise equal to the pre-error reference, same time (0.01856 vs
0.01848 ms), same kernel.

### #641
**Q:** Does an out-of-memory failure during workspace allocation fall back to a smaller FP8 kernel or fail the whole call, with verdict as outcome under controlled memory exhaustion?
**Verdict:** Hard failure, no fallback. With a per-process cap of
489 MiB filled to 486 MiB, the FP8 call fails outright:
OutOfMemoryError ("Tried to allocate 76.00 MiB") — torch does not
retry with a smaller-workspace kernel (the pick's workspace is 0
anyway; the failing allocation is the output/workspace request
itself). Exhaustion is a cliff, not a slope.

### #642
**Q:** Does preemption by a higher-priority stream mid-GEMM change FP8 results or only timing, with verdict as correctness and time with and without preempting work?
**Verdict:** Neither changes — because no preemption happens. A
short GEMM launched on the highest-priority stream (−1) while three
K=65536 GEMMs run on the lowest-priority stream (+1 clamped to 0 by
torch, #571) completes AFTER the long chain (completion order:
long, short), and the long GEMMs' outputs are bitwise equal to
their solo run. The short call waits for a kernel boundary at best;
results are untouched.

### #643
**Q:** Does MPS-like sharing or a second context on the same device change FP8 throughput fairness, with verdict as per-context throughput when both are active versus solo?
**Verdict:** Sharing is exactly fair and surprisingly cheap. One
process alone: 352,831 GEMMs in 6 s. Two processes concurrently:
293,827 each — identical counts, each retaining 83.3% of solo
throughput, combined 1.67× the solo rate (the solo loop is partly
host-bound, so a second context fills real GPU idle time). No
MPS is in play; plain multi-process time-slicing already behaves
this well.

### #644
**Q:** Does the FP8 lane keep state in global memory that leaks between unrelated calls, with verdict as second-call result after a first call designed to leave extreme values in any shared buffer?
**Verdict:** No leak. A pick cell run on extreme "wide" fill values
(max-range operands, pick rel-L2 1.9e-07 — the values themselves are
at the format's edge) followed by a normal dyadic-fill cell on the
same shape in the same process: the second cell's pick, candidate
table and result (rel 0.0) are identical to a fresh-process run.
Nothing from the first call's values survives into the second.

### #645
**Q:** Does repeated FP8 accumulation into the same output without reset drift due to process state rather than math, with verdict as error growth compared with a fresh-output reference at each step?
**Verdict:** No process-state drift. out= reuse across 50 identical
calls: outputs at rounds 0/25/49 bitwise identical (the op
overwrites, never accumulates implicitly). A 100-round chained
accumulation (output fed back through an FP8 cast each round) run
with a reused accumulator buffer vs fresh tensors: final results
bitwise identical (rel 0.0). All divergence in such chains is math,
none is state.

### #646
**Q:** Does torch profiler or kernel tracing being active change FP8 pick or timing, with verdict as pick and time with profiling on versus off?
**Verdict:** Pick unchanged; the profiler sees the same single
kernel (MT128x128x64 for 1024³) with profiling on as the unprofiled
runs produce. Event-timed GEMM time with the profiler off:
0.0350 ms, in line with the profiled cells' per-call device time.
Tracing observes the FP8 path without steering it. (Raw-lane tool
attachment is #648.)

### #647
**Q:** Does enabling memory history or allocation recording change FP8 speed, with verdict as time with recording on versus off over many calls?
**Verdict:** +2.7%. 200 × 512³ calls: recording off 2.290 ms total
vs _record_memory_history on 2.352 ms. The recording API works on
this build and its tax is small and bounded.

### #648
**Q:** Does a debugger or sanitizer attached to the process change which FP8 kernel runs, with verdict as kernel name under the tool versus a normal run?
**Verdict:** The kernel doesn't change; the tooling picture is
mixed. Under gdb (batch run): the pick query completes and returns
the normal pick (9587 at 512³), at 3,118 ms wall vs ~50 ms plain —
the debugger costs ~60× wall and changes nothing. compute-sanitizer
is absent from this install (recon). rocprofv3 with
`--stats --output-format csv` exits rc=1 printing its usage text —
that invocation is rejected by this build and produced no trace;
no kernel-name comparison was possible through it. Under the one
tool that ran (gdb), the kernel is the normal one.

### #649
**Q:** Does the FP8 warm state survive a device reset within the same process or must it be rebuilt, with verdict as first-call time and pick after reset versus before?
**Verdict:** It survives — reset is cheap. hipDeviceReset in-process:
pick before 9587, after 9587; steady time identical (0.01532 →
0.01525 ms); first post-reset heuristic+run costs 0.088 ms wall
(vs ~42 ms of first-call costs in a fresh process, #574/#579);
the reset itself takes 18.4 ms. Whatever the first-call spike pays
for lives above the device-reset layer (driver/library state in
the process), not in device state.

### #650
**Q:** Does sleeping and waking the system between FP8 calls change pick or speed on resume, with verdict as post-sleep call time and pick versus pre-sleep in the same process?
**Verdict:** NOT-RUNNABLE from inside a job: suspending the host
would suspend the measuring process and the job agent with it, so
no in-job observer can bracket the sleep. The nearest measured
analogues are #611 (idle gaps to 60 s: first call back +64%, gone
by the next call) and #649 (device reset: no change). A true
sleep/wake verdict needs an external observer across a scheduled
suspend, which this campaign's job model can't provide.

## Session-7 STATE notes

- New anomalies appended to the WHY-OWED list: W26 (batched
  per-GEMM hump at B≈89–200, #554), W27 (fresh-stream-pair
  concurrent first-use cost ~5 ms, #567), W28 (one-off ~240 ms
  first-call spike re-appearing after the #641 OOM/fraction-reset
  context, #630), W29 (event-window inflation behind an unfinished
  queue, #595).
- Factual note for the log: session-7 recon compiled and linked a
  minimal hipblaslt.h + hipblaslt-ext.hpp probe against /opt/rocm,
  and statebench was built against those headers all session.
  (#268's BLOCKED status is untouched — recorded here only so later
  sessions don't re-derive it.)
- Interesting by Cory's filter: #590 (persistent kernel 31.6×),
  #585/#634 (graph replay is a tax for single GEMMs; break-even
  never), #635 (HIP graph nodes unenumerable — count says 1, fetch
  says 0), #605 (library build swaps the entire pick space), #563
  (hipMalloc-per-call costs 15.6×), #574/#579 (first-call spike
  ~225 ms torch / ~37 ms heuristic raw), #567 (fresh-stream-pair
  trap), #554 (batched pick churn + hump), #643 (two-process
  sharing: exactly fair, only −17% each).
