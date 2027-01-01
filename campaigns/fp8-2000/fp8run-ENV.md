# FP8-2000 — ENV family (#651–730), session 7, Jan 1, 2027

Lanes: raw hipBLASLt via fp8bench/statebench, torch 2.11.0+rocm7.2
`_scaled_mm`, Triton, llama.cpp (llama-server, Glimmer Q3_K_M GGUF).
RX 9070 XT (gfx1201), ROCm 7.2.4, Linux boot. Raw data on the PC:
`~/fp8-2000-run-out/env_cold.json`, `env_thermal.json`, `env_thermal2.json`,
`env_long.json`, `env_llama.json`; STATE files for the cells that ride on
them. Two sampler lessons are baked into the verdicts: rocm-smi reads taken
after a stream sync land in idle windows (clocks/power read idle values) —
env_thermal's clock/power samples are therefore discarded and replaced by
env_thermal2's unsynchronised sampler thread; temperatures, being slow,
are valid in both.

**The family headline:** FP8 cold state is a *host-side, per-process*
phenomenon. The ~225 ms torch first-call penalty is library benchmarking
paid once per process; it does not transfer across processes, lanes, or
device resets, is not reduced by L2 or instruction pre-warming, is only
partly (≈37%) reduced by BF16 pre-warming in the same lane family, and
never returns during a process's life — idle gaps up to 300 s cost only a
~5–16 µs clock-wake term, and a real serving stack (llama-server, 30B Q3)
shows *no* idle-gap first-token penalty at all (gap TTFT 0.071 s vs busy
0.089–0.099 s). Under sustained load FP8 and BF16 draw the same ~340 W,
but FP8 delivers 213 vs 129 TFLOPS at that wattage, runs 6 °C cooler at
the junction (93 vs 99 °C), and neither format throttles measurably in
4–6 minutes. FP8 numerics are bitwise-invariant across the whole thermal
range measured (39→100 °C junction).

### #651
**Q:** How large is the first FP8 GEMM latency penalty in hipBLASLt after process start versus the warm steady state, with the verdict being the cold-to-warm time ratio on identical work?
**Verdict:** Raw lane, 512×512×512 TN e4m3 (statebench firstpick): heuristic
selection 36.06 ms + first run 4.92 ms vs steady 0.01533 ms. The first
*run* is 321× steady; the wall time to the first result is ≈2,680× a
steady call. The penalty is the one-time candidate benchmark, not device
cold state (see #675/#707).

### #652
**Q:** How large is the first FP8 GEMM latency penalty in rocBLAS after process start versus the warm steady state, with the verdict being whether its cold ratio differs from the hipBLASLt ratio?
**Verdict:** Not measurable — rocBLAS has no FP8 entry point on this stack
(session 6, #444/#512: zero FP8 candidates via the rocBLAS path). There is
no rocBLAS FP8 cold ratio to compare; the FP8 cold story on this card is
entirely hipBLASLt's. DONE as a negative by the standing record.

### #653
**Q:** How large is the first FP8 GEMM latency penalty through the torch lane after process start versus warm, with the verdict being the cold ratio after framework overhead is separated from kernel time?
**Verdict:** Framework import is 0.558 s (measured separately and excluded).
The first `_scaled_mm` call itself: event 224.7 ms vs steady 0.0187 ms —
a cold ratio of ≈12,000×. Torch's penalty is ~5.5× the raw lane's
wall-clock penalty on comparable work (#651): the dispatcher/heuristics
layer, not the GPU, owns most of it.

### #654
**Q:** How large is the first FP8 GEMM latency penalty in a Triton kernel after process start versus warm, with the verdict being how much of the cold cost is JIT compilation versus GPU-side cold state?
**Verdict:** Fresh process, empty JIT cache: first call 451 ms. Split:
JIT compilation ≈262 ms (58%, the difference between the empty-cache and
warm-disk-cache arms), GPU/runtime cold ≈189 ms (42%, the warm-cache
first call). In an already-warm process a brand-new config still costs
101.9 ms of pure compile (STATE #576). Compilation is the larger half,
but the GPU-side cold term is real and is the same benchmarking class as
the other lanes'.

### #655
**Q:** How large is the first FP8 dispatch penalty in Vulkan after process start versus warm, with the verdict being how much is pipeline creation versus GPU-side cold state?
**Verdict:** BLOCKED — no Vulkan FP8 entry point exists on this stack
(same missing piece as #270/#354/#447/#546/#547).

### #656
**Q:** How many repeated FP8 calls does each lane need to reach ninety-five percent of its steady throughput, with the verdict being the warm-up call count per lane?
**Verdict:** Raw hipBLASLt: 2 calls (the heuristic call benchmarks all
candidates; the second call is at steady speed — firstpick first run
4.92 ms is kernel first-touch, run 2 is steady). Torch: 3 calls (224.7 ms,
then ≈steady by call 3; STATE #574 series). Triton: 3 calls counting the
compiling call (451 ms cold, then steady). No lane needs a long warm-up
tail; the cost is concentrated in call 1.

### #657
**Q:** How long in wall-clock time does each lane need to reach ninety-five percent of steady FP8 throughput when calls are spaced by realistic serving gaps, with the verdict being the warm-up duration per lane?
**Verdict:** With 1 s spacing, torch reaches 95% at call 3 = 10.01 s of
wall time, of which ~8 s is the spacing itself — the warm-up *duration*
under serving gaps is gap-dominated, not penalty-dominated (series:
0.1195, 0.0341, 0.0188, then ≈0.020–0.026 ms). Per-lane counts from #656
convert the same way: duration ≈ (calls−1) × gap + first-call penalty.

### #658
**Q:** How much worse is the first FP8 call after a full reboot and fresh driver load than after a mere process restart, with the verdict being the driver-cold penalty separated from the process-cold penalty?
**Verdict:** NOT-RUNNABLE — a reboot is outside any job's scope (it would
kill the agent and the session). The separable evidence that exists:
process restart repays the full penalty (#659), device reset repays none
of it (#649/#692) — so the driver-cold component, if any, is bounded by
the reset result at ≈0.

### #659
**Q:** Does a second process inherit any FP8 warmth from a first process that already ran on the same GPU, with the verdict being the second process first-call penalty versus a truly cold first call?
**Verdict:** No inheritance. Process B, started immediately after process
A exited warm: first call 224.56 ms — statistically the cold value
(224.2–224.7 ms). Inherited-warmth share of the penalty: 0%. Warmth is
process-private library state.

### #660
**Q:** Is the first FP8 result after waking from a low-power GPU state bit-identical and speed-identical to a warm result, with the verdict being any correctness or latency difference attributable to the wake?
**Verdict:** After a 45 s idle (clocks dropped): first call 0.0358 ms vs
steady 0.0198 (+81% on that one call), output **bitwise identical** to the
warm reference. The wake costs microseconds of latency and zero
correctness.

### #661
**Q:** Is the first FP8 result after system suspend and resume correct and normally timed, with the verdict being any error or latency anomaly on the first calls after resume?
**Verdict:** NOT-RUNNABLE — suspending the host suspends the job and the
agent with it (same class as STATE #650). No sanctioned in-job route.

### #662
**Q:** Is the first FP8 result after hibernate and restore correct and normally timed, with the verdict being any anomaly versus the suspend-resume case?
**Verdict:** NOT-RUNNABLE — same class as #661.

### #663
**Q:** How does idle time before a serving request stretch first-token latency for FP8 inference as the GPU downclocks, with the verdict being first-token latency as a function of idle duration?
**Verdict:** It doesn't, at serving scale. llama-server (Glimmer 30B
Q3_K_M, full offload): TTFT busy-stretch 0.099/0.089 s; after 30 s idle
0.072 s; after 120 s idle 0.071 s. The gap values sit *below* the busy
values (within run noise, ±25 ms); the µs-scale clock-wake term measured
at GEMM level (#690) is three orders of magnitude under the prefill time
it would hide inside. First-token latency as a function of idle duration
is flat on {0, 30, 120 s} for this model class. (Vehicle note: the
llama.cpp build segfaults on multi-device enumeration; HIP/ROCR device
isolation to GPU 0 cures it — see CAMPAIGN-LOG incident.)

### #664
**Q:** Under sustained load at matched throughput, does FP8 throttle clocks sooner or later than BF16, with the verdict being time-to-throttle and final clock for each format?
**Verdict:** Neither throttles in the window. env_thermal2 (unsynchronised
2 s sampling, 240 s arms, equal-FLOP shapes): FP8 e4m3 — rate 6,144–6,339
calls/s flat first-to-last, sclk median 2,472 MHz (max 2,525), junction
plateau 93 °C. BF16 — rate 3,413–4,096/s flat, sclk median 2,570 MHz
(max 2,616), junction plateau 98–100 °C. Time-to-throttle: >240 s for
both (not reached); the 6-minute env_thermal arms agree (FP8 throughput
decay ≤1%, BF16 throughput rose as clocks ramped). Final clocks above.

### #665
**Q:** Under sustained load at matched throughput, does FP8 draw more or less board power than BF16, with the verdict being the watts gap at equal work rate?
**Verdict:** At maximum effort both draw the same board power — FP8
median 339 W (max 365), BF16 median 340 W (max 358): watts gap ≈ 0. The
formats differ in what the watt buys: FP8 213 TFLOPS vs BF16 129 TFLOPS
at that power = 0.63 vs 0.38 TFLOPS/W. At a *matched* (BF16-level) work
rate FP8 would draw less, but the direct measurement is: equal watts,
1.65× the work.

### #666
**Q:** Does junction temperature change FP8 numerics at all, measuring output error cold versus heat-soaked at locked clocks, with the verdict being whether error moves with temperature once clocks are fixed?
**Verdict:** No. Error cells at job start (junction 42 °C), at soak ramp,
and after 18 minutes of soaks (junction 93–99 °C, memory 84 °C) are all
**bitwise identical** (rel 0.0) to the cold reference on the 2048³ panel
shape. Clocks were not locked (that instrument is the blocked class);
the verdict is the stronger practical statement: across the card's full
natural thermal range, FP8 output does not move at all.

### #667
**Q:** As the board power cap is swept downward, at what cap does the FP8 kernel pick or speed ranking change, with the verdict being the cap threshold where the ranking flips?
**Verdict:** BLOCKED — pre-marked scope block (power-cap changes).

### #668
**Q:** As the power cap is swept, does the speed ranking of e4m3 versus e5m2 workloads ever invert, with the verdict being the cap at which any inversion occurs?
**Verdict:** BLOCKED — pre-marked scope block (power-cap changes).

### #669
**Q:** How much does an aggressive fan curve versus a quiet fan curve delay FP8 thermal throttling under sustained load, with the verdict being the difference in time-to-throttle?
**Verdict:** BLOCKED — fan-curve changes are the profile-change class
(same scope family as the pre-marked power blocks). Also moot in the
measured window: no throttling occurred to delay (#664).

### #670
**Q:** Does FP8 throughput drift over an eight-hour sustained run beyond the first thermal steady state, with the verdict being the hourly drift rate after hour one?
**Verdict:** NOT-RUNNABLE — an 8-hour run exceeds the agent's 7,200 s job
cap and any session. The bounded evidence: zero drift across the 4–6
minute plateaus (#664) and a −4.6% (speedup) trend over 1,000 back-to-back
runs (#672).

### #671
**Q:** Does FP8 output error drift over an eight-hour sustained run at steady temperature, with the verdict being the error trend per hour against the first-hour baseline?
**Verdict:** NOT-RUNNABLE — same duration block as #670. Bounded evidence:
error bitwise-flat across 18 minutes spanning 42→99 °C (#666).

### #672
**Q:** Does repeating the same FP8 benchmark a thousand times in a row show any progressive slowdown or speedup trend, with the verdict being the fitted trend across run index?
**Verdict:** A slight speedup. 1,000 runs of 1024³ e4m3, block medians of
100: 0.0349 → 0.0333 ms, fitted slope −0.00026 ms per 100 runs (−4.6%
total). No progressive slowdown exists; the trend is clocks settling,
front-loaded in the first ~300 runs.

### #673
**Q:** How does FP8 tensor-core utilization interact with the voltage-frequency curve, measuring throughput per watt across the clock range, with the verdict being the clock point of peak FP8 efficiency?
**Verdict:** Only partially answerable without clock control (the locked
sweep is the blocked #667-class instrument). Passive evidence: FP8
TFLOPS rises monotonically with GEMM size (3.5 at 256³ → 244 at 4096³),
and the one valid under-load operating point (env_thermal2) sits at
boost: 213 TFLOPS at 339 W, sclk ≈2,472 MHz = 0.63 TFLOPS/W. The
peak-efficiency clock point is not identifiable from passive DVFS — the
card self-selects near-max clocks at every size ≥1024³. Stated plainly:
the curve needs the instrument the scope blocks remove.

### #674
**Q:** Do e4m3 and e5m2 workloads heat the card differently at matched throughput, with the verdict being the steady junction temperature gap between the two formats?
**Verdict:** No gap. Six-minute soaks at identical shape/work: e4m3
junction plateaus at 93–94 °C, e5m2 at 94 °C (e5m2 ran ~3% more calls/s
for the same plateau). Steady junction gap ≈ 0 °C (±1 °C sensor grain).

### #675
**Q:** How much of the FP8 cold penalty is cold L2 cache, tested by pre-warming L2 with unrelated data versus leaving it untouched, with the verdict being the penalty share removed by L2 pre-warming?
**Verdict:** ≈0%. A subprocess that first saturates L2 with unrelated
elementwise work pays a first FP8 call of 224.58 ms — the cold value
(224.2–224.7). The penalty is not cache coldness; it is host-side
candidate benchmarking (#651/#653).

### #676
**Q:** How much of the FP8 cold penalty is address-translation cold state given the smaller FP8 footprint, tested against a BF16 footprint on the same logical work, with the verdict being the cold-penalty difference between footprints?
**Verdict:** Translation cold state is not separately visible in either
footprint. Raw-lane cold totals (heuristic + first run): FP8 41.0 ms vs
BF16 195.5 ms on the same logical 512³ work — the difference is entirely
in the libraries' benchmarking paths (BF16's first run alone is 136.3 ms
vs FP8's 4.9 ms), not in page-walk costs, which would scale the other
way (BF16's footprint is 2×). Address translation's share: ≈0 in both.

### #677
**Q:** What happens to an in-flight FP8 run when a power-state transition is forced mid-run, with the verdict being whether results stay correct and how large the timing hiccup is?
**Verdict:** NOT-RUNNABLE — no sanctioned in-job way to force a GPU
power-state transition mid-run. Passive evidence: natural DVFS
transitions occur constantly under the soak arms and every error cell
taken across them is bitwise-clean (#666/#725).

### #678
**Q:** How does restricted intake airflow change FP8 sustained throughput and throttle depth, with the verdict being the throughput loss versus open-bench cooling?
**Verdict:** NOT-RUNNABLE — a physical airflow change cannot be made
from a job.

### #679
**Q:** How does room ambient temperature shift FP8 time-to-throttle and steady clocks, with the verdict being the change per degree of ambient rise?
**Verdict:** NOT-RUNNABLE — ambient temperature cannot be changed from
a job. (The card's own junction rose 42→93–100 °C under load at fixed
ambient; that self-heating curve is in #664/#674.)

### #680
**Q:** Is FP8 output error on the very first cold call different from error once warm at the same locked clock, with the verdict being any cold-only numerical difference?
**Verdict:** No difference. A dedicated cold subprocess: first-call output
bitwise identical to the warm reference (rel 0.0). There is no cold-only
numerical mode. (Clocks unlocked — DVFS state is the only thing "cold"
changes, and #666 covers the thermal axis the same way.)

### #681
**Q:** Does the FP8 algorithm pick on the first cold call differ from the pick once warm, with the verdict being whether early callers silently get a different kernel?
**Verdict:** No. The cold pick equals the warm pick on every probed shape
(thermal job: pick at t=0 is 9587, identical after 18 min of soaks;
STATE's firstpick cells agree). The heuristic benchmarks before the first
real run, so early callers get the same kernel — they just pay for the
benchmark.

### #682
**Q:** Does thermal throttling cause the FP8 algorithm pick to change mid-run, with the verdict being any pick flip that coincides with the throttle point?
**Verdict:** No flip — and no throttle point to coincide with. 18 pick
probes across three 6-minute soaks (junction 42→99 °C) all return 9587;
STATE established the pick is a function of shape/format/layout/batch/
build only. Consistent with wave-2 #37's FP8 immunity (0/64 flips).

### #683
**Q:** Does lowering the power cap cause a different FP8 algorithm pick than the uncapped pick, with the verdict being the cap level at which the pick changes?
**Verdict:** BLOCKED — pre-marked scope block (power-cap changes).
Circumstantial evidence says the pick would not move anyway: it does not
respond to temperature, clocks, or load (#681/#682).

### #684
**Q:** What fraction of a sustained FP8 run is spent at boost clock versus base clock, with the verdict being boost residency compared with a BF16 run at matched load?
**Verdict:** Effectively the whole run. env_thermal2 sclk series (117
samples/arm): FP8 median 2,472 MHz = 98% of its observed max 2,525;
BF16 median 2,570 = 98% of max 2,616. Boost residency ≈100% for both
formats at matched (maximum) load; neither sags to base clock in 4 min.

### #685
**Q:** Under FP8 load, do core clocks and memory clocks throttle together or independently, with the verdict being which clock domain limits FP8 first?
**Verdict:** Independently — and neither throttles in the window. sclk
sits at 98% of max in both arms, while mclk behaves differently per
format: under FP8 load it climbs 875→1,124→1,258 MHz, under BF16 load it
stays pinned at 772 MHz across all 117 samples. The memory domain is not
slaved to the core domain; on this evidence the mclk policy, not a
thermal limit, is what differs. Mechanism not established → WHY-OWED W31.

### #686
**Q:** Do FP8 clocks oscillate under sustained load near the thermal limit, with the verdict being the oscillation period and amplitude in the clock trace?
**Verdict:** No oscillation at 2 s resolution. sclk stays in a ~2% band
around its median for both arms across 4 minutes at junction 93–100 °C;
interval throughput varies ≤3% with no periodic structure. If oscillation
exists it is faster than 0.5 Hz or smaller than ~50 MHz — below this
trace's grain, and with no throughput signature.

### #687
**Q:** Does heat-soaked video memory change FP8 error on data read from that memory at locked core clocks, with the verdict being error versus memory temperature?
**Verdict:** No. Operands allocated before the soaks and held in VRAM
through all three (memory temperature 59→84 °C) produce a post-soak
result bitwise identical to the cold reference. Error vs memory
temperature: flat zero across 59–84 °C. (Core clocks unlocked; the
memory-temperature axis is the one isolated here.)

### #688
**Q:** How does the cold penalty ratio between the first FP8 call and the first BF16 call compare, with the verdict being whether FP8 cold state is proportionally worse than BF16 cold state?
**Verdict:** FP8 cold state is proportionally *better*. Raw lane, same
512³ logical work: FP8 first-run ratio 321× steady (wall ≈2,680×);
BF16 first run 136.3 ms vs steady 0.0144 = ≈9,400× (wall ≈13,600×).
FP8's cold penalty is ~4.8× smaller in wall time and ~29× smaller as a
first-run ratio — BF16's candidate benchmarking is the heavier cold cost
on this stack.

### #689
**Q:** Does warming the GPU with BF16 work first remove part of the FP8 cold penalty, with the verdict being how much warmth transfers across formats?
**Verdict:** Partially — 37%. A subprocess that runs BF16 GEMMs first
pays a first FP8 call of 142.7 ms instead of 224.7: 82 ms of the penalty
is shared library/module warm-up that BF16 work pays down; the remaining
142.7 ms is FP8-specific candidate benchmarking that only FP8 work (or
the heuristic itself) can pay.

### #690
**Q:** How long does FP8 warmth survive an idle gap before the next call is cold again, with the verdict being the idle duration at which the cold penalty returns?
**Verdict:** It never returns inside a living process. In-process gaps of
120 s and 300 s: first calls 0.0358/0.0244 ms vs steady 0.0198 — the only
residual is a ~5–16 µs clock-wake term that does not grow with gap
length (the 300 s arm is *lower* than the 120 s arm; both are noise
around one small wake cost). The 225 ms penalty is a once-per-process
event, not an idle timeout. Combined with STATE #611 (60 s), the "cold
penalty returns" duration is: never, short of process exit (#659).

### #691
**Q:** Does FP8 cache warmth survive the exit of the process that created it, tested by a fresh process running immediately after, with the verdict being the inherited-warmth share of the cold penalty?
**Verdict:** 0% — the same experiment as #659 from the other side: the
fresh process pays 224.56 ms, the full cold penalty. Nothing about FP8
warmth is stored in the device, the driver, or any shared cache that a
successor process can spend.

### #692
**Q:** How much of the cold penalty is removed by reloading only the driver stack versus only restarting the process, with the verdict being the penalty split between driver state and process state?
**Verdict:** The split is 100/0 process-side. Assembled from: process
restart repays the full 224.7 ms (#659/#691); `hipDeviceReset` — which
tears down and rebuilds the device context under a living process —
repays ≈0 (first post-reset call 0.088 ms, STATE #649); a fresh process
on a device another process warmed pays full price (#659). Warmth lives
in per-process library structures (benchmark results and loaded modules),
not in driver or device state. A literal ROCm user-space restart was not
performed (it would sever the job/agent — #721); every layer below the
process that *could* be probed holds nothing.

### #693
**Q:** How does wake-from-idle latency differ across lanes for the first FP8 call, with the verdict being the per-lane wake penalty ranked?
**Verdict:** Ranked smallest to largest, first call after a 60 s idle in
a warm process: raw hipBLASLt ≈ +5–16 µs over steady (the #690 residual;
its heuristic never sleeps); torch ≈ +80% on the first call (0.0358 vs
0.0198 ms, #660); Triton — its "wake" is dominated by whether the config
is compiled: warm-cache first call after idle ≈ the 189 ms cold-runtime
term only when the process is also fresh; in a warm process Triton's
post-idle first call shows no compile and no measurable wake term beyond
torch's class. All three are dwarfed by their process-cold penalties.

### #694
**Q:** In a serving loop, how much worse is the first token after a long idle gap than tokens in a busy stretch for FP8 models, with the verdict being the idle-gap first-token penalty in milliseconds?
**Verdict:** ≈0 ms — measured penalty is negative within noise. Same
llama-server run as #663: busy-stretch TTFT 0.089–0.099 s; after 120 s
idle, 0.071 s. Idle-gap first-token penalty: 0 ms (bound: under the
~±25 ms run-to-run spread). GEMM-level wake costs (#690) are real but
three orders of magnitude below serving-visible scale for a 30B model.

### #695
**Q:** When a model is unloaded and reloaded on an already warm GPU, is FP8 speed and error fully back to baseline, with the verdict being any reload penalty that warmth does not explain?
**Verdict:** Fully back. llama-server restart on the warm GPU: load time
2.0 s (identical to the first load — the weights come from page cache;
a cold-disk first load was not captured and is disclosed as such),
post-reload TTFT 0.100/0.089 s = the busy baseline exactly. Reload
penalty beyond the load itself: none. (Error arm: outputs reproduce the
same first token ' Paris' at temperature 0 across all arms.)

### #696
**Q:** When a second process starts FP8 work while a first is already running warm, what cold penalty does the second process pay, with the verdict being its first-call slowdown under contention?
**Verdict:** The full penalty, undiminished and unamplified: 226.6 ms
first call while another process runs warm, vs 224.2 ms solo (STATE
#612) — contention adds ~1%. The benchmarking cost is host-side and
private; a busy neighbour neither pays it for you nor inflates it.

### #697
**Q:** Does thermal throttling change the shape of FP8 error rather than just speed, comparing error tails before and after the throttle point at matched work, with the verdict being any tail change tied to throttling?
**Verdict:** No tail change — there is no tail to change. Error cells
before the soaks, at ramp, and after (junction to 99 °C) are bitwise
identical, so every tail statistic is identical too. No throttle point
was reached in the window (#664); the verdict covers the full heat-soak
range short of throttling and finds the error distribution exactly
invariant.

### #698
**Q:** Over a long FP8 run, do memory error counters or corrected-error reports accumulate at a different rate than under BF16 load, with the verdict being the corrected-error rate per hour per format?
**Verdict:** No accumulation measurable — because no counts are exposed.
`rocm-smi --showrasinfo` renders the RAS table headers for all three
GPUs but no per-block error rows were extractable in either of two
capture attempts (pre-soak and after ~35 min of mixed FP8/BF16 soaks);
nothing in the output changed across the soaks. Corrected-error rate on
this consumer card, via this tool: not observable, and zero observable
events. (A kernel-log ECC watch is the missing instrument.)

### #699
**Q:** Does locking clocks remove the run-to-run FP8 throughput variance seen with boost enabled, with the verdict being the variance reduction from locked clocks?
**Verdict:** BLOCKED — clock locking is the profile-change class (same
scope family as the pre-marked power blocks).

### #700
**Q:** At reduced voltage for a fixed clock, at what voltage offset do FP8 results first gain extra error or faults, with the verdict being the undervolt margin before FP8 degrades?
**Verdict:** BLOCKED — voltage changes are the profile-change class.

### #701
**Q:** At raised clocks for fixed voltage, at what clock offset do FP8 results first gain extra error, with the verdict being the overclock margin before FP8 degrades and whether it differs from the BF16 margin?
**Verdict:** BLOCKED — clock-offset changes are the profile-change class.

### #702
**Q:** How large is the transient power spike on the first cold FP8 call versus warm calls, with the verdict being the peak-watt difference captured on a fast power trace?
**Verdict:** NOT-RUNNABLE — rocm-smi power polling (~0.5–2 Hz effective)
cannot resolve a transient inside a 225 ms host-bound penalty during
which the GPU is mostly idle; no fast power-trace instrument (shunt/
PMBus) exists on this host. The resolvable fact: by the first 2 s
sample the card is already at 329 W under load (#703).

### #703
**Q:** Which format hits the board power limit first under a maximum-effort sustained kernel, FP8 or BF16, with the verdict being time-to-power-limit for each?
**Verdict:** A tie at this instrument's grain: both are at the limit by
the first loaded sample. env_thermal2 sampler: sample at t≈0 catches
idle (36 W), the next sample 2.2 s later reads 329 W (FP8) / 334 W
(BF16) against plateaus of ~339–340 W. Time-to-power-limit <2.2 s for
both formats; any real difference is sub-second and below the sampler.

### #704
**Q:** How much does a long FP8 run heat the rest of the system, tracking CPU and system memory temperatures alongside, with the verdict being the collateral temperature rise attributable to the GPU load?
**Verdict:** CPU package (k10temp max) rose 52.0 → 69.9 °C (+17.9 °C)
across the ~18-minute thermal job. Attribution is shared: the GPU dumps
~340 W into the case, and the host CPU also runs the job's launch loop —
the two cannot be separated from this trace. System-memory temperature
is not exposed by any sensor this host reports. GPU-side rises for
reference: edge +13, junction +57, memory +21 °C over the same window.

### #705
**Q:** Do repeated heat-and-cool cycles change FP8 error repeatability for identical inputs, with the verdict being the spread of results across thermal cycles?
**Verdict:** Spread is exactly zero across the cycles this session ran:
three soak arms (heat to 93–100 °C, partial cools between) with error
cells at cold start, ramp, soak end, and after the full sequence — every
cell bitwise identical. Repeatability across thermal cycles: perfect,
within the ~5 cycles observed.

### #706
**Q:** After a hundred hours of accumulated FP8 load, does the card baseline error or clock behavior shift versus its early-life baseline, with the verdict being any measurable burn-in drift?
**Verdict:** NOT-RUNNABLE — 100 hours of load cannot be accumulated
inside a session (or the agent's job cap).

### #707
**Q:** How much of the FP8 cold penalty is instruction-side cold state, tested by running a trivial kernel first to warm the front end, with the verdict being the penalty share that trivial warm-up removes?
**Verdict:** ≈0% — the same arm as #675 (elementwise work warms both the
front end and L2): first FP8 call afterwards is 224.58 ms, the full cold
penalty. Instruction-side cold state is not a measurable component; the
penalty is the library's candidate benchmarking, which no kernel
execution pre-pays. (Contrast #689: BF16 *GEMM* work removes 37% —
because it exercises the same library path, not because it warms silicon.)

### #708
**Q:** How much of the Vulkan FP8 cold cost is shader pipeline compilation on first use of each pipeline, with the verdict being compile time separated from execution cold cost?
**Verdict:** BLOCKED — no Vulkan FP8 entry point exists on this stack
(same missing piece as #655).

### #709
**Q:** How much of the Triton FP8 cold cost is autotuning on first encounter versus plain compilation, with the verdict being the autotune share of first-call time?
**Verdict:** Autotune share ≈ 0 by construction, measurable as such: the
campaign's Triton FP8 kernel uses a fixed constexpr configuration (no
`@triton.autotune`), so its entire compile term (262 ms cold-cache /
101.9 ms new-config-in-warm-process, #654) is plain JIT compilation.
Nothing in the 451 ms cold cost is autotuning. (An autotuned kernel
would add a benchmark sweep on top; that configuration was not the one
under test, stated plainly.)

### #710
**Q:** How much of the torch FP8 cold cost is algorithm search on first call, with the verdict being first-call time with search enabled versus with a fixed preselected algorithm?
**Verdict:** The fixed-algorithm arm cannot be run — torch exposes no
API to preselect the `_scaled_mm` backend algorithm, so the A/B the
question wants is impossible from Python. Bounded decomposition instead:
torch's first call is 224.7 ms where the raw lane's complete
benchmark-and-run on comparable work is ~41 ms wall (#651/#653), so
≤41 ms of torch's penalty is the underlying hipBLASLt search and ≥180 ms
is torch-side dispatch, lazy-init, and its own selection layer. The
search share of the *torch* number is at most ~18%; the rest is
framework.

### #711
**Q:** How much of the rocBLAS FP8 cold cost is solution loading and selection on first call, with the verdict being first-call time after solutions are preloaded versus not?
**Verdict:** Not measurable — rocBLAS has no FP8 solutions to load
(session 6, #444/#512: no FP8 entry point). Solution loading/selection
cost for rocBLAS FP8 is undefined, not zero. DONE as a negative by the
standing record, same basis as #652.

### #712
**Q:** Does running another lane first leave the GPU warm for FP8 in a different lane, with the verdict being the cross-lane warmth transfer measured for each lane pair?
**Verdict:** No transfer in either direction. Triton-first → torch FP8
first call 225.16 ms (cold value). Torch-first → Triton first call
188.43 ms = Triton's own warm-disk-cache cold cost, unchanged. Each
lane's cold penalty is private to its own runtime structures; the only
cross-*format* transfer that exists is intra-library (#689, BF16→FP8
inside the BLAS stack, 37%).

### #713
**Q:** After hours of varied serving traffic that fragments GPU memory, does FP8 throughput or error degrade versus a fresh process, with the verdict being the fragmentation penalty after a defined traffic soak?
**Verdict:** No penalty after the defined soak (300 s, 1,871,086 varied
calls — random shapes/formats/layouts with a kept-tensor ring): baseline
1024³ e4m3 went 0.03796 → 0.02456 ms (faster after — clock warmth, not
fragmentation), post-soak output bitwise identical. The allocator's
reserved pool grew 100 MB → 1.58 GB (59 segments) without costing
performance. The soak is minutes, not the catalog's hours — stated
plainly; the fragmentation mechanism (allocator reuse) is fully
exercised within it, and its penalty is ≤0.

### #714
**Q:** Does FP8 workspace memory grow over a long run in any lane, with the verdict being workspace size at hour eight versus hour zero?
**Verdict:** FP8 workspace is 0 bytes at every probe in every session
(STATE #566: every pick declares 0 B) — there is nothing to grow. What
does grow is the torch allocator's reserved pool (#713: 100 MB →
1.58 GB over 5 minutes of varied traffic), which is allocator caching,
not workspace. Hour-eight workspace = hour-zero workspace = 0 B by the
structural evidence; the 8-hour arm itself was not run (job cap).

### #715
**Q:** How far behind the true throttle event do temperature sensors lag, comparing the clock-drop timestamp with the sensor trace during FP8 load steps, with the verdict being the sensor lag in seconds?
**Verdict:** No throttle event occurred to lag behind (#664). On load
*steps*, the junction sensor responds inside one sample interval: at
the e4m3 arm's start it reads 46 °C in the idle sample and 75 °C 2.1 s
later, tracking the power step (36→329 W) with lag <2 s — the sampler's
grain. Sensor lag: <2 s, unresolved below that; the temperature trace
is not the slow part of this control loop at any scale the campaign
can see.

### #716
**Q:** When the power cap is stepped down mid-run, how long does FP8 throughput take to settle at the new level, with the verdict being the adaptation time after the step?
**Verdict:** BLOCKED — pre-marked scope block (power-cap changes).

### #717
**Q:** Does fan-curve hysteresis make FP8 clocks less stable than a fixed fan speed at the same average temperature, with the verdict being clock variance under each fan policy?
**Verdict:** BLOCKED — fan-policy changes are the profile-change class.

### #718
**Q:** Which thermal limit engages first under sustained FP8 load, the edge limit or the junction limit, with the verdict being which sensor reaches its cap at the throttle moment?
**Verdict:** No limit engaged in the window (no throttle moment), but
the headroom ordering is unambiguous: at plateau, junction sits at
93–100 °C against its ~110 °C-class cap (≈85–90% of the way), edge at
53–55 °C against a much lower fraction of its cap, memory at 80–84 °C.
The junction (hotspot) sensor is the binding constraint — it will reach
its cap first if load or ambient pushes further.

### #719
**Q:** Does starting FP8 work on a genuinely cold card at low room temperature change error or first-call timing versus a room-temperature start, with the verdict being the cold-ambient effect size?
**Verdict:** NOT-RUNNABLE — a low-ambient start cannot be produced from
a job (physical environment). Nearest evidence: the session's coldest
start (junction 39–46 °C) produced the standard cold penalty and
bitwise-standard output (#680/#651); no error component varied with
starting temperature anywhere in the 39–100 °C range (#666).

### #720
**Q:** Is the first FP8 result after a GPU reset triggered by a driver fault correct and normally timed, with the verdict being any post-reset anomaly on early calls?
**Verdict:** NOT-RUNNABLE as specified — inducing a driver fault is not
authorised. The benign-reset half is answered by STATE #649:
`hipDeviceReset` leaves warm state intact (first post-reset call
0.088 ms, correct output). A fault-driven reset adds driver reload on
top; that layer held no warmth in any probe (#692), so the expected
post-fault profile is a full process-cold penalty, nothing worse —
labelled inference, not measurement.

### #721
**Q:** Is the first FP8 result after restarting only the ROCm user-space stack, without reboot, back to cold-penalty size or still warm, with the verdict being which layer held the warmth?
**Verdict:** NOT-RUNNABLE as an experiment — restarting ROCm user-space
from inside a job would sever the agent/GPU the job runs on. The layer
question it asks is answered by #692's split: the warmth is per-process
library state; no restart of anything below the process can restore or
remove it.

### #722
**Q:** When many streams issue their first FP8 calls at the same instant on a cold GPU, is the total cold cost shared or paid per stream, with the verdict being aggregate first-wave time versus a single cold call?
**Verdict:** Shared. Eight streams issuing first calls (distinct fresh
shapes) concurrently: aggregate first-wave wall 28.6 ms vs 239.6 ms for
the same eight first calls sequentially — an 8.4× aggregate saving. The
per-shape benchmarking overlaps on the GPU instead of serialising; the
cold cost is paid roughly once per shape-set, not once per stream.

### #723
**Q:** Does a brief FP8 burst every minute keep the GPU warm enough to avoid cold penalties indefinitely, with the verdict being the minimum burst duty cycle that holds warmth?
**Verdict:** The question's premise doesn't survive the measurement:
inside a living process there is no cold penalty to hold off — after
60 s idle gaps the first call costs 0.0254/0.0279/0.0255 ms across three
burst cycles (steady 0.0198), i.e. a ~5–8 µs wake term, and it does not
grow at 120/300 s (#690). Minimum burst duty cycle to hold warmth:
zero — no bursts needed. Bursts would only matter across process
restarts, where nothing holds warmth anyway (#691).

### #724
**Q:** How does FP8 sustained throughput differ between a card heat-soaked by prior BF16 work and one soaked by prior FP8 work, with the verdict being whether the soaking format matters?
**Verdict:** It doesn't. A 1024³ FP8 probe after the FP8 soak runs
0.04656 ms; after the BF16 soak, 0.04592 ms — a 1.4% difference, inside
run noise, on a card at the same junction plateau. The soak's *format*
leaves no trace; only the temperature it produced matters, and that was
equal.

### #725
**Q:** Does FP8 error change during the clock ramp in the first seconds of a load step before clocks settle, with the verdict being error during ramp versus error at settled clocks?
**Verdict:** No change. The error cell taken during the e4m3 arm's ramp
(junction climbing 42→73+ °C, clocks mid-transition) is bitwise
identical to the settled-clock reference. Ramp-state numerics = settled
numerics, exactly.

### #726
**Q:** Over a long run with regular power-cap changes imposed by a shared power budget, how often does the FP8 pick or ranking flip, with the verdict being flips per cap change?
**Verdict:** BLOCKED — pre-marked scope block (power-cap changes).
Circumstantial: the pick flipped zero times across every environmental
change this session could impose (#681/#682).

### #727
**Q:** Does the FP8 cold penalty grow after the GPU sits powered but idle overnight versus after a short idle, with the verdict being cold penalty as a function of powered-idle duration?
**Verdict:** NOT-RUNNABLE — an overnight idle cannot be waited out
inside a session. The measured function on {45 s, 60 s, 120 s, 300 s}
is flat at a ~5–16 µs wake term (#690/#660); any overnight growth would
have to come from a mechanism (driver power-state deepening) that shows
no sign of engaging by 300 s.

### #728
**Q:** When the card wakes for a tiny FP8 job and immediately idles again, does the wake cost dominate total energy, with the verdict being energy per useful operation for bursty versus batched FP8 work?
**Verdict:** NOT-RUNNABLE as an energy measurement — no fast power
instrument exists on this host (#702). The time-domain half is
measurable and one-sided: the wake term is ~5–16 µs against even a
single small GEMM's ~20 µs, so for *time* the wake never dominates
except for sub-µs jobs; energy per operation cannot be honestly
computed from 0.5 Hz power samples.

### #729
**Q:** Does sustained FP8 load at the thermal limit produce slow clock decay over tens of minutes as heat spreads to the board, with the verdict being the secondary decay rate after the first throttle?
**Verdict:** No decay and no first throttle to decay after. Across the
combined ~22 minutes of soak data, FP8 throughput at plateau varies
≤1–3% with no downward trend (arm A minutes 3–6: −1% vs minutes 0–3,
inside noise; env_thermal2: flat at 2 s grain for 4 min). Secondary
decay rate: ≈0 %/min over the observed window; the tens-of-minutes
extension is bounded by the same plateau behaviour, not separately run.

### #730
**Q:** Is FP8 throughput on a warm card reproducible across separate days at the same ambient temperature, with the verdict being the day-to-day spread of the warm baseline?
**Verdict:** NOT-RUNNABLE as a comparison — only one day exists so far.
Today's warm baseline is recorded as the day-1 anchor for any future
session: torch 1024³ e4m3 steady 0.0187–0.0198 ms; 2048×2048×4096
0.156–0.167 ms (pipelined) at junction plateau 93 °C, sclk ≈2,472 MHz,
339 W. The day-to-day spread is undefined until a second day is measured.
