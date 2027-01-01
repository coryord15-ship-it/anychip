# AnyChip Suite — Battery Queue

**Status: RUNNING. Session 1 complete Jan 1, 2027 (~12:14–1:00 PM ET);
session 2 complete Jan 1, 2027 (~2:05–2:30 PM ET); session 3 complete
Jan 1, 2027 (~2:35–3:00 PM ET); log in BATTERY-LOG.md.** Session 3:
Layer 2 block formats graded (MXINT8 best block format; NVFP4 beats
MXFP4; E4M3FN boundary resolved — clamp through exactly 464.0, NaN
above; 2:4 verdict stands, #1018 ratio answered); the NT-divergence
WHY-OWED CLOSED (back-to-back queueing overlap past the Infinity
Cache; isolated NT rate stands); C1 harness items run (orientation
ranking inverts on the scalar lane; a ~2 s single-dispatch cap on
this RADV stack walled the 2048³ cells — recorded as the result);
C7 iGPU lane FIXED and landed guarded (feature-query device
creation; FP8-via-FP16 error is the FP16 storage step, ~3e-04);
C4/C5 vehicle legs run (decoder-side FP8 ~5× encoder-side;
feedback-channel quantization diverges to 0.99 while write-once
stays at 0.0027; MLA latent = equal damage at 1/8 the bytes).
26 ledger flips — end state DONE 1828 · QUEUED 168. Session 2: Layer 0 references built + GGUF oracle
live; Layer 1 tails (mixed FP8 WMMA present + executing; HIP integer
shader GEMM class); the 4096³ census discrepancy RESOLVED (cell-
identity error — orientation, not clocks); Layer 2 opened (storage
grades on real Qwen4 weights reproduce the campaign S0 anchors
exactly; FNUZ 0x80 = NaN correction landed in refs/; bit-flip family
run — the FP32 block scale is the highest-leverage word in a block);
C1 legs ran on RADV (#270 DONE; native-FP8 grading leg walled at the
compiler column — glslang 15.1 + spirv-tools v2025.1 both predate
GL_EXT_shader_float8); C2 legs held on the vehicle wall (no complete
HF checkpoint on the PC's Linux side — Cory's staging call).
**Gate:** satisfied — the WHY phase completed and Cory gave the word
(~12:14 PM ET, Jan 1, 2027: "Start the all-format battery"). Session 1
ran Layer 0 (anchor graded SOUND; validity gate written to
VALIDITY.md), the Layer 1 census for the subset-first set, the #67
exposure census, the Infinity Cache cliff sweep (cliff at exactly
64 MB combined footprint), the data-dependent timing leg (throughput
data-independent; power is NOT — zeros understate ~40%), Grok's five
verification items (two root discoveries: the WHY dense-int TOPS
were 2× MAC-inflated, and all WHY substrate readings sit ~1.67×
under today's stamped-clock reruns), and the shared-setup freed
items (C6 #1917 DONE, C6 #1795 DONE, C2 vehicle smoke PASS, #1766
MIGraphX flipped to QUEUED on Cory's lift). Remaining layers and
freed items continue in session 2+ per the orders below.

**Companion files:** FORMAT-ROSTER.md (the 56 formats + 7 methods),
GRID-RULES.md (the taxonomy, counted applicability, distilled size).

---

## Execution order — the audit's layers, not catalog order

The battery runs in dependency order (ANYCHIP-ORDER-AUDIT.md). Within each
layer, formats are **batched by shared substrate** so censuses and harnesses
are built once per archetype, not once per format.

### Layer 0 — Exact-math references (build phase, no grading)
One reference implementation per format family, fp8ref-pattern
(definition-exact arithmetic, self-checked before use):
- [ ] Odd-split float reference (parameterized sign/exp/mant — covers FP8
      FNUZ ×2, FP6 ×2, FP4 E2M1/E1M2, and the five prior-run splits)
- [ ] Block-scale reference (E8M0 scales; MX family + NVFP4 two-level)
- [ ] Integer/ternary/binary reference (incl. saturation/wrap semantics)
- [ ] GGUF dequant references per type (llama.cpp's own dequantizers as the
      definition — read, not reimplemented)
- [ ] FP128/FP80 CPU anchor bindings (libquadmath-class)
- FP8's reference (fp8ref/fp8bulk) already exists and is the template.
- **Reference-check (Grok addition, Jan 1, 2027):** the FP64 reference
  itself gets spot-checked with double-double arithmetic on long-K cases —
  every error grade in the program rests on that anchor, so the anchor gets
  graded too. This was already gap-list item #1 ("grade the grader"); Grok
  converged on it independently, which is noted as a good sign, not a
  coincidence to hide.
  - [x] **DONE Jan 1, 2027 (session 1): anchor SOUND** — DD reference
        self-check exact; FP64 GEMM error 1.6e-11 max at K=65,536,
        scales with the terms under 5.4e9:1 cancellation; headroom
        ~1.3e8× under the finest grade it certifies. BATTERY-LOG.md.

### Layer 1 — Substrate census + memory placement (the battery's first family)
Per format × layout × lane: existence grid (which paths run at all),
allocation behaviour, bandwidth by access pattern, LD/alignment ladder,
transpose cost. **Batching:** all torch-lane floats together; all emulated
small floats together; block-scaled together; GGUF via the llama.cpp vehicle
once. This layer settles every TO-MEASURE in FORMAT-ROSTER.md — including
TF32's real route, FNUZ's route, the alleged INT4 matrix path, and FP64's
rate ratio. No layer-2+ cell for a format starts before its layer-1 row
exists.

**Two added legs (Grok additions, Jan 1, 2027):**
- **Infinity Cache cliff sweep:** working-set sizes swept explicitly
  across the 9070 XT's 64 MB Infinity Cache boundary — bandwidth/latency
  by access pattern must be measured *across* the cliff, not just on
  either side of it.
  - [x] **DONE Jan 1, 2027 (session 1):** D2D copy climbs to 1,340 GB/s
        at 32 MB per buffer, drops in ONE step to ~521 GB/s at 40 MB —
        the cliff is exactly the 64 MB combined src+dst footprint.
- **Data-dependent timing:** zeros vs random bits vs real weights at the
  power cap — do the synthetic-tensor timings the census collects hold on
  real checkpoints, or does the data itself move the clock/power budget?
  - [x] **DONE Jan 1, 2027 (session 1):** throughput data-independent
        (≤3%); POWER strongly data-dependent — zeros understate real-data
        power ~40% (BF16 155 W vs 259 W; FP8 208 W vs 372 W). Rule
        written into VALIDITY.md. Heavy-tail arm was a labelled
        synthetic; no checkpoint tensor swept (later layers take one).

**Added leg (Cory's promotion, Jan 1, 2027 — daily-research idea #67,
~/workspace/anychip-daily-research/2027-01-01.md):**
- **Hidden-instruction exposure census:** the census above grades through
  libraries; WHY sessions 1–2 (Jan 1) proved a whole layer sits below
  them — INT4 WMMA (370.4 TOPS issue-rate, no rocWMMA/hipBLASLt path)
  and all 11 SWMMAC variants (iu4 sparse K=64 at 416.1 effective TOPS)
  were real in silicon and invisible to every library-level probe. This
  leg compile-probes the AMDGCN builtin families directly (matrix,
  sparse-matrix, packed-dot, conversion): enumerate what the compiler
  accepts for the card, verify each instruction actually appears in
  disassembly, constant-fill the survivors, and record three registry
  columns — *in silicon / in compiler / in a library you can call*. It
  is a standing method, not a one-off: the census applies it to every
  future format, and it re-runs on toolchain change (substrate-expiry
  discipline).
  - [x] **FIRST PASS DONE Jan 1, 2027 (session 1):** 41 builtin names
        probed with control pairs, 21 present, Tier-2 disassembly
        verified. Headline: FP8 WMMA's real spelling is the 16x16x16
        name (K=16 op) and rocWMMA DOES instantiate it (library ✓),
        unlike INT4 WMMA/SWMMAC; the figures quoted in this leg's text
        above (370.4 / 416.1) are the WHY sessions' unstamped readings —
        see the BATTERY-LOG verification section for the corrected,
        stamped substrate numbers. Records: s1_exposure*.json.

**The emulation rule (Cory, Jan 1, 2027; full text in GRID-RULES.md §1):**
a format whose census row comes back with no native path is not dropped —
it moves to the emulation track and is graded on faithfulness to its own
definition first (bit-exact, or near with the gap stated; specials
included), then on emulation cost vs the nearest native format. "No native
path" is a census finding, never a verdict of "can't."

### Layer 2 — Storage behaviour
Code-class censuses, floor/ceiling census (the campaign's "danger is the
floor" test, per format), scale statistics, window-fit grading on the shared
real-weight tensors (Glimmer + Qwen4 checkpoints, the campaign's S0 anchor
protocol). The prior-run splits' storage grades slot in here as
already-measured and are cited, not re-run.

**Two added legs (Grok additions, Jan 1, 2027):**
- **Posits + logarithmic formats + takum — ONE shared accuracy-only
  session:** LUT decode, graded on real-checkpoint error only, no
  performance work (nothing runs them natively, so there is no speed to
  grade). This settles the absence flagged in FORMAT-ROSTER.md §8: if
  8-bit posits or 4-bit log formats beat E4M3 / E2M1 on real weights, that
  is a result in itself and it feeds DZX's lookup-table idea.
- **Bit-flip family:** single-bit-flip injection into each format's stored
  representation, graded graceful vs catastrophic (which formats shrug off
  a flipped bit, which ones explode). Consumer GDDR6 has no ECC — for home
  AI this is a practical-risk family, not a curiosity.

### Layer 3 — Conversion lanes
Lane-schism sweep per format: torch-GPU / torch-CPU / Triton / HIP intrinsic
(+ Vulkan where a path exists) — in-range agreement, over-range behaviour,
specials handling, NaN policy per lane. The standing rule from W36 rides
here: **an emulation lane's "clean" verdict never counts for tensors that
can carry NaN; specials are checked on the native lane.**

**Added leg (Grok addition, Jan 1, 2027) — vendor-conversion emulation
lane:** emulate *other vendors'* FP8 conversion semantics (NVIDIA's
saturation / NaN behaviour) as an emulation lane on our card. This extends
the lane-schism work and turns desk-checked-only CUDA-side portability
claims into graded results — without owning the card. It rides the
emulation rule: the emulated lane is graded faithful-first against the
vendor's documented semantics.

### Layer 4 — Compute
Pick atlas per format (candidate enumeration, FP64 both-sides checks),
accumulator autopsy (the campaign ACCUM family distilled), orientation and
LD economics, mixed-format pairs. Tested card never grades itself.

**Added hunt (Grok addition, Jan 1, 2027) — batch invariance:** picks
flipping with batch size are measured; whether the *outputs* change
bit-for-bit across batch size and split-K on gfx1201 is not. This is the
LLM-serving nondeterminism problem, and it is almost unmapped on RDNA 4.
Grade: for a fixed input set, are outputs bit-identical across the batch /
split-K ladder, per format — and where they are not, which axis moves them.

**Added grade (Cory's promotion, Jan 1, 2027 — daily-research idea #68,
~/workspace/anychip-daily-research/2027-01-01.md) — hardware sparse-WMMA:**
grade 2:4 structured sparsity through the real `v_swmmac_*` instructions,
fed from memory at real shapes — not the register-resident issue-rate rig
that confirmed them in WHY session 2. Arms: dense WMMA vs sparse WMMA on
the same operands (fp16, iu8, iu4, fp8 pairings) at decode-row and prefill
shapes, with the 2:4 compression cost (metadata build + operand packing)
charged honestly, error graded vs the FP64 anchor. Pre-registered bar:
sparse must beat dense end-to-end, compression included, or it joins the
closed list with the hardware path named. Every prior sparsity closure
(masked, zero-skip, block-sparse — inventions #5) was a software path;
this is the first grade of the hardware path.

### Layer 5 — State & roles
Per format, only where a vehicle exists (GRID-RULES ROLE class): KV/state
behaviour, serving legs, training legs, role grading (weights / activations
/ KV / router / optimizer state — the campaign's per-role map, per format).
GGUF types run their quality + serving panels here through llama.cpp;
methods run their equal-bits panels here.

### Layer 6 — Mechanism hunts
Any anomaly the battery itself surfaces goes on a WHY-OWED list from day
one (same discipline as the campaign's), worked after the layer that
produced it — never allowed to block the grid.

### Capstone — fresh-run validation
One single-launch suite run on the 9070 XT, graded against the hand-built
record (FP8 campaign + this battery's first pass) as the answer key. Only a
suite that reproduces the known map earns trust on an unmapped card.

### Paper projection — Strix Halo (Grok addition, Jan 1, 2027; no card time)
Once battery data exists, project the 9070 XT results onto a
bandwidth-capped roofline at ~256 GB/s — a Strix Halo profile. Paper math
off measured battery numbers, predicting how each format would fare on the
unified-memory box before any money moves. No GPU time, no new
measurements; every projected figure is labeled a projection.

---

## Standing rules (Cory's, binding on every session)

- One GPU job at a time; jobs print progress/heartbeat ≤120 s and stream
  output; per-leg checkpointing; results land as files, not chat dumps.
- Q-tip stays down unless Cory orders a load; bounded test loads with
  verified unload are covered by the blanket go.
- The 5700 XT is out of this battery unless Cory says otherwise; if he does,
  its legs run only through his emulated paths, fix state verified first,
  and 5700 material goes to the personal record only — never GitHub.
- Nothing posts anywhere. Drafts and findings come to Cory first.
- Notify Cory of INTERESTING finds only (contradicts the record / reveals a
  mechanism / practical risk / feeds DZ4–DZX / postable). Everything is
  recorded regardless; recording is not the filter.
- Hand-verify each family as it is automated into the suite (GRID-RULES §5).
- The emulation rule (GRID-RULES §1): no format is skipped for lacking a
  native path — it goes to the emulation track, graded on faithfulness
  (specials included; the EMUL #1884 / W36 NaN hazard applies), then cost.
- Token discipline: coordinators resume from the suite's own ledger files;
  no re-derivation of settled counts.

## After the battery

Per Cory's recorded sequence: the three prepped AMD repo tests
(~/workspace/github-bot-scan/first-tests/, tracked goal_34d54ccc4a37) run
third, and DZ4's slot is re-decided with Cory — the battery's FP4 and
block-scaled legs are DZ4's evidence base.

---

## Unblocked by audit (Jan 1, 2027)

**Source:** ~/workspace/anychip-probes/fp8-2000-run/BLOCKED-AUDIT.md — Cory's
order to audit every blocked test in the program ("we should test everything
and see what falls out"). Of the campaign ledger's 183 BLOCKED, **90 are
runnable** once the builds below exist; they enter the work queues here,
grouped by unblocking build. **Same gate as the rest of this queue:** the
WHY phase completes first and Cory gives the word. Queued, not executed.
~~The 93 hard blocks stay blocked with their conditions stated in the audit
§2.5~~ — **superseded the same day by Cory's zero-blocked order; see the
section below.**

### Runnable now — no build needed (6)
- **#268** (ACCUM) — direct-library hipBLASLt bitwise comparison vs torch
  _scaled_mm. Its "headers not installed" premise is dead: session 7
  compiled against /opt/rocm headers and WHY-phase HIP harnesses build
  routinely. (Audit class b.)
- **#1636, #1655, #1670, #1673, #1678** (SERVE) — blocked with no reason
  recorded; nothing is missing. Preempt/resume leg, mixed code+prose
  capture, client-side latency leg, mixed-length scheduler sim,
  special-token prompt leg — all run in existing vehicles (miniature torch
  engine / fp8cap pipeline). (Audit class a.)

### Build C1 — custom Vulkan FP8 shader harness (26)
270, 354, 447, 546, 547, 655, 708, 956, 1018, 1108, 1345, 1374, 1487,
1621, 1661, 1700, 1701, 1709, 1754, 1755, 1767, 1791, 1792, 1793, 1860,
1916. One harness (GLSL/SPIR-V compute, FP8 extensions or packed emulation)
unblocks the whole Vulkan cluster; fold in a one-shot premise re-check
(does any built library expose FP8 now?) as the build's first step.

### Build C2 — fake-quant FP8 inference harness (28)
238, 260, 1351, 1367, 1415, 1424, 1425, 1438, 1440, 1453, 1454, 1468,
1469, 1478, 1479, 1480, 1483, 1606, 1607, 1608, 1628, 1639, 1649, 1650,
1651, 1662, 1679, 1688. The DZ4 plan's fake-quant prototype is this build's
core; a streaming/offload substitution vehicle covers the Glimmer-sized
legs. Real-model legs still respect the fixes-first gate where it applies.

### Build C3 — fine-tune vehicle, real checkpoint (3)
1573, 1591, 1592 — LoRA with CPU-offload/streamed weights. Fixes-first
gate note applies.

### Build C4 — small vehicle models for absent architectures (7)
1117, 1133, 1134, 1160, 1298, 1341 (one small open enc-dec, one
multimodal, one MLA checkpoint through the miniature engine — downloads
need Cory's okay) + 1107 (split forward implemented in the miniature
engine).

### Build C5 — mixed-precision batch, miniature engine (1)
1604.

### Build C6 — installs / builds not present (11)
1704, 1705, 1756, 1795, 1796, 1797, 1861, 1917 (nightly/PR-head/source
builds), 1746, 1757 (sanitizer/debug builds), 1580 (Unsloth-style fused
FP8 training). Downloads/installs follow the tool-shelf rule (Cory's okay).

### Build C7 — iGPU vehicle via alternate lane (3)
1875, 1876, 1939 — the iGPU exists; the torch/HIP lane crashes on it.
Vulkan-compute or raw-HIP single-device vehicle.

### Build C8 — FP8 GGUF type for the house llama.cpp tree (1, heaviest)
1708.

### Runnable via emulation (4)
1713, 1714, 1789, 1790 — FP8 convolution error questions via im2col over
the native FP8 GEMM lanes, faithful-first per the emulation rule. The
native MIOpen FP8-conv absence stands as a census fact, not a block.

---

## Zero-blocked (Jan 1, 2027 — Cory's order, supersedes every "blocked" above)

**The principle, Cory's words in substance: there is no BLOCKED status.
"It should be 0 blocked ever, there shouldn't be a way to block; just run
it, get the report good or bad."** A missing lane, library, device, or
boot state is a run path to name or a wall to report as the RESULT — never
a resting state. The only NOT-RUNNABLE that survives is a question Cory
himself settled (e.g. #1766 MIGraphX — his decision, not a block).
**Superseded Jan 1, 2027 (~12:41 PM ET): Cory lifted the testing half
of the MIGraphX settlement ("lets run all the mi stuff too") — #1766
is QUEUED with the on-box MIGraphX install as its run path, and no
NOT-RUNNABLE items remain. The settlement's no-upstream-submission
half stands: nothing MIGraphX-related is submitted or posted
upstream, and a leg whose run path would require an upstream
interaction records that wall as its result.**

**What was done (Jan 1, 2027, zero-blocked build-out):**
- All 8 unblocking builds were built: `~/workspace/anychip-probes/
  fp8-2000-run/zero-blocked/` — C2 fake-quant harness (28 items), C1
  Vulkan FP8 shader harness (26), C6 staged gated installs (11), C4
  vehicle models (7), C3 fine-tune vehicle incl. block-streaming
  OffloadTrainer (3), C7 iGPU alternate lanes (3), C5 mixed-precision
  batch (1), C8 FP8 GGUF type design + compiled reference (1; full
  integration sized honestly at 2–4 days in its DESIGN.md).
- Ledger reclassification applied via build_ledger.py only: **198 items
  flipped BLOCKED/NOT-RUNNABLE → QUEUED, each with its run path named**
  (builds C1–C8; 5700 via Cory's emulated paths — his Jan 1 order lifts
  the Dec 31 scope-out for this population, fix state verified first;
  power/profile legs queued as "runs when Cory is home, his order counted
  as the go, flagged for his veto"; Windows-boot legs scheduled for the
  next Windows boot; second-GPU/second-machine/tensor-parallel legs run
  every leg the box supports and close with the wall as the result).
  8 more (268, 1636, 1670, 1673, 1713, 1714, 1789, 1790) were already
  completed by WHY session 2 before the flip pass reached them.
- **Ledger state after: DONE 1797 · ANSWERED 4 · QUEUED 198 ·
  NOT-RUNNABLE 1 (#1766) · BLOCKED 0** (2,000-line invariant intact).
  **Revised the same day, battery session 1:** session 2's final
  completions moved DONE to 1799 / QUEUED 196, and the MIGraphX lift
  (above) flipped #1766 to QUEUED — **end state DONE 1799 ·
  ANSWERED 4 · QUEUED 197 · NOT-RUNNABLE 0 · BLOCKED 0.**

**Run order for the freed population** (behind the WHY phase, same gate
as the rest of this queue): C6 quick checks first (1917 presence check,
1795 local build), then the build clusters in item order — C2 legs, C1
legs, C4/C3/C5/C7 legs, C6 source builds, C8 integration — then the
5700-emulated population, power legs when Cory is home, Windows-boot legs
at the next boot, wall-as-result legs last in each family.
