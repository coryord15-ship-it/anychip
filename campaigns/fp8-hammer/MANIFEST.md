# FP8 Hammer — campaign manifest (written BEFORE the run, Dec 31, 2026)

**Order:** Cory, Dec 31, 2026, ~4:15 PM ET — "get super experimental in FP8" /
"hammer it — 2000 different FP8 tests."

**Scope:** RX 9070 XT (gfx1201) only, Linux boot, stock ROCm 7.2.4 primary
stack. The 5700 XT is explicitly OUT of this campaign (Cory's scoping) — no
5700 legs, no 5700 numbers anywhere in the results. Q-tip stays down; no model
loads (real-model *shapes* only, synthetic tensors). Nothing posts anywhere.

**What counts as one test:** one fully executed measurement cell with a
correctness check against an FP32/FP64 reference (stored-input FP64 reference,
house protocol) and a recorded verdict — speed ratio, error, pick, hang,
no-solution, unsupported, or crash. A cell that the stack refuses is a verdict,
not a skip. The executed total is reported as-run; it is never padded or
rounded to 2,000.

**Designed total: 2,026 cells** across 9 families (arithmetic below, auditable).

**As-run (appended Dec 31, 2026, after completion): 1,990 cells executed** —
F3 closed at 114 of ≤150 (its refinement brackets needed 36 of ≤72 cells);
all other families ran at full design. Verdicts: FP8-HAMMER-VERDICTS.md;
chronology: FP8-HAMMER-LOG.md; per-family results files alongside this
manifest.

**Protocol (house rules, inherited from waves 2–4):** GPU work serialized, one
test at a time; `TENSILE_AUTO_GSU_ALGO=1` on every 9070 run; device selected
BY NAME ("9070 XT"), never by assumed index; pick and best both
correctness-checked (both-sides rule); per-test timeout with a watchdog — a
hang is a verdict and costs minutes, never the campaign; streaming progress
output (agent kills silent jobs at 600 s); degenerate calls run in isolated
processes so a segfault is a recorded verdict, not a campaign-killer.

**Vehicles:**
- hipBLASLt direct (C++ harness `fp8bench`, built on the wave-4
  `top5pick`/`wave4_bench` Prob/timeAlgo/refCheck protocol) — families
  1, 2, 3, 5, 7, 8, and the native leg of 9. FP8 via
  `HIP_R_8F_E4M3` / `HIP_R_8F_E5M2`, per-tensor scalar scales (=1.0 unless a
  family says otherwise), output FP32 where the stack allows it (fallback
  BF16, recorded per cell).
- PyTorch 2.11.0+rocm7.2 (`~/torch211-venv` on the PC, `_scaled_mm` — the
  route that produced the wave-3 census FP8 numbers) — families 4, 6, and
  the split-accumulation legs of 9.

**Correctness thresholds (FP8):** quantization floor for e4m3 on the house
dyadic inputs is rel-L2 ≈ 0.03 (wave-4 #4 measured ≈0.026). Cells record raw
rel-L2 and max-abs error; rel-L2 > 0.08 is flagged SUSPECT, > 0.25 WRONG.
Reference accumulates the *stored* (encoded) inputs in FP64, so input
quantization is excluded — the error measures accumulation + output rounding
only, same as waves 2–4. For big outputs the reference check is sampled
(≤ 4,096 output elements, full-K dots), disclosed per cell.

---

## F1 — FP8 pick hunting (480 cells)

Head question: does the 17× worst-pick species (wave-2 #34, FP16/BF16) bite
FP8? Protocol: heuristic candidates (request 16), time the top 8, check pick
and best, ratio = pick time / best time.

60 shapes × 4 orientations (NN/NT/TN/TT) × 2 formats (e4m3/e5m2) = **480**.

Shapes (M×N×K):
- squares: 64³, 128³, 256³, 512³, 1024³, 2048³ (6)
- K-heavy: 128×128×4096, 128×128×16384, 256×256×8192, 512×512×4096,
  512×512×16384, 256×256×16384 (6)
- long-K tiny (the #34 species' home): 4×4×65536, 16×2×1048576, 4×4×262144,
  8×8×131072, 16×16×65536, 32×4×1048576, 2×2×262144, 64×64×65536 (8)
- decode rows: 1×4096×6656, 1×6656×4096, 1×19968×6656, 1×256×6656,
  1×2048×2048, 1×1024×4096 (6)
- prefill-ish: 512×4096×6656, 4096³, 2048×2048×4096, 1024×4096×2048,
  4096×11008×4096, 8192×2048×2048 (6)
- skinny/tall: 4096×64×4096, 64×4096×4096, 8192×32×8192, 32×8192×8192,
  1024×128×16384, 128×1024×16384 (6)
- odd/unaligned: 100³, 96×80×1000, 384×384×1000, 1000³, 136×72×4104,
  520×264×2056 (6)
- flat/batch-like: 16384×128×512, 32768×64×256, 8192×256×1024,
  2048×512×512 (4)
- mid generic: 640³, 768×768×2048, 1536³, 896×1152×3072, 1152×896×1024,
  3072×768×768 (6)
- K-boundary: 256×256×32768, 256×256×131072, 512×128×524288,
  128×512×524288 (4)
- fillers: 192³, 2048×512×8192 (2)

## F2 — NN gap map / coverage census (320 cells)

Orientation × shape coverage: heuristic candidate count, first-pick solution
index, workspace demand, and whether any candidate actually runs. This is the
evidence base for the planned "no fast FP8 kernel in NN" GitHub draft — the
claim gets a map, not a sentence.

40 shapes × 4 orientations × 2 formats = **320** (heuristic + first-candidate
run check per cell; cheap by design so the grid can be wide).
Shapes: 20 drawn from the F1 grid + 20 coverage probes chosen to stress
alignment and small dims: K ∈ {1, 2, 4, 8, 24, 40, 100, 1000, 4104} at
128×128; M or N ∈ {1, 3, 7, 15} at K=4096; 33×33×33; 1023×1023×1023;
2049×2049×2049; 4097×127×8192; 127×4097×8192.

## F3 — Long-K crossover (≤ 150 cells)

FP8 vs BF16 at the same shape, bracket where FP8 stops winning (wave-4 #8
saw FP8 104 TF vs BF16 133 TF at long K on the ROCm lane — endpoints only;
this family finds the flip K). Evidence base for the second planned GitHub
draft.

Coarse ladder: K ∈ {256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536,
131072, 262144, 524288, 1048576} (13) × geometries (M×N) ∈ {128×128,
512×512, 1024×256} (3) × formats {e4m3, e5m2} (2) = 78 cells (each cell also
times BF16 at the same shape — the comparison is inside the cell).
Refinement: ×1.25 steps around each observed flip, ≤ 12 extra K values × 3
geometries × 2 formats = ≤ 72 cells. **Designed max 150; executed count
reported as-run.**

## F4 — Scale-mode experiments (192 cells)

Per-tensor vs per-row vs per-block-32 vs per-block-128 scaling: error and
speed. Modes (4) × input distributions (4) × shapes (6) × formats (2) =
**192**.
Distributions (real-tensor-like, generated in FP32 then quantized):
gaussian N(0,1); gaussian + outlier channels (1% of channels ×30 — the LLM
activation pattern); uniform [−4,4]; heavy-tail (Student-t, df=3).
Shapes: 512×512×4096, 2048×2048×4096, 128×128×16384, 1024×4096×2048,
4096×11008×4096, 256×256×8192.
A cell records: quantization rel-L2 of both operands, GEMM rel-L2 vs the FP32
reference GEMM, and speed where a real GEMM path exists for that mode
(per-tensor via `_scaled_mm`; per-row/block via the best route the stack
exposes — hipBLASLt scale modes if the 7.2.4 headers/runtime accept them,
else block-split GEMMs; "no native path" is a recorded verdict, with the
emulated-path speed labelled as such).

## F5 — Real-model shapes (200 cells)

Glimmer 1.5 (from its own master-inventory.json: hidden 6656, head_dim 128,
Q 4096, KV 256, intermediate 19968, vocab 202048) — 8 GEMM types:
q (N=4096,K=6656), k (256,6656), v (256,6656), o (6656,4096),
gate (19968,6656), up (19968,6656), down (6656,19968), lm_head (202048,6656).
× M ∈ {1, 512, 4096} × orientations {NT, TN} × formats (2) = 96;
plus M=16384 prefill: 8 × 1 × 2 × 2 = 32. Glimmer subtotal 128.

Qwen4 (VERIFIED Dec 31 in the recon jobs against the PC's own copy,
`/mnt/nvme-stage/Joe/linux-home/models/qwen4-35b-a3b-unbound-exl3-16gb/
config.json` — a hybrid variant, NOT stock Qwen3-30B-A3B: hidden 2048,
40 layers = 30 linear-attention + 10 full-attention, full-attn heads
16 × head_dim 256, KV heads 2, linear-attn K heads 16 × 128 / V heads
32 × 128, 256 experts top-8 with moe_intermediate 512, shared expert 512,
vocab 248320): 6 GEMM types:
full-attn q (4096,2048), full-attn kv (512,2048), full-attn o (2048,4096),
expert gate/up (1024,2048), expert down (2048,512), lm_head (248320,2048).
× M ∈ {1, 512, 4096} × {NT, TN} × (2) = 72. Qwen4 subtotal 72.
(The pre-recon draft of this section guessed stock-Qwen3 dims — 32×128
heads, 128 experts × 768, vocab 151936. The PC's config corrected all of
them; the cell count is unchanged.)

Protocol: pick-vs-best-of-8 like F1. **F5 total 200.**

## F6 — Role splits (96 cells)

e4m3 weights × e5m2 activations, the reverse, and both matched pairs:
combos (4) × shapes (8) × distributions (3: gaussian, outlier-channel,
heavy-tail) = **96**. Error-graded vs the FP32 reference GEMM on the same
stored inputs, speed recorded. Weights operand uses weight-like stats,
activation operand uses activation-like stats (the split is the point).

## F7 — Hostile inputs (96 cells)

The wave-3 #44 battery in FP8: input classes (4: rand uniform [−1,3);
wide sign×10^U(−6,2); denormal-heavy; floored |x|∈[0.01,1]) × K ∈ {4096,
65536, 262144} (3) × shapes {128×128, 256×256} (2) × orientations {NT, NN}
(2) × formats (2) = **96**. Per-cell timeout 120 s enforced by the driver;
a hang is recorded as a hang with the exact cell coordinates. (Wave-3 #44
found FP16 long-K hangs on rand/wide inputs and rel-L2 = 1.0 on denormal
inputs; FP8's behaviour under the same battery is unmeasured.)

## F8 — Wave-5 flavors in FP8 (380 cells)

- **Prime dimensions:** 12 prime/near-prime shapes (e.g. 1027×1031×1033,
  509×521×4099, prime ladder over the F1 families) × 4 orientations × 2
  formats = 96. Pick-vs-best protocol.
- **Leading-dimension traps:** 8 base shapes × trap side {lda+1, ldb+1} (2)
  × 4 orientations × 2 formats = 128. Pick-vs-best at padded LD vs the
  unpadded baseline recorded in the same cell.
- **Degenerate calls:** cases {M=0, N=0, K=0, 1×1×1, K=1, M=1&N=1,
  D aliases A, D aliases B} (8) × orientations {NN, NT} (2) × formats (2)
  = 32. Each case in an isolated process; verdict = status code / clean /
  garbage / crash, recorded per case. Correctness check applies wherever an
  output exists.
- **Batch ladder:** B ∈ {1, 100, 1000, 16384, 65536, 139776, 200000} (7)
  × shapes {16×1×3 (the #38 tiny shape), 128×128×4096} (2) × formats (2)
  = 28. Strided-batch; per-GEMM time + pick identity per B (does the
  B=139,776 algo-hash flip from #38 exist in FP8?).
- **Workspace flips:** 16 shapes × orientations {NN, NT} (2) × formats (2)
  = 64. Each cell compares the heuristic pick at workspace 0 vs 32 MiB
  (flip = verdict data, ratio recorded both ways).
- **Cold-vs-warm picks:** 16 shapes × formats (2) = 32. Fresh-process first
  heuristic pick vs the pick after warm-up GEMMs, NT. Drift = verdict.

## F9 — Accumulation (112 cells)

Configs (7): native full-K (FP32 accumulate, the stack default) + K-split
into {2, 8, 32} chunks with partials accumulated in {FP32, FP16} (6).
× shapes (8: 512×512×4096, 128×128×16384, 256×256×65536, 1024×1024×8192,
2048×2048×4096, 64×64×262144, 4096×4096×4096, 128×512×131072) × formats (2)
= **112**. Verdict per cell: rel-L2 vs the FP64 reference (error growth of
reduced-precision accumulation, priced exactly), plus time.

---

## Count summary

| Family | Cells |
|---|---|
| F1 pick hunting | 480 |
| F2 NN gap census | 320 |
| F3 long-K crossover | ≤ 150 |
| F4 scale modes | 192 |
| F5 real-model shapes | 200 |
| F6 role splits | 96 |
| F7 hostile inputs | 96 |
| F8 wave-5 flavors | 380 |
| F9 accumulation | 112 |
| **Designed total** | **≤ 2,026** |

## Deliverables

Per-family results files in this folder, `FP8-HAMMER-LOG.md` (chronology +
incidents), and `FP8-HAMMER-VERDICTS.md`: the FP8 worst-pick headline, the NN
gap map summary, the long-K crossover K per geometry/format, the scale-mode
verdict, and the true executed test count. QUEUE.md gets a campaign section
recording the order and status. Nothing posts anywhere; draft material for
the two GitHub items (F2/F3 evidence) returns to the parent with the results.
