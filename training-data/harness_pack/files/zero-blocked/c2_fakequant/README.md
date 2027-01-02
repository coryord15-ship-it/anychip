# Build C2 — fake-quant FP8 inference harness (frees 28 ledger items)

**Zero-blocked build, Jan 1, 2027.** The single most common "no vehicle"
block in the late campaign: llama.cpp has no FP8 weight type and the 59.6 GB
Glimmer HF checkpoint does not fit the 16 GB card for a torch serve. This is
the DZ4 plan's fake-quant route (PLAN.md §3), built once, generalized — DZ4
eats from the same harness (its encode/decode plugs into `fq.py`'s
substitution and perplexity code unchanged).

## Contents

- `codec.py` — NumPy FP8 codec (E4M3FN + E5M2), semantics matched exactly to
  the campaign reference `harness/fp8ref.py` (verified exhaustively by
  `smoke_codec.py`, including the one point where the lanes themselves
  diverge — the E5M2 top-midpoint tie — where the codec follows fp8ref).
  Clamp-before-cast everywhere; NaN inputs are mapped to NaN codes **and
  counted** (W36: never silently erased). One recorded deviation from
  fp8ref: −0.0 encodes to 0x80, following the measured lanes (FMT #11),
  where fp8ref's `quantize()` shortcuts to 0x00.
- `fq.py` — torch harness: `quantize_weight` (per-tensor / per-row /
  block-32 scales; scale-rounding direction switch), `FakeQuantLinear`,
  `substitute()` with per-layer / per-expert / name / module-class
  selectors, `ActQuantizer` with switchable rounding modes (rne /
  stochastic / trunc — the conversion-mode switch #260 needed),
  `perplexity()`, `generate()` with constraint hooks, a built-in JSON
  bracket constraint (#1628/#1688), and `SessionPool` (concurrent-session
  measuring vehicle for #1606/#1607/#1608).
- `fq_stream.py` — streaming substitution for oversized checkpoints:
  mmap safetensors reader (dependency-free), tensor-at-a-time fake-quant,
  per-layer masks, writes a BF16 fake-quantized checkpoint + manifest
  (per-tensor rel-L2, NaN counts). The masked variants are servable by
  llama.cpp after the house GGUF convert — that is the Glimmer route for
  the MODEL legs. Verified locally by `smoke_stream.py`.
- `smoke_codec.py`, `smoke_stream.py` — VM-local smokes (NumPy only).
  **Both PASS (Jan 1).**
- `smoke_fq_pc.py` — PC torch smoke (substitution, selectors, act modes,
  NaN policy, session pool). Runs under `~/torch211-venv` via ls-submit,
  in an agent-idle gap only.

## Which items it frees

238, 260 (perplexity / rounding-mode end-task legs — the harness itself was
their named missing piece) · MoE expert substitution 1415, 1424, 1425, 1438,
1440 · per-layer substitution (MODEL) 1453, 1454, 1468, 1469, 1478, 1479,
1480, 1483 (via `fq_stream.py` masks for Glimmer; in-memory `substitute()`
for checkpoints that fit) · FP8 serving legs 1606, 1607, 1608, 1628, 1639,
1649, 1650, 1651, 1662, 1679, 1688 (SessionPool + generate + constraints) ·
grammar/task-scored legs 1351, 1367.

Gate note (unchanged): MODEL/TRAIN real-model runs were also sequenced
under the fixes-first rule. This build removes the *vehicle* block; the
gate is a sequencing rule, stated here so nobody mistakes the harness for
a gate lift.

## Standing rules inherited

Fake-quant grades information loss only — **no speed claim may ever be made
from this harness** (DZ4 PLAN §3). Every substitution report lists modules,
scales, and NaN counts. Q-tip is never the vehicle.
