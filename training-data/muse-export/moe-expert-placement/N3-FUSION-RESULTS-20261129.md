# N3: Vulkan kernel fusion — what it buys on decode

**Date:** Nov 29, 2026, ~11:06–11:11 AM EST (N-queue link 1,
Bob's order per review #15 §2)
**Question (Bob #14 §5, N3):** `GGML_VK_DISABLE_FUSION=1` vs
default on tg128 — if turning fusion off costs ~10%, the
~17% glue-op share in the N1-corrected profile is real
headroom, and the figure fills the last blank in the #33270
comment draft (Draft B).

## Verdict

**Disabling fusion costs 17.56% of decode.** Default
200.87 tok/s → fusion-off 165.59 tok/s, both ±1.60, no
overlap between the arms' sample ranges. That is well past
Bob's ~10% line: the glue-op overhead is real headroom, and
Draft B's `[±x]%` blank is **−17.6%**.

The perf-logger pair (same llama-cli protocol as the N1
profile) shows where it goes: dispatches per token more
than double (**821 → 1,829**), and the glue families grow
from ~885 µs/token (~17% of the token, fusion on) to
~2,309 µs/token (~35%, fusion off) — a **+1,425 µs/token**
glue increase that accounts for the entire fusion-off
slowdown (logger token total +1,374 µs; matmul and
attention lines are unchanged within logger noise).
Fusion is already buying back a chunk the size of the
whole remaining glue share; the ~17% that survives fusion
is the fusion-resistant remainder.

## Protocol

- Binary: official Vulkan b12843 `llama-bench.exe`
  (`D:\YourProject\moe-arm2\vulkan-official\b12843\`)
- Model: UD-Q3_K_XL (13,806,312,608-byte GGUF in the
  LM Studio models tree)
- Bench args (both arms, fresh process per arm):
  `-ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -p 0 -n 128 -d 0
  -r 5 -o json` (tg128)
- Arm A: default environment (all `GGML_VK_*` scrubbed).
  Arm B: `GGML_VK_DISABLE_FUSION=1`, nothing else changed.
- Clean-machine gate before every arm — PASS on attempt 1
  for both: RAM free 21.0 / 20.98 GB, GPU 623.9 MB
  dedicated / 97.9 MB shared (idle baseline), no llama
  processes, LM Studio empty.
- Shared GPU memory sampled through both runs: peak
  103 MB in each arm — no spill, no discards, no reruns.
- Bench-reported timings only.

## Bench results (authoritative)

| Arm | tg128 (tok/s) | ± stddev | Samples |
|---|---|---|---|
| A — default | **200.87** | 1.60 | 198.62, 199.78, 201.82, 201.83, 202.31 |
| B — fusion off | **165.59** | 1.60 | 163.05, 164.95, 166.67, 166.70, 166.60 |

- Delta: **−35.28 tok/s = −17.56%** throughput with
  fusion disabled.
- In time per token: 4,978 µs → 6,039 µs (**+1,061 µs,
  +21.3%**). Equivalently, fusion is worth **+21.3%**
  throughput over the unfused build.
- Arm A replicates the standing b12843 tg128 record
  (201.04, knob sweep) within 0.1%.

## Perf-logger pair (which glue ops grow)

Fusion-off run: `llama-cli`, `-ngl 99 -fa 1 -t 12`,
prompt "write a quicksort in C", `-n 64 --no-warmup`,
`GGML_VK_PERF_LOGGER=1` + `GGML_VK_DISABLE_FUSION=1` —
the batch2-perf invocation verbatim plus the fusion flag,
parsed with N1's exact parser (decode blocks 2+, 63
blocks). Raw log: `D:\YourProject\moe-arm2\
vk_perf_fusion_off.txt` (the fusion-on `vk_perf.txt` was
not touched). Logger absolutes run slow (logger token
6,535.8 µs vs 5,161.8 µs fusion-on, +26.6%); shares and
deltas are the usable figures, and the bench A/B above is
the authoritative speed delta.

| Family | Fusion ON (N1) | Fusion OFF | Change |
|---|---|---|---|
| Glue total | ~885 µs (17.1%) | ~2,309 µs (35.3%) | **+1,425 µs** |
| Dispatches/token | 821 | 1,829 | +1,008 |
| Norms (RMS_NORM + its MUL) | 500.0 µs, fused lines | 362.0 µs RMS_NORM + 466.9 µs separate MUL = 828.9 µs | +329 µs |
| Residual adds | MULTI_ADD 115.3 µs (48 disp.) | ADD 620.9 µs (432 disp.) | +506 µs |
| Routing | TOPK_MOE fused 167.5 µs | ARGSORT 123.2 + SOFT_MAX 115.0 + DIV 94.3 + SUM_ROWS 80.1 + CLAMP 55.5 = 468.1 µs | +301 µs |
| RoPE | fused into norm lines | ROPE separate, 136.5 µs (96 disp.) | +137 µs |
| SET_ROWS | 56.6 µs (48 disp.) | 157.2 µs (96 disp.) | +101 µs |
| Expert matmuls | 2,147.2 µs (gate/up 1,282.1 + down 865.1) | 2,118.9 µs (gate/up 1,276.4 + down 842.5) | −28 µs (noise) |
| Dense matmuls | 1,830.4 µs | 1,828.6 µs | unchanged |
| Flash attention | 299.5 µs | 278.9 µs | noise |

Reading: every microsecond of the fusion-off penalty is
in the small glue ops, exactly the families fusion exists
to merge — the unfused build splits each fused norm into
RMS_NORM + MUL, the MoE routing into five separate ops,
and every residual add into its own dispatch (432 ADD
dispatches/token vs 48 fused MULTI_ADD). The matmuls —
the bandwidth-bound part — do not move. This is the
mechanism behind the bench delta, not a second estimate
of it.

## For Draft B (#33270 comment)

- The bracketed line can now read: "`GGML_VK_DISABLE_FUSION=1`
  changes decode by **−17.6%** (200.9 → 165.6 tok/s,
  tg128, ±1.6 both arms)."
- Supporting figures from the logger pair: dispatches
  per token 821 (fused) vs 1,829 (unfused); glue share
  ~17% fused vs ~35% unfused; expert matmuls unchanged.
- Bob's conditional is met with margin: the cost of
  losing fusion (17.6%) is larger than the ~10% he
  posited, so the glue-overhead headroom claim in the
  comment is, if anything, understated — with fusion
  fully off, small-op overhead is ~35% of the token.

## Housekeeping / final state

- Final gate PASS: no llama processes, GPU back at idle
  baseline (623.9 MB dedicated / 97.9 MB shared), RAM
  free 21.0 GB, LM Studio running empty and untouched.
- Nothing installed or changed on the PC. One deliberate
  new file in the working area: `vk_perf_fusion_off.txt`.
  Scripts live Joe-side: `~/workspace/joe-link/n3-fusion.py`,
  `~/workspace/joe-link/n3-perf.py`,
  `~/workspace/joe-link/n3-perf-parse.py`.
- Jobs: `20261129-110623-n3-fusion`,
  `20261129-110824-n3-perf`, `20261129-111030-n3-perf-parse`
  (the first and third carry the known v1.0 "failed" label
  from the meta-save WinError 5; both outputs are complete
  with DONE markers and are trusted on that basis).
