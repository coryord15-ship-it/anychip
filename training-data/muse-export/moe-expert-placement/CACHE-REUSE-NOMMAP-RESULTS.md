# Cache Reuse (#24) + No-Mmap A/B (#26) — Results

Run: night of Nov 28–29, 2026, ~03:22–03:31 EST, via Joe Link.
Engine: official Vulkan b12843 (`D:\YourProject\moe-arm2\vulkan-official\b12843\`).
Subject: UD-Q3_K_XL (Qwen3-Coder-30B-A3B-Instruct, 13.81 GB), full GPU offload.
All timings are server/bench-reported. Wall-clock figures are recorded only where labelled "secondary."

Jobs: `20261129-032553-cache-nommap2` (main), `20261129-032812-cache-nommap-fix` (flag forensics), `20261129-033028-cache-nommap-fix2` (load-mode none arm). Scripts: `~/workspace/joe-link/cache-nommap.py`, `cache-nommap-fix.py`, `cache-nommap-fix2.py`. (The fix job shows "failed" in Joe Link — the known v1.0 meta-save WinError 5 label; its output is complete and its payload ran to the end.)

---

## Item #24 — Prompt-cache reuse

Setup: `llama-server -ngl 99 -fa 1 -c 16384 -ctk q8_0 -ctv q8_0 -np 1 --cache-reuse 256`, chat completions, temperature 0, 48 tokens generated per request. Single slot, so all three requests shared one KV slot — the agent-loop shape Bob's item targets.

Prompts:
- **Req 1** — the standard ~3,652-token steam-engine passage (same text as the earlier batteries) + "Summarise the passage in one sentence."
- **Req 2** — the identical passage and instruction scaffold, only the closing question swapped ("Name three inventions or machines mentioned in the passage."). Total prompt 3,666 tokens.
- **Req 3 (control)** — a completely different ~2,900-token passage (deep-ocean text, generated for this test), same instruction scaffold.

| Request | Prompt tokens (total) | Tokens actually processed (prompt_n) | Prompt eval (server log + API agree) | Prompt rate | Gen (48 tok) |
|---|---|---|---|---|---|
| 1 — full prompt | 3,665 | 3,665 | 1,077.8 ms | 3,400 tok/s | 274.1 ms |
| 2 — same prefix, new suffix | 3,666 | **17** | **45.69 ms** | 372 tok/s (on the 17) | 271.7 ms |
| 3 — control, different prompt | 2,904 | 2,888 | 680.4 ms | 4,244 tok/s | 269.8 ms |

**Verdict: prefix reuse engages, and the saving is ~96% of prompt-processing time.**
- Req 2 reprocessed only the divergent tail: 17 of 3,666 tokens (3,649 reused, 99.5%). Prompt eval fell 1,077.8 ms → 45.69 ms — **1,032 ms saved per turn, a 23.6× faster prefill** on a ~3.7K-token prompt. The saving scales with prompt length: at agent-loop prompt sizes (10K+ tokens) the same mechanism skips proportionally more.
- The control proves it's really the prefix: req 3 reused only 16 tokens — exactly the shared instruction scaffold + chat-template head — and paid full price for the rest (680 ms for 2,888 tokens). No warm-server free lunch.
- Generation speed was unchanged across all three (~271 ms / 48 tok), as expected — reuse is a time-to-first-token win, not a decode win (matches Bob's "zero for tok/s numbers" note).
- Honest limit: the shared prefix here was *unshifted* (divergence only at the tail), so this test exercises the standard prompt-cache path. `--cache-reuse 256` was enabled, but its chunk-shifting contribution (reuse when a middle chunk moves) was not separately isolated.

## Item #26 — no-mmap A/B

**Build fact first:** b12843 has **no `-mmp` / `--no-mmap` flags** — both error out (`llama-cli`: `error: invalid argument: --no-mmap`; llama-bench prints usage and exits 1). Loading is controlled by `-lm, --load-mode <auto|none|mmap|mlock|mmap+mlock|dio>` (default `auto`). Bob's test as written cannot run on this build; the no-mmap equivalent is **`--load-mode none`** (weights read fully into RAM, no mapping). The arms below use that.

Protocol: `llama-bench -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -p 512,4096 -n 128 -d 0 -r 5`, fresh process per arm, gate before each arm. Load time: llama-bench prints no load-time figure and b12843's llama-cli no longer prints a perf load-time line, so load is measured as **process start → results-table header** (the header prints after model load; timed in the job script and labelled as this proxy — it includes device init + model load, and the first result row arrived in the same output flush).

| Arm | pp512 (tok/s) | pp4096 (tok/s) | tg128 (tok/s) | Load proxy (start → table header) |
|---|---|---|---|---|
| mmap (default, `--load-mode auto`) | 4,548.96 | 4,059.03 | 201.11 | 6.66 s |
| no-mmap (`--load-mode none`) | 4,542.41 | 4,057.33 | 201.39 | 4.84 s |
| Delta | −0.14% | −0.04% | +0.14% | −1.82 s |

Extra load-proxy samples (short protocol, 1 rep): `--load-mode none` again 4.37 s; explicit `--load-mode mmap` 6.32 s. Short-protocol speeds matched too (pp512 4,648 vs 4,632; tg128 198.1 vs 198.2).

**Verdict: Bob's "mmap can cost on Windows" claim is REFUTED on this box and build — keep the default.**
- Steady-state speed is identical: every delta sits inside the ±0.2% Vulkan bench noise floor measured in Batch 1. mmap costs nothing; `--load-mode none` buys nothing.
- Load time shows no mmap penalty either — if anything the two `none` samples loaded ~1.5–2.3 s *faster* than the mmap/auto samples. Small sample, warm page cache, proxy metric — read it as "no load penalty observed for either mode," not as a proven no-mmap load win.
- Practical upshot: load mode is a non-issue for the Q3 on this machine. The 51-tok/s-class collapses Bob's item was guarding against were RAM exhaustion (already covered by the clean-machine gate), not mmap paging — consistent with every gated run tonight sitting at 22+ GB free RAM.

## Gate log

Every arm ran behind the clean-machine gate (free RAM > 8 GB, shared GPU < 400 MB, dedicated < 2,500 MB, no llama processes); all checks PASS, no discards:

| Check | RAM free | GPU dedicated | GPU shared | Llama procs |
|---|---|---|---|---|
| item24 server start | 22.14 GB | 589 MB | 137 MB | none |
| item26 mmap arm | 22.15 GB | 589 MB | 137 MB | none |
| item26 no-mmap arm | 22.13 GB | 589 MB | 137 MB | none |
| fix / fix2 jobs (all arms) | 22.0–22.1 GB | 589 MB | 137 MB | none |
| final | 22.12 GB | 589 MB | 137 MB | none |

## PC state left behind

Clean: server stopped, no llama processes remain, GPU at idle baseline (589 MB dedicated / 137 MB shared), 22.1 GB RAM free, LM Studio running empty and untouched, nothing installed or changed on disk.
