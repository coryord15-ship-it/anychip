# Extension E1 — Bob's #18, #27, #29 (Nov 29, 2026, overnight chain)

Machine gate before the GPU-touching check: RAM free 22.08 GB, GPU dedicated/shared
589/137 MB (idle baseline), no llama processes running, LM Studio running empty.
End state verified identical: no llama processes, GPU 589/137 MB, RAM free 22.05 GB.
(Joe Link labeled all three jobs "failed" — the known v1.0 meta-save WinError 5
quirk; every job's output is complete through its DONE marker.)

## #18 — Is PR #32395 inside b12843?

**Verdict: ABSENT — the cm1 int8 MMQ shader fix is not in the official b12843 build.**

Evidence:
- Live GitHub API check (2026-11-29 08:48 UTC): PR #32395 "vulkan: reduce cm1 int8
  MMQ performance gap between AMD shader compilers" (Alex-JP-93) is **state: open,
  merged_at: null**. Created 2026-11-16, last updated 2026-11-18. Its head lives only
  in the author's fork (branch `20261116-vk-cm1-int8-mmq`); official releases are cut
  from ggml-org master, so unmerged code cannot be in one.
- b12843's release notes do not mention 32395 (Bob's suggested check) — the headline
  change is PR #32257 (llama-perplexity --kl-divergence --chunks).
- On-box binaries confirm identity: `llama-bench --version` reports
  "build 12843, commit 918fe468d". A byte scan of every .exe/.dll in the folder finds
  the string "32395" **zero** times. (The PR's changes are pure shader code compiled
  to SPIR-V — they carry no new string identifiers — so the scan alone would be
  non-discriminating; the open/unmerged PR state is the decisive evidence.)

What this means: the +14–19% AMDVLK (Windows-driver) Vulkan prefill gain the PR
measures on a 9070 XT is still on the table. It arrives only when the PR merges and a
release is cut after it — or by building the PR branch, which Bob scoped at ~1 h and
which remains Cory's call.

## #27 — PCIe link and Smart Access Memory (read-only)

**Verdict: PCIe 5.0 x16 at full negotiated width and speed; Resizable BAR / SAM is ON. Nothing misconfigured.**

Evidence (all read-only Windows sources, target device PCI\VEN_1002&DEV_7550, the
present RX 9070 XT, driver 32.0.32029.2010):
- `DEVPKEY_PciDevice_CurrentLinkWidth = 16`, `DEVPKEY_PciDevice_MaxLinkWidth = 16`
- `DEVPKEY_PciDevice_CurrentLinkSpeed = 5` (PCIe Gen5, 32 GT/s),
  `DEVPKEY_PciDevice_MaxLinkSpeed = 5` — current equals max on both axes, no
  downgrade. (Read at idle; the reported negotiated state was already Gen5 x16.)
- Resizable BAR, three independent signals:
  1. ggml-vulkan's own device probe, printed by b12843's llama-bench:
     "AMD Radeon RX 9070 XT (AMD proprietary driver) | uma: 0 | **rebar: 1** | … |
     matrix cores: KHR_coopmat" — the backend sees the host-visible device-local heap
     that only exists with ReBAR on, which is exactly the path Bob's item cares about
     (llama.cpp Vulkan uses host-visible VRAM when available).
  2. AMD driver class key for the 9070 XT (class key 0000):
     `KMD_RebarControlMode = 1` (the iGPU entry reads 0).
  3. `DEVPKEY_PciDevice_BarTypes` present on the device.
- The Win32_PnPAllocatedResource memory-range cross-check returned no matching
  ranges (query limitation, not a counter-signal); the three signals above settle it.

Bob's estimate for this item was "~0 unless something is misconfigured" — confirmed:
nothing is misconfigured, so there is no speed hiding here. (Memory/power tuning was
explicitly out of scope — Bob's own ruling: driver settings are Cory's hands only.)

## #29 — test-backend-ops FLASH_ATTN_EXT perf

**Verdict: NOT RUN — the b12843 release does not ship test-backend-ops (or any backend-test binary).**

Evidence: full inventory of `D:\YourProject\moe-arm2\vulkan-official\b12843\`
(59 files) contains the usual release set — llama-bench, llama-server, llama-cli,
llama-perplexity, llama-quantize, llama-imatrix, llama-batched-bench, mtmd/llava
CLIs, ggml-*.dll — and **no test-backend-ops.exe** and no other test/ops binary.
Per the brief, nothing was built to replace it, so there are no FLASH_ATTN_EXT perf
numbers from this build. (Bob's framing suggested the Lemonade build as the place to
look for a shipped copy; that check was outside this link's scope.)
