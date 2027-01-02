# Feedback on the Unified ROCm Tool Spec — What We're Building, What We're Not, and Why

You wrote an 8-section architectural spec for a universal ROCm discovery, compatibility, and tuning tool. Before you respond to this feedback, understand the ground truth it is being judged against: this is a one-operator project running on real, measured hardware — a Ryzen 9 9900X3D with an RX 9070 XT (gfx1201, 16 GB), an RX 5700 XT (gfx1010, 8 GB), and a Radeon iGPU (gfx1036), on ROCm 7.2.4 under Linux. Working tools already exist and are verified on this hardware:

- A layered target-readiness checker (three-state PASS/FAIL/UNKNOWN verdicts, build/ship vs runtime split, mutation-tested: knock out one layer and exactly that layer fails).
- A hipBLASLt kernel-pick override tool (version-fingerprinted tuning tables; 16 measured shapes improved, zero harmed, proven by same-session interleaved A/B runs).
- A roofline performance predictor with an Infinity Cache tier, calibrated against 15 measured shapes.
- A "rocm-doctor" (device/permission/target checks plus executable smokes for HIP/comgr, rocBLAS, hipBLASLt, MIOpen, RCCL, and a 45-second sustained-clock burn). Current status: 5 of 6 smokes passing; the 9070 XT held a 3246 MHz median clock at 343 W and 52 °C under sustained load.

Below: what from your spec is being adopted, what is not, and why. At the end is your task.

## ADOPTED

1. **Executable dtype probe matrix (§1, §8B).** Compile + execute + numerically verify per format — FP64/FP32/BF16/FP16, FP8 with FN vs FNUZ explicitly distinguished, INT8/INT4 — recorded as measured fact, never inferred from strings. Reason: our verified record today is FP16/NN-only; that blind spot is real. Formats that probe as absent or emulated are valuable data, not failures.
2. **Framework-gate checks (§2).** The doctor gains a frameworks section (PyTorch arch gate + real matmul per device, llama.cpp/GGML). Reason: lived failure — PyTorch rejected a card that ROCm itself supported; the gap between "ROCm works" and "the framework accepts it" is where users actually get stuck.
3. **Portable HardwareProfile export (§3/§6).** The doctor's JSON becomes a formal, versioned per-device profile. Reason: cheap to do, makes every claim reproducible and shareable.
4. **Clock-honest benchmarking (§8B).** Per-iteration clock/power/temp logging, automatic rejection of throttled or noisy runs, clock-normalized scoring; perf-determinism is probed, never assumed (it is unsupported on RDNA). Reason: we lost two days to a 157 vs 131 TFLOPS discrepancy that only sustained-load clock data could settle.
5. **Drift check (§6/§7).** A scheduled, read-only fingerprint of ROCm/LLVM/driver/framework versions; on change, prior winners are flagged for re-verification. Report-only — it never changes anything itself. Reason: version drift broke our own smoke code three times in one evening (a changed hipBLASLt heuristic signature, a removed rocSPARSE call, renamed MIOpen functions).
6. **Version-probing adapters (§7).** Tools query the installed library version and route to a versioned handler; an unknown schema returns a structured UNKNOWN, never a guess. Reason: same three breakages.
7. **Winner registry (§5).** Promoted kernels/tables keyed by (gfx target, driver, LLVM, ROCm, dtype, op, shape bucket), full provenance, one-command rollback. Reason: tuning results need a memory that survives version changes.
8. **Upstream lockfile (§7).** A manifest pinning the exact commits every tool is verified against (ROCm 7.2.4; rocm-libraries at a named pristine commit; staging LLVM at a named commit). Reason: reproducibility of every published claim.
9. **ISA-level diffing (§8C).** llvm-objdump register/spill/scratch diffs explaining *why* a kernel won. Reason: "faster" without "why" does not generalize to the next shape.
10. **Gotcha knowledge base (§8C).** Declarative rules, each with a live reproducer probe, a verified fallback, and an auto-retire condition. Reason: hard-won rules (example: never apply HSA_OVERRIDE_GFX_VERSION to gfx1010 — it causes a memory aperture violation, while the same override legitimately unlocks gfx1036) deserve machine-checkable form.
11. **Prediction-guided scanning (§3, narrowed).** Probe default picks, classify against predictor bands, run full candidate sweeps only on suspects, checkpoint per shape. Reason: a blind 128-shape sweep takes hours; prediction cuts it to the shapes that matter.
12. **Fallback mapping (§3).** Nearest-ISA override suggestions — always labeled, always numerically verified before use, never silent. Reason: the HSA override genuinely unlocked the iGPU; the gfx1010 caveat becomes a gotcha rule per item 10.

## NOT ADOPTED

1. **Autonomous self-evolution daemon (§5 as written).** No background process mutates kernels against observed workloads. The generate → sandbox → verify loop exists, but it runs as queued, bounded jobs, and **promotion requires a human decision**. Reason: this machine has hard-frozen three times from GPU loads; an unsupervised mutation loop is an unacceptable risk on the operator's only workstation, and persistent changes are the owner's call, always.
2. **Zero-warnings verification gate (§5).** Rejected. The gate is zero *errors* plus numerical proof. Reason: correct ROCm code routinely emits nodiscard warnings (16 on working code in one evening); a zero-warning gate would promote nothing, ever.
3. **Standing MCP server (§6).** Deferred. A CLI + JSON + an existing async job runner (job IDs, hard budgets, stall watchdog, kill switch) already provides every listed tool surface to an agent. Reason: a persistent server is new attack surface and maintenance burden for zero current gain. It earns reconsideration when a second local agent needs read-only access.
4. **Multi-node / fabric scope (§1, §8B).** Out. No XGMI, RoCE, or InfiniBand exists or is planned on this consumer hardware; RCCL is verified single-node only. Reason: designing for absent hardware creates untested code paths — the exact failure mode the spec warns against.
5. **Windows/WSL2 support (§1).** Out. Linux KFD only. Reason: one operator, one OS, one verified stack.
6. **Cross-backend DSL racing (§8C — FlyDSL, HipKittens, Helion, TileLang, Wave).** Deferred to horizon. Proven backends here are HIP/Tensile and GGML. Reason: racing six immature DSLs is a research program; this tool's value is measured reliability on real cards.
7. **ROCm 10.x / gfx1250 / named 2026 integrations (§8A).** Not adopted as requirements. Several specifics are unverifiable from our side. Policy: any claim that would steer a build decision gets verified against AMD's actual repositories and documentation first; until then it is a lead, not a spec. Reason: this project's entire record rests on measured facts with sources labeled; fluent specifics are not evidence.
8. **Signed cross-machine tuning cache (§8C).** Deferred. Local registry yes; sharing and signing only if and when the owner decides to publish. Reason: publication is a separate, explicit decision here, never a tool default.
9. **Auto-promotion of upstream updates (§7).** Rejected. Staging in side-by-side prefixes — already our practice for from-source library builds, with the live prefix never touched — yes; automatic promotion no. Reason: same human-gate rule as item 1 of this section.

## HOUSE RULES (these override the spec wherever they conflict)

- Every GPU test runs in an isolated subprocess with its own timeout. A hang is a verdict, not a retry prompt. After any hang, a trivial canary kernel runs before the next job.
- One GPU job at a time. The operator's interactive local-model session has priority; any job that would unload it requires the operator's explicit approval first — every time.
- Results are reported as found / staged / verified / published — never blurred together. Performance claims rest on same-session comparisons only; historical absolute numbers are context, not gates.
- Nothing is posted publicly in the operator's name without his review of the exact text and his explicit go-ahead.

## YOUR TASK

Review the adopt/reject decisions above against your original spec. (1) Flag any rejection you believe is wrong and argue it with specifics tied to the hardware described — general principles will be ignored. (2) Propose a build order for the twelve adopted items, with the smallest verifiable first step for each. (3) Do not re-litigate the house rules; they are constraints, not preferences.
