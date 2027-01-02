# AnyChip wave 4 — #49 Workspace audit of real serving stacks (Dec 31, 2026)

**Verdict: SPLIT — llama.cpp leg RAN: its hipBLAS workspace is a fixed internal constant (4 or 32 MiB by branch), set once per stream, not user-configurable and not shape-varied — so the #37 workspace-flip family is unreachable from llama.cpp config, and per #42 the serving shapes don't intersect that family anyway. LM Studio leg: BLOCKED-ON-WINDOWS-BOOT (by design; the box stayed in Linux per orders).** Raw: PC ~/wave4-results-g4 + g4b/g4c greps of the wave-4 build tree (~/wave4-llama/src, b1-6ea86e8).

## llama.cpp leg (ggml-cuda tree with the HIP vendor mapping)
- `ggml/src/ggml-cuda/common-context.cuh:263-272`: on first use per device/stream, the context allocates a cuBLAS/hipBLAS workspace of **32 MiB** (one branch) or **32 MiB on Hopper-class / 4 MiB otherwise** (the other branch), then calls `cublasSetWorkspace` (→ `hipblasSetWorkspace` via vendors/hip.h) once. There is no config key, env var, or per-shape adjustment.
- Consequence for #37: the raw-harness flips happen when workspace crosses specific values (0 vs 8388608 in the wave-3 panel). A serving stack pinned to one fixed workspace sits on ONE side of every flip permanently. It cannot be tuned into the fast side from configuration — and it also cannot fall off a cliff when a prompt changes, because the workspace never changes. The flip risk is a library-API-consumer risk, not a llama.cpp risk.
- Consequence for shapes: production decode/prefill shapes on the audited models (Glimmer #42 panel, Qwen4 serving) are NT GEMMs at batch 1–128; the measured flip family is FP32 TN at K=16384 — no intersection found.

## LM Studio leg
Not run: LM Studio is a Windows application and the brief forbids rebooting/booting Windows in wave 4. Its hipBLASLt situation is separately on record (the LM Studio libhipblaslt.dll has no library tree; ROCBLAS_USE_HIPBLASLT=0 — 9070 fixes ledger #10), so the expected finding is "falls back to rocBLAS wholesale," but that is a record citation, not a wave-4 measurement. The leg stays open until a Windows-boot window exists.
