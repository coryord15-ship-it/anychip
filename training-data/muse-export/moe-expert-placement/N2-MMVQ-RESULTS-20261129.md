# N2 — MMVQ toggles on decode (Bob review #14, §5 N2)

**Run:** Nov 29, 2026, ~12:43–12:46 PM EST, via Joe Link (jobs `20261129-124308-n2-mmvq` and `20261129-124437-n2-mmvq-rep`).
**Verdict: HELPS.** Both MMVQ toggles beat the default on decode, past Bob's ±1% keep line, in both arm orders. `GGML_VK_DISABLE_MMVQ=1` is the winner: **tg128 ~201 → ~207 tok/s (+~3%)**, prefill unchanged. It goes in the recipe. The open question from the knob sweep (which never touched the MMVQ path) is closed — and not as a wash.

## Method

- Official Vulkan b12843 `llama-bench.exe` (`D:\YourProject\moe-arm2\vulkan-official\b12843`), Qwen3-Coder-30B-A3B UD-Q3_K_XL, full GPU.
- Protocol mirrored exactly from `knob-sweep.py`: `-ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -p 512,4096 -n 128 -d 0 -r 5 -o json`, fresh process per arm, all pre-existing `GGML_VK*`/`GGML_CUDA*` env vars scrubbed before each arm's env was applied.
- Clean-machine gate before every arm and at the end: RAM free > 8 GB, GPU shared < 400 MB, dedicated < 2,500 MB, no llama processes, LM Studio empty. **Every gate passed on the first attempt** (RAM free 20.16–20.46 GB; GPU 624 MB dedicated / 83 MB shared at idle). Max shared memory sampled during any run: 104 MB — no spill anywhere.
- Because pass 1 came back with the surprising result that *both* toggles beat the default, a second pass was run with the **arm order reversed** (force, disable, baseline) to exclude any order/drift artifact before claiming a recipe change.

## Results — tg128 (decode) and pp4096 (prefill), tok/s ± stddev across 5 reps

### Pass 1 (order: baseline, disable, force)

| Arm | tg128 | Δ vs baseline | pp4096 | Δ vs baseline |
|---|---|---|---|---|
| Default (no env) | 200.96 ± 1.69 | — | 4,061.24 ± 6.81 | — |
| `GGML_VK_DISABLE_MMVQ=1` | **207.12 ± 1.63** | **+3.06%** | 4,059.14 ± 8.30 | −0.05% |
| `GGML_VK_FORCE_MMVQ=1` | 205.60 ± 1.66 | +2.31% | 4,058.87 ± 7.69 | −0.06% |

### Pass 2 (order: force, disable, baseline)

| Arm | tg128 | Δ vs baseline | pp4096 | Δ vs baseline |
|---|---|---|---|---|
| `GGML_VK_FORCE_MMVQ=1` | 205.73 ± 1.72 | +2.16% | 4,059.95 ± 7.28 | +0.07% |
| `GGML_VK_DISABLE_MMVQ=1` | **207.16 ± 1.65** | **+2.88%** | 4,059.46 ± 7.25 | +0.06% |
| Default (no env) | 201.37 ± 1.67 | — | 4,057.20 ± 8.33 | — |

### Two-pass means

| Arm | tg128 | Δ | pp4096 | Δ |
|---|---|---|---|---|
| Default | 201.16 | — | 4,059.22 | — |
| `GGML_VK_DISABLE_MMVQ=1` | **207.14** | **+2.97%** | 4,059.30 | +0.00% |
| `GGML_VK_FORCE_MMVQ=1` | 205.66 | +2.24% | 4,059.41 | +0.00% |

(pp512 tracked pp4096: 4,535–4,564 across all six runs, no arm effect.)

## Reading

- **Decode:** the same-session baseline (200.96 / 201.37) sits right on the established b12843 figure (~201, inside the ±0.2% cross-process noise floor), so the comparison base is sound. Both toggles clear the ±1% keep line in both passes and both orders; disable-M
...[truncated 2089 chars]