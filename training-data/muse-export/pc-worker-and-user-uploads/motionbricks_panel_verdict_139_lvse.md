# MotionBricks Panel Verdict

## Panel verdict

The highest-value next move is **diagnosis**, followed by batch-one specialization and constant folding—not speculative operator replacement. Your census makes "some transformer op is unsupported" an inadequate explanation, but it does not yet prove that data-dependent shapes caused DirectML's refusal. Operator-table coverage is not the same as acceptance of every node instance, and a CPU assignment is not necessarily evidence of an unsupported operation. ORT assigns work through execution-provider capability checks on actual nodes and subgraphs.

I would authorize one bounded DirectML investigation and, separately, inspect NVIDIA's newly released source/checkpoint route for running the model directly in your already-proven ROCm PyTorch environment. I would not invest in an ONNX-to-PyTorch reverse conversion before inspecting the official exporter. NVIDIA now provides SOMA checkpoints and the source used to export the bundled ONNX models.

Your CPU result remains the only demonstrated success on this exact model and machine: 26.7 ms median, correct golden behavior, and no nonfinite outputs. Nothing in the public sources establishes a GPU success for your exact SOMA model hash.

## 1. What the refusal establishes—and what it does not

The error establishes that the finalized session contains CPU-assigned nodes while CPU fallback is forbidden. It does not identify those nodes, establish why they were assigned there, or prove that the large numerical kernels cannot run on DirectML. Your strict failure is useful evidence; it is not yet a diagnosis.

Likewise, `session.get_providers()` reports registered providers, not a node-by-node execution map. It must not be used as proof of GPU execution.

### Ranked hypotheses to test

These are diagnostic priorities, not measured probabilities:

1. Shape/index bookkeeping assigned to CPU, including work that may be cheap or preferable to perform there.
2. Particular node instances rejected because of shape, type, constant-input, or other capability constraints—even though their operator names appear in the support table.
3. Genuinely value-dependent tensor extents in the token-generation path.
4. Placement changes introduced by optimization or fusion.
5. A provider/driver defect.

The census supports investigating the first three, but cannot distinguish them. In particular, "333 Reshapes receive a computed Concat" does not tell us whether those shapes are constant-foldable, input-shape-dependent, or dependent on numerical values computed during inference. Those are different problems.

## 2. First experiment: allow a split only to observe it

Create a separate diagnostic harness that permits explicit DML-plus-CPU execution. Keep the acceptance harness unchanged.

Use the documented DirectML session settings, verbose logging, profiling, and a batch override:

```python
import onnxruntime as ort

so = ort.SessionOptions()
so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
so.enable_mem_pattern = False

so.log_severity_level = 0
so.log_verbosity_level = 1
so.enable_profiling = True
so.optimized_model_filepath = "diagnostic.optimized.onnx"

so.add_free_dimension_override_by_name("batch_size", 1)

session = ort.InferenceSession(
    "mmm_v6_soma_fp32.onnx",
    sess_options=so,
    providers=[
        ("DmlExecutionProvider", {"device_id": 0}),
        "CPUExecutionProvider",
    ],
)

# Run both frozen generations through your existing harness.
# Then obtain the profile:
# profile_path = session.end_profiling()
```

DirectML requires sequential execution and memory-pattern optimization disabled. Microsoft also explicitly recommends known input dimensions and documents free-dimension overrides as a way to improve folding, initialization, and graph optimization. Verify that device 0 is actually the RX 9070 XT rather than assuming adapter ordering.

For this diagnostic session, omit your `session.disable_cpu_ep_fallback` setting. This is not relaxing the success criterion: it is allowing the session to exist so that you can inspect what happened.

### What to collect

- Verbose initialization logs containing placement information.
- Profiling events with node name, operator, provider, and timing where exposed.
- The optimized graph.
- Both generations' correctness results.
- A separate, profiling-disabled timing run.

There is an important reporting limit: compiled/fused EP partitions may appear as single executable nodes. Do not claim that one profile event gives separate hardware timing for every original ONNX node. For exact original-node coverage, maintain a mapping from original nodes to optimized nodes/partitions; if the public diagnostics do not expose enough information, instrument the matching ORT source build. ORT explicitly permits EPs to claim compiled subgraphs, rather than only individual operators.

Compare optimization disabled versus enabled, then repeat with and without batch specialization. This experiment distinguishes "optimization changed placement" from "the original graph itself cannot place."

## 3. Batch=1 plus folding: yes—but no defensible residual percentage

Fixing batch=1 before session creation is the right inexpensive experiment. Microsoft specifically documents improved constant folding and reduced CPU/GPU copies and stalls when shapes are known at session creation.

But no credible answer can infer the remaining dynamic fraction from your node counts. A graph with hundreds of shape operations can collapse almost completely; a graph with one value-dependent length can retain a consequential dynamic boundary. The uploaded census does not contain the dependency information needed to calculate that fraction.

Classify shape-producing tensors into three buckets:

| Dependency | Proposed treatment |
|---|---|
| Initializers and constants only | Constant-fold |
| Input dimensions only | Specialize legal dimensions, then infer/fold |
| Runtime tensor values, including predicted duration/count | Preserve dynamically or redesign explicitly |

For an auditable experiment, save separate artifacts for batch specialization and each subsequent optimization. Check the rewritten model, then run your CPU golden gate after every change before trying DML. Start with ORT's own optimization; consider an external simplifier only as another candidate transformation, not as a correctness guarantee.

Do not freeze runtime-generated token counts to 8 or 14. Those are acceptance observations, not proof that these are the only valid model lengths. NVIDIA describes generation length as model-selected and documents 6–16 tokens for the released model. Confirm the corresponding limits in the exact exported source before specializing around them.

## 4. Graph surgery: target a demonstrated boundary

Your addendum removes the justification for a generic list of "replace unsupported transformer operators." The useful rewrites depend on the actual rejected node instances.

These are candidate transformations, not proven fixes for this model:

| Transformation | When it is appropriate | Main correctness risk |
|---|---|---|
| Replace constant-fed shape chains with initializers | Dependency analysis proves invariance | Accidentally freezing a runtime dependency |
| Specialize batch-related dimensions | Production contract really is batch=1 | Changing other dimensions unintentionally |
| Split duration/root planning from pose generation and decoding | Source exposes clean module boundaries | Copies, synchronization, and reproducing exact interfaces |
| Use fixed maximum extents plus masks | Every affected operation can preserve valid-region semantics | Padding changes normalization, attention, selection, or decoding |
| Dispatch among length-specialized graphs | The relevant length is known before invoking that subgraph | Incorrect dispatch or excessive compilation/cache cost |

NVIDIA's architecture supplies a promising boundary: the root module predicts duration and root path; the pose module predicts motion tokens; the decoder reconstructs continuous motion. That makes a measured "small planning stage plus accelerated fixed-shape numerical stages" more grounded than arbitrary ONNX surgery. It remains an engineering proposal, not an established AMD implementation.

The 1e-3 gate must remain empirical. Algebraic equivalence alone does not guarantee identical floating-point results, especially if small differences alter a discrete token or duration decision. Your exact 8-token and 14-token requirements therefore remain separate from the numerical tolerance.

## 5. ROCm: two materially different routes

### MIGraphX under WSL2 is a legitimate candidate

AMD's published ROCm 7.2.1 WSL matrix explicitly includes the RX 9070 XT and lists ONNX Runtime 1.23.2 as production-supported. Consequently, "MIGraphX cannot work on this card under WSL" is not a defensible blanket rejection.

However:

- That matrix establishes a supported platform, not support for this MotionBricks graph.
- It does not verify your exact ROCm 7.2.2 combination.
- Dynamic-shape acceptance, placement, accuracy, and performance still require testing.

Use a separate environment and a documented matching wheel rather than modifying your working ROCm-torch stack. The MIGraphX EP documentation lists AMD-provided wheel combinations.

### Do not pursue the old ORT ROCm EP as a current route

Upstream ORT states that the ROCm EP was removed starting with release 1.23, with migration to MIGraphX recommended. That is distinct from PyTorch's continuing use of ROCm.

### Inspect the official PyTorch/export source before converting ONNX backward

NVIDIA now distributes SOMA SafeTensors checkpoints, configuration/supporting files, and a standalone exporter. The bundled demo runtime requires TensorRT/NVIDIA hardware, but that does not establish that the learned model's underlying PyTorch computation requires CUDA.

The next investigation is therefore:

1. Inspect the exporter's model construction and checkpoint loading.
2. Isolate inference from TensorRT, Warp/Newton, and viewer dependencies.
3. Identify any actual CUDA-specific model operations.
4. Run the source model on CPU against the frozen ONNX reference.
5. Only then run it on ROCm PyTorch.

This is not a verified turnkey AMD route. It is a better-supported starting point than an unverified third-party ONNX-to-PyTorch conversion.

## 6. Ranked routes

These rankings are engineering judgments, not benchmark results.

| Priority | Route | Full-GPU outlook | Effort | Verification |
|---|---|---|---|---|
| 1 | DML placement audit, batch=1, folding | Unknown; cheapest way to resolve uncertainty | Low–moderate | Strongest continuity with existing harness |
| 2 | Official source/checkpoints → ROCm PyTorch | Promising platform fit; model portability unverified | Moderate | Strong after source-model CPU parity |
| 3 | MIGraphX EP in isolated WSL environment | Supported hardware/OS; exact graph unverified | Low to probe; potentially high to repair | Strong with placement and golden checks |
| 4 | Source-level planning/pose/decoder split | Intentionally partitioned, not full GPU | Moderate–high | Strong if boundaries are explicit |
| 5 | Length-specialized or padded static redesign | Plausible, but most invasive | High | Highest validation burden |
| Baseline | Keep CPU | Not a GPU route | Minimal | Already demonstrated |

The existing `motion-bricks.cpp` Vulkan port is worth knowing about, but its documented end-to-end released inference path is G1, not your SOMA checkpoint. Its published parity results do not establish compatibility with your model hash or success on your AMD card. Treat it as reference engineering, not a drop-in solution.

## 7. Is a split worth it—and when should you stop?

Judge the split by end-to-end latency, not percentage of nodes on GPU. Your graph is dominated numerically by bookkeeping nodes; node counts are especially misleading here. A useful report should distinguish CPU/GPU numerical work, shape/index work, partition boundaries, and observed transfer/synchronization overhead.

Benchmark warmed sessions without profiling, include the required host-visible outputs and both chained generations, and compare like-for-like with the 26.7 ms baseline. Report cold-start costs separately. If fused partitions prevent original-node timings, say so rather than presenting invented precision.

My stopping rule: continue through the placement audit, batch-one/folding experiment, and a bounded official-source/MIGraphX feasibility probe. Stop broad graph surgery if the remaining work requires redesigning token-dependent execution without a demonstrated end-to-end benefit.

There is also a reason not to overvalue single-generation GPU latency: NVIDIA describes one generation as producing roughly 0.6–1.9 seconds of motion. A 26.7 ms CPU generation may already be entirely adequate for an asynchronous supporting tool, although your actual agent count and scheduling budget determine that.

The evidence supports "perform a bounded investigation," not "AMD is impossible"—and not "full-GPU success is just one optimizer pass away."
