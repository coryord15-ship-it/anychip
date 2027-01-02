# Panel response: NVIDIA MotionBricks SOMA on AMD hardware

**Highest-value first moves, ranked by evidence**

### 1. Configuration + static shapes (highest probability of full-GPU placement, lowest effort)

DirectML is explicit: it works most efficiently (and places more reliably) when tensor shapes are known at session creation. Free dimensions and data-dependent shapes force more nodes onto the CPU EP.

Your census matches this exactly: no unsupported ops, but 333/412 Reshapes take shape from computed Concat tensors, all Expands from computed tensors, Ranges with runtime limits, ScatterND with computed indices, and every graph input carries a symbolic `batch_size`. The token machinery is the dynamic core.

**Concrete steps (implementable today with ORT 1.24.4 + onnxruntime-directml):**

1. Override the free dimension at session creation:
   ```python
   so = ort.SessionOptions()
   so.add_free_dimension_override_by_name("batch_size", 1)  # or whatever symbolic name the model uses
   so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
   # DML requires sequential + no mem pattern
   so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
   so.enable_mem_pattern = False
   so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
   providers = [("DmlExecutionProvider", {"device_id": 0})]
   sess = ort.InferenceSession(model_path, sess_options=so, providers=providers)
   ```

2. Before that, run a constant-folding / shape-inference pass offline (onnxoptimizer, or ORT’s own graph optimizers with a temporary session that has CPU fallback allowed). This collapses the large constant-fed Shape/Gather/Concat/Unsqueeze chains (you already noted ~76% of the graph is plumbing).

3. If the free-dimension override alone is insufficient, edit the model once with onnx:
   - Replace `dim_param="batch_size"` with `dim_value=1` on all inputs.
   - Re-run shape inference + constant folding.
   - Save a batch=1 static variant.

After this, the residual dynamic core is almost certainly the token-count path (Range, data-dependent Reshape/Expand/ScatterND that depend on the predicted token count). That is a small fraction of the 6 993 nodes. Isolate it by dumping the post-optimization graph and looking for remaining non-constant shape producers.

**How to enumerate the exact culprits (question 1):**
- Set `so.log_severity_level = 0` (VERBOSE).
- Look for the “Node placements” section and any “Operator \ldots is not supported by the impl” / “has shape with dynamic dimension” messages (the same pattern appears in other EPs when dynamic Reshape/Expand is rejected).
- Temporarily allow CPU fallback, create the session, then inspect the session’s node-to-EP map (via the C++ API or by enabling the internal placement dump). The error you already see is the loud version of “some nodes stayed on CPU EP”.

Likely residual offenders after folding + batch=1: the data-dependent Reshape/Expand/Range/ScatterND that implement the variable-length token machinery. All of those ops are listed as supported in the DML kernel table at opset 17 for FLOAT; the refusal is shape dynamism, not missing kernels.

### 2. Graph surgery for the residual dynamic core (medium effort, still high verifiability)

Once the static majority is placed, the remaining dynamic subgraph can be rewritten:

- **Range with runtime limit** → pre-compute a max token length (you already know the golden produces 8 then 14) and use a static Range + Slice/Mask, or replace with a Gather of a pre-generated index tensor.
- **Data-dependent Reshape/Expand** → where the shape tensor is a function of the token count, replace with a static max-shape + optional Slice, or use ONNX’s Reshape with a constant shape that includes a leading symbolic that you later override.
- Tooling that works reliably today: pure ONNX graph APIs (onnx.helper, onnx.shape_inference, onnxoptimizer), or a short Python script that walks the graph, finds nodes whose shape input is not an initializer, and rewrites them. No exotic utilities required.
- Accuracy risk against a 1e-3 gate: low if you keep the mathematics identical and only change how the shape is supplied. Re-run the exact golden (8 tokens then 14) after every rewrite; the CPU golden already exists.

This is still “honest measured split” territory if a few nodes stay on CPU, but the measured fraction should be tiny.

### 3. ROCm / MIGraphX side (WSL2)

- Official ROCm EP was removed after 1.23; the supported path is now MIGraphX EP.
- gfx1201 (RDNA 4) support exists but is not yet first-class in the stock AMD packages. Community patches (onnxruntime-migraphx-rdna4 and Windows MIGraphX builds that list gfx1201) demonstrate that it can be made to work; your proven ROCm 7.2.2 + PyTorch 2.11 stack is a strong base.
- MIGraphX itself has good op coverage up to opset ~19 and is more tolerant of some dynamic shapes than DirectML, but still prefers static shapes for best results. Constant folding + batch=1 remains the first move.
- No public “MotionBricks → pure PyTorch” conversion that I can point to; the official exporter is ONNX-only. Re-implementing the tokenizer/decoder in pure torch (then running under your existing ROCm torch) is possible but higher effort and outside “as-is ONNX” scope.

Probability of full-GPU on the stock MIGraphX EP today is lower than a properly static-ized DirectML path; the patching route raises it but is version- and environment-dependent.

### 4. Honest partitioning

With VERBOSE logging you already get the real per-node assignment. A split is worth measuring only after the configuration + folding pass. If the residual dynamic core is a few dozen nodes and the bulk of the MatMuls/attention stay on DML, the hybrid may still beat 26.7 ms; if the token machinery forces large data movement, it will not. Measure, do not assume.

### 5. Other runtimes

- WinML (the successor path Microsoft is pushing) ultimately still uses DirectML under the hood for discrete GPUs; the same shape constraints apply.
- No other free, consumer-AMD, ONNX-native runtime currently offers better dynamic-shape support than a static-ized DirectML or a patched MIGraphX.

**Ranked routes (a = full-GPU probability, b = effort, c = golden verifiability)**

1. **Free-dimension override + constant folding + batch=1 static model + VERBOSE placement dump**  
   a: high b: low c: perfect (same golden, same harness)

2. **Targeted rewrite of the residual token-dependent Range/Reshape/Expand/ScatterND core**  
   a: high b: medium c: perfect

3. **MIGraphX EP under WSL2 (stock first, community gfx1201 patches second)**  
   a: medium b: medium-high c: high (once it loads)

4. **Measured hybrid (GPU bulk + CPU dynamic core) only after 1–2**  
   a: n/a b: low once placement is known c: perfect, but compare wall time to 26.7 ms

5. **Re-implement critical path in pure ROCm-torch**  
   a: high (once written) b: high c: high, but leaves the ONNX path

**Plain recommendation**

Do not stop. The census already rules out “unsupported op”. The refusal is almost certainly the combination of free dimensions + data-dependent shapes that DirectML refuses to place when CPU fallback is disabled. The configuration + static-shape pass is cheap, fully verifiable against your frozen golden, and is the documented first step for DML. Only if that still leaves an unacceptable residual should you invest in graph surgery or the ROCm/MIGraphX route.
