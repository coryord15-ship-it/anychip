# Panel brief: run NVIDIA's MotionBricks model on AMD hardware — how far can it honestly go?

## 1. Root Cause of the DirectML Refusal
- **Not Unsupported Ops:** An exact census of the 6,993-node graph reveals **zero unsupported operations**. All 50 kernel op types are fully supported by DirectML at opset 17 with `FLOAT` covered, and notorious exceptions like `GridSample-20` (5D) or `DeformConv` are completely absent.
- **Wiring and Dynamic Shapes:** The failure stems from **wiring and data-dependent output shapes** rather than missing kernel support. Approximately 76% of the graph consists of shape/index plumbing. Specifically:
  - 333 out of 412 `Reshape` nodes take their output shapes from computed `Concat` tensors.
  - 72 `Expand` nodes rely entirely on computed tensors.
  - 21 `Range` nodes use runtime-computed limits.
  - 10 `ScatterND` nodes use computed indices.
- **Symbolic Batch Size:** All 7 graph inputs carry a symbolic `batch_size` dimension, creating a dynamic core around the token machinery.

---

## 2. Strategic Routes Ranked
The routes are ranked below by **(a) probability of true full-GPU execution**, **(b) implementation effort**, and **(c) verifiability against the 1e-3 golden gate**:

### Route A: Graph Surgery via Constant Folding & Shape Specialization (Fixing `batch=1`)
- **Probability of Full GPU Execution:** High. By collapsing constant-fed `Shape`/`Gather`/`Concat` chains and concretizing the symbolic `batch_size` to 1 before session creation, many data-dependent shapes become static.
- **Implementation Effort:** Moderate to High. Requires writing or utilizing graph optimization scripts (e.g., using ONNX graph APIs or specialized simplifiers) to isolate and fix the dynamic token core.
- **Verifiability:** Excellent. Directly testable against the CPU golden (`max-abs < 1e-3`, exact token counts 8 and 14).

### Route B: Conversion to PyTorch + Proven ROCm-Torch Stack (WSL2 Ubuntu 24.04)
- **Probability of Full GPU Execution:** Very High. Your WSL2 Ubuntu 24.04 environment already runs a proven ROCm 7.2.2 + PyTorch 2.11.0 stack daily for your 3D-generation pipeline. Translating or running the raw PyTorch 2.14 export natively in PyTorch under ROCm bypasses ONNX Runtime DirectML shape-inference limitations entirely.
- **Implementation Effort:** Low to Moderate. Since the model is a raw PyTorch 2.14 export, loading weights and executing via PyTorch under ROCm/WSL2 avoids ONNX DML EP's strict graph-lowering checks.
- **Verifiability:** High. Easy to assert output tensors against the frozen NumPy golden outputs.

### Route C: AMD MIGraphX or ONNX Runtime ROCm EP (WSL2)
- **Probability of Full GPU Execution:** Moderate. Support for `gfx1201` (Radeon RX 9070 XT) under MIGraphX or ORT ROCm EP for complex transformer-style architectures can present driver or kernel compilation hurdles.
- **Implementation Effort:** High. Debugging backend compilation failures for `gfx1201` on ROCm 7.2.2 can involve extensive trial-and-error.
- **Verifiability:** High once running, but prone to environment roadblocks.

### Route D: Honest Partitioning (Split CPU / DirectML)
- **Probability of Full GPU Execution:** N/A (Partial). 
- **Implementation Effort:** Moderate. Dumping per-node EP assignments to force a hybrid run.
- **Verifiability:** High, but questionable value given performance overhead.

---

## 3. Should We "Stop Here"?

**The recommended answer is: Do not stop yet, but pivot immediately from DirectML to the PyTorch ROCm stack (Route B) or apply shape specialization (Route A).**

- **Why?** CPU-only execution achieves a median generation time of **26.7 ms** with perfect fidelity (max-abs diff 3.96e-05). Because this is a supporting tool for a plantigrade humanoid—and not the primary digitigrade main character pipeline—a 26.7 ms CPU baseline is already functional and fast enough for supporting animation prep.
- **The Verdict:** Spending days debugging ONNX-DirectML dynamic shape wiring yields low return when a PyTorch conversion running on your proven WSL2 ROCm 7.2.2 stack can likely ingest the raw PyTorch export directly. If Route B (PyTorch ROCm) or a quick constant-folding pass fails to place the model cleanly on the GPU without extensive manual node rewriting, **stop and stay on the CPU execution provider**, as 26.7 ms overhead for a secondary background tool easily beats days of custom graph surgery.
