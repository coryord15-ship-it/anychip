# The AMD Guide & Plan Book
### TRELLIS.2 on the RX 9070 XT — what is true, and what we do next
*Compiled Oct 24–25, 2026, from our own runs on Cory's machine and a sourced web sweep (full research report with links: research_notes/trellis-amd-guide-research-20261025-0227/report.md). Facts are labeled: **[ours]** = proven on our rig, **[web]** = sourced from the linked primary source.*

---

## PART I — THE GUIDE

### 1. Where our port stands
- TRELLIS.2 generation **works** on the RX 9070 XT (gfx1201) under WSL2 + ROCm 7.2.2 + torch 2.11: 512 in ~22 s, 1024_cascade in ~42 s, ~5.1 GB peak VRAM. **[ours]**
- The decoder's raw cascade meshes are **whole and healthy**: canvas 1,037,329 verts / 2,140,330 faces (F/V 2.06); Lilith 1,676,689 / 3,341,228 (F/V 1.99). `mesh.simplify()` is a no-op. **[ours]**
- Every failure of the last two days lives **downstream of generation**, in the textured export. **[ours]**

### 2. The export bug — fully named
- **CuMesh issue #42** (filed 2026-09-24, by a user on an **RX 9070 XT / gfx1201**, ROCm 7.1.1) documents our exact symptom: `CuMesh.init()` returns correct shapes and counts, but **every vertex/face row at or past exactly 1,048,576 (2²⁰) is all zeros** — silently. Typical TRELLIS.2 meshes (4–5M faces) lose ~76% of their rows. **[web: github.com/JeffreyXiang/CuMesh/issues/42]**
- Root cause: `init()` copies the vertex/face tensors with `cudaMemcpy2D` (HIP: `hipMemcpy2D`), which fails past ~1M rows and leaves a **sticky HIP context error**. Ours surfaced as folded/amputated geometry; on gfx1200/Windows the same bug produced a "thin slab" and, downstream, a driver reset/BSOD. **[web]**
- **The fix is CuMesh PR #35** (ron-ytsma, open since 2026-06-11, **still unmerged**): `init()`'s contiguous copies become linear `cudaMemcpy`; the one genuinely strided copy gets chunked at 65,536 rows. One file, +20/−19. **[web: github.com/JeffreyXiang/CuMesh/pull/35]**
- **It is A/B-proven on our exact GPU class** (2026-10-19, gfx1201): unpatched corrupts from row 2²⁰ at 2²⁰+1 / 3M / 21M rows; with PR #35, init→read is **exact at all sizes including 21M rows**, and a full 1024_cascade run (~21M raw faces) completed **watertight**. The chunk-only half of the patch changes nothing — the wound is init's copies specifically. **[web]**
- Our r21 build vendors PR #35 into the runner with fail-loud gates and an A/B stage probe. The r20 decimation bridge is **retired by design** — it was the same species as ovaoz's simplify-below-2²⁰ workaround, which caps quality. **[ours]**

### 3. The fp32 GEMM corruption — status
- Successor report **ROCm/rocm-libraries#13243** (2026-10-07): hipBLASLt fp32 GEMM silently wrong on gfx1201 once N ≥ 2¹⁹–2²⁰; first wrong column 524,288; workgroups past grid-Y 65,535 write nothing, leaving stale rows. Reproduces on PyTorch 2.14.1+rocm7.2. **[web]**
- **Fixed in post-7.2 nightlies; NOT backported to 7.2.x.** Whether ROCm 10.x releases contain it could not be confirmed from release notes — treat as unverified until our reproducer passes on the new stack. **[web]**
- On our ROCm 7.2 stack, the defenses stay mandatory: chunked GEMM + `TORCH_BLAS_PREFER_HIPBLASLT=0` (+ `ROCBLAS_USE_HIPBLASLT=0` as the second switch). **[ours + web]**
- Family warning: rocBLAS has shipped the same 2¹⁶-limit class in batched dot/trsm/syrk (zeros and workspace overflows past 65,535 batches). **Any batched call with counts near 2¹⁶ gets the same suspicion.** **[web]**

### 4. The next correctness frontier (after the export fix)
- TRELLIS.2 **issue #169** is *not* the export bug — it is the hard-threshold logit problem: decoder cells flip under ±1e-3 cross-platform floating-point differences, leaving ~220K boundary edges on ROCm vs 0 on the official demo, on identical input/seed. FlexGEMM, the dual-grid converter, NaN/Inf, and attention were each ruled out by unit tests. A downstream fork adds an opt-in `TRELLIS_FP32_DECODE_THRESHOLDS=1`. This is a *quality* gap (micro-holes), not the amputation — it is next after the export is sound. **[web: github.com/microsoft/TRELLIS.2/issues/169]**
- Other open CuMesh correctness reports to watch: #44 (stale connectivity cache on re-init), #41 (uninitialized CUB reduction in fill_holes), #39 (OOB UDF read, non-deterministic corruption). **[web]**

### 5. The ecosystem map (who built what)
- **bioritmovideo/trellis2-rocm-gfx1201** — the Linux gfx1201 recipe our runner descends from; 512 ≈56 s, cascade ≈81 s with the chunked-GEMM patch; recipe-grade, two commits, Aug 2026. **[web]**
- **ron-ytsma/trellis2-rocm-gfx1151** — Strix Halo port (dormant since Jun 2026); the same author wrote CuMesh PR #35 and TRELLIS.2 issue #169 — the ecosystem's most important single contributor for our purposes. **[web]**
- **ovaoz/trellis2-amd-windows** — newest (2026-10-18): **native Windows 11**, gfx1200, ROCm 10.1 wheels, no WSL; works around CuMesh by simplifying below 2²⁰ + CPU hole-fill; his own pure-PyTorch `rast_uv.py` rasterizer matches nvdiffrast output pixel-for-pixel. **[web]**
- **ComfyUI core** — since Aug 2026, TRELLIS.2 and **Pixal3D** are *native core nodes with no compiled CUDA extensions*; `BakeTextureFromVoxel` does full PBR + normal + AO. This is the first export path that structurally avoids CuMesh. **[web]**
- Supporting cast: Painter3000 (nvdiffrast HIP rasterizer), egore/visualbruno (CuMesh/FlexGEMM HIP patch stacks + the most-used ComfyUI pack), PozzettiAndrea (second pack), dmonkman (Windows ROCm wheels), Xipong (AMD multi-view node). **[web]**

### 6. Export without CuMesh (our fallback shelf)
1. **ComfyUI-native BakeTextureFromVoxel** — ready-made, full PBR + normal + AO, no compiled extensions. Evaluate first.
2. **xatlas + trimesh + our own voxel-attribute bake** (rasterize the decoder mesh sampling the O-Voxel attribute grid; ovaoz's rast_uv proves a pure-PyTorch raster bake matches nvdiffrast pixel-for-pixel). This is the "our exporter" build — AMD-shaped, no borrowed machinery.
3. **Hunyuan3D-Paint as a re-baker** for arbitrary raw meshes (ROCm wheel availability unverified).
4. **Vertex-colour fallback** via trimesh — zero dependencies, quality capped by vertex density; fine for proofs.

### 7. Multi-view — the honest state
- Upstream TRELLIS.2 is **single-image only**. Everything that works in Oct 2026 fuses views at the **conditioning** stage, before decoding: **Pixal3D's official multi-view workflow** (2026-09-09; front/back/left/right, eye-level, ~90° apart, near-orthographic), visualbruno's concatenation fusion (≤16 views, 4 recommended), Xipong's AMD front/side/back node inside ovaoz's port. **[web]**
- **No shipped tool merges independently decoded voxel grids** from separate single-view generations. Cory's FRONT/BACK/SIDE grid-merge design remains **unoccupied territory** — an original build, with the conditioning-fusion route available as the shipping shortcut. **[web + ours]**

### 8. The ROCm road (shipping to home users)
- **ROCm 10.1.0 (2026-10-05)**: unified Windows+Linux Core SDK; the standalone Windows HIP SDK is **retired**; **PyTorch 2.14 supported on Windows**; ~6-week cadence via TheRock; WSL2 support arrives as a **technical preview** (librocdxg bundled; no profiling/debugging/KFD; device faults under WSL2 may hang silently). **[web]**
- The consumer on-ramp pattern (ComfyUI's documented flow): multi-arch PyTorch wheels with per-GPU extras — `device-gfx1201` for the 9070 XT — **no separate HIP SDK**, Windows 11 + Python 3.13. **[web]**
- Our ladder, updated: WSL2+7.2 (today's bench) → **ROCm 10.1 re-baseline trial** → native Windows via the unified SDK (the Forge-drives-a-local-worker shape) → ONNX/DirectML for shipped inference features. Valve declining ROCm in SteamOS (package size ~2.9 GB) is the distribution-friction warning. **[web + ours]**

### 9. The community's pulse, in one line
The #1 reported pain class on AMD is **silent corruption instead of errors** — it is why verification gates, not features, are the ecosystem's scarcest good. AMD's own bet (ROCm.AI / Hyperloom agent systems) has one independently confirmed agent-kernel win (+21.8% end-to-end) and a documented internal cluster-shortage risk. **[web]**

---

## PART II — THE PLAN BOOK (in order, each with its gate)

1. **r21 verdict** *(in flight)* — the stage probe names the amputating CuMesh stage; the patched arm re-walks it. Gate: patched probe carries the whole mesh through every stage.
2. **Full-res export becomes standard** — bridge retired; first textured cascade at full 1.68M-vert fidelity. Gate: exported GLB bbox/counts match the raw mesh's; Cory's eyes grade the texture.
3. **Regression gates go permanent in the runner** — the CuMesh init→read round-trip test and the 30-second GEMM reproducer run on every future build/stamp, fail-loud. (On this stack, silence is the failure mode; the gates are the product.)
4. **ROCm 10.1 re-baseline trial** — a clone of the package on 10.1/TheRock nightlies; re-run both reproducers + a >2²⁰-vertex export test **before** retiring the chunked-GEMM patch or the hipBLASLt-off switches.
5. **Our own exporter** (xatlas + trimesh + torch raster bake, clean-room) — becomes the export of record for >2²⁰ meshes until CuMesh-on-HIP has a *merged, released* fix. In parallel, evaluate ComfyUI's BakeTextureFromVoxel as the interim fallback.
6. **Her witnesses** — BACK + SIDE cutouts (tails kept), then the merge: conditioning-fusion route evaluated honestly against Cory's grid-merge design; canvas front/back pair is the proof subject either way.
7. **UniRig first run** — the rigging lane, per the standing sequence (canvas test load; P2 spconv gate read first).
8. **Publication** — updated delta: the runner + bridge headers + PR #35 vendoring (credited: ron-ytsma, upstream CuMesh is MIT) + the regression gates as the headline practice; PR offered to bioritmovideo's repo; Cory's tap publishes, nothing before.
9. **Issue #169 quality pass** — after exports are sound: test `TRELLIS_FP32_DECODE_THRESHOLDS=1` on a quality-critical subject and measure the boundary-edge difference.

### Standing rules distilled from this saga
- **No WARN-and-continue on load-bearing patches.** If a fix matters, its absence aborts the run.
- **Raw shapes are always saved before export machinery touches them** (r19's dumps are what convicted the export — keep them forever).
- **A PASS banner is plumbing, not proof.** The eye grades the picture; the numbers grade the plumbing; never swap their jobs.
- **Every size limit on this stack fails silently.** Suspect 2¹⁶, 2¹⁹, and 2²⁰ boundaries in any new component before suspecting the model.
- **Stamp every build; grep the stamp in the log before believing a run.**
