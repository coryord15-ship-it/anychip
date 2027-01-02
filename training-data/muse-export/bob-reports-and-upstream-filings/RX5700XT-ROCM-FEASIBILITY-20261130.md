# RX 5700 XT (gfx1010 / RDNA1) — ROCm feasibility brief

Prepared Nov 30, 2026, after Cory asked: "What if we worked on getting the 5700 updated to ROCm — you think it's possible?"
Research only. Nothing built, nothing installed, no decision made.

## Short answer

Yes on Linux, as a build-and-coax project. No on Windows — that door was never built. The realistic goal is not "install ROCm," it's "get a modern-enough ROCm stack running on the card, prove what works, and find where its GEMM/LLM performance is being left on the table." Same shape as the 9070 XT work, one generation forgotten-er.

## What the record shows

- **Official support is gone.** gfx1010 appears in no current ROCm compatibility matrix (checked against the ROCm 7.14 matrix, July 2026, via community trackers that read it directly). The last ROCm generation that carried RDNA1 was the 5.x line. AMD's own install docs now say GPUs not on the list "might be community-enabled through TheRock nightly builds" — that sentence is the whole official story for this card.
- **Windows: never.** The Windows HIP SDK started at RDNA2. There is no Windows ROCm route for the 5700 XT, official or realistic-community.
- **TheRock still knows the card exists.** TheRock's build system defines gfx1010 (RX 5700) as a buildable target, in the `gfx101X-all` / `gfx101X-dgpu` families, alongside gfx1011 and gfx1012. So the modern stack *can be configured and built* for this card. Whether prebuilt nightly packages for gfx1010 are actually published — and which components (hipBLASLt especially) pass on it — is **not verified**; that's the first thing a real attempt would check.
- **The version-override trick is disputed.** Older community work (ROCm 5.2 era) ran RDNA1 two ways: `HSA_OVERRIDE_GFX_VERSION=10.3.0` to load RDNA2 fat binaries, or a full patched rebuild (Tensile patches for rocBLAS, a rocSPARSE DPP patch). Current community guidance (ROCmFix, LocalAIMaster, both reading the 7.14 matrix) says flatly: no working/reliable override for RDNA1, use Vulkan. A third source notes RDNA1 under override can hang or reset the GPU, with `HSA_ENABLE_SDMA=0` as a mitigation. Honest read: the override sometimes lit the card up in the 5.x era; nobody credible promises it on modern ROCm.
- **The ceiling is hardware, not effort.** No matrix cores (no WMMA) — FP16 GEMM rides packed math, nothing like the 9070's tensor path. 8 GB VRAM. Whatever we win, we win on kernel selection, scheduling, and not leaving the card idle — the same *kind* of fight as #16604, on a card with a far bigger installed base.

## The three real routes, ranked

1. **Linux + TheRock build for gfx101X.** The modern path and the only one that could end in something shareable ("here's a working current-ROCm build for the card AMD dropped"). Unknowns: which libraries build/pass, build time, hipBLASLt state on RDNA1. First step is cheap: check whether TheRock nightlies already publish gfx1010 packages before building anything.
2. **Linux + ROCm 5.7-era stack.** Known-workable, era PyTorch, no building. Proves the card computes under ROCm and gives a baseline — but it's a museum stack; optimizing on it helps fewer people every month.
3. **HSA override on a newer ROCm.** Cheapest to try, least trustworthy. Fine as a one-afternoon probe, not as the foundation.

For LLM inference *today*, none of this is needed — llama.cpp's Vulkan backend already runs the card fine. ROCm is about compute: PyTorch, the BLAS libraries, and the optimization work itself.

## What "optimize the shit out of it" would actually mean

- Baseline first, gated, same discipline as the 9070 work: what does hipBLASLt/rocBLAS pick for common GEMM shapes on gfx1010, and how far is the pick from the best available kernel? The #16604 lesson — the default pick is not always the fast one — was never even *asked* on RDNA1, because almost nobody can run the stack to ask it.
- If a selection gap exists there, it's the same kind of finding, for a card millions of people still own.

## What it needs from Cory

- The card installed in a machine that can run Linux (the main PC dual-boot, a spare box, or the card in the second slot — untested territory either way).
- A decision that this is a real project and not a riff. Research is done either way; the build is the commitment.

## Sources

- AMD ROCm install docs (10.1.0/10.2.0): unlisted GPUs "might be community-enabled through TheRock nightly builds."
- TheRock GPU target configuration (DeepWiki mirror of ROCm/TheRock): gfx1010 = AMD RX 5700, families dgpu-all, gfx101X-all, gfx101X-dgpu.
- LocalAIMaster HSA override table (built from AMD's ROCm 7.14.0 compatibility matrix, 2026-07-16): RX 5700 XT/5700/5600 XT, gfx1010 — not official, "no reliable value," RDNA 1 is a different ISA generation, use Vulkan.
- ROCmFix tool notes: RX 5700 XT / 5500 XT (RDNA1) — no working override, use Vulkan.
- xuhuisheng/rocm-build (DeepWiki): ROCm 5.2-era experimental Navi10 support — HSA override method and full patched-rebuild method (Tensile + rocSPARSE patches).
- sudowheel, CUDA vs ROCm on Linux 2026: RDNA1 under HSA override can produce GPU hangs/resets; HSA_ENABLE_SDMA=0 mitigation; building ROCm components for the real target is the cleanest resolution.
