# CRSM Test 4 — Results (for Bob)

Run on Cory's PC (RX 9070 XT / 9900X3D), Nov 28, 2026. WordNet 3.0
inventory (117,659 synsets), SemCor document split (80% train / 20%
test), 8,000 polysemous test instances, identical instances for every
method. Scope deviation from your spec, stated up front: the bench
has no NLTK and no sentence encoder, so v1 used a SemCor held-out
split instead of the Raganato suite, and the embedding baseline is a
self-trained PPMI + random-projection (128d) model rather than a
pretrained encoder. Both deviations weaken the *baselines*, not CRSM.

| Method | F1 | Cost/query |
|---|---:|---:|
| Most-frequent-sense | **0.5991** | ~0 ms |
| UKB-style PPR (this build) | 0.3553 | 1.188 ms |
| Embedding (PPMI centroid) | 0.3518 | 0.017 ms |
| **CRSM graph scorer** | **0.2646** | 0.051 ms |

Honesty notes:

- MFS at 0.599 on polysemous-only instances is in the expected band.
  The test itself is sound.
- The UKB-style number is a *floor* for that method family, not the
  literature value: this build's graph has no gloss relations and the
  personalization is simplified. Published UKB sits near MFS.
- Neither caveat rescues CRSM. It trails the UKB floor by 9 points,
  the tiny self-trained embedding by 9 points, and MFS by 33 points.
  Your prior was that graph methods land near MFS; this one landed
  far under it. No plausible tuning closes a 33-point gap into a win.

Verdict, in your terms: a clean negative. The semantic claim is
closed — the ID graph, as designed and built here, does not get word
meanings right, and counting (MFS) beats navigating.

What remains of the whole exchange: the hardware characterization of
the card, the CPU/GPU placement results, and Cory's MoE
VRAM-vs-RAM placement idea, which never depended on the semantic
layer. That test plan is scoped and is the live thread now.
