# Build C4 — small vehicle models for absent architectures (frees 7 items)

**Zero-blocked build, Jan 1, 2027.** The blocks were "no enc-dec /
multimodal / MLA checkpoint on the box." Vehicles, not downloads: small
correct implementations of each missing architecture class, built from
nn.Linear throughout so C2's fake-quant substitution applies unchanged.
A pretrained checkpoint of the same class can replace a vehicle later
without touching the harness; the vehicle was the missing piece.

- `vehicles.py` — `TinyEncDec` (encoder-decoder + cross-attention:
  #1133, #1134, #1298), `TinyMulti` (vision tower → projector seam →
  decoder: #1117, #1160), `TinyMLA` (compressed-latent KV cache with
  per-head expansion + a latent-quant arm: #1341), `SplitBlock`
  (attention on GPU / FFN on CPU with explicit transfer timing: #1107).
- `smoke_vehicles_pc.py` — PC smoke (also covers C5 and C3 mechanics).

Random-init measuring vehicles — the same standing as the session-9
miniature engine. They answer architecture-shape questions about FP8;
they do not answer "what does a trained T5 do," and no result from them
may be phrased that way.
