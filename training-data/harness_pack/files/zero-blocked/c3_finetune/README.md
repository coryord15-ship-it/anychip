# Build C3 — fine-tune vehicle for the real checkpoint (frees 3 items)

**Zero-blocked build, Jan 1, 2027.** #1573, #1591, #1592 need fine-tuning
the real Glimmer model; no vehicle fit a 59.6 GB checkpoint on the 16 GB
card. `lora_stream.py` provides two:

1. **In-memory LoRA** (`add_lora`, `train_steps`) — hand-rolled LoRA, no
   peft dependency, for checkpoints that fit.
2. **`OffloadTrainer`** — block-streaming LoRA for checkpoints that do
   not fit: weights live on CPU, one block at a time is GPU-resident for
   its forward and (recomputed) backward; only block inputs are kept.
   GPU peak ≈ one block + its activations, independent of model size.
   Plugs into any embed → blocks → norm → head layout (Glimmer's HF
   layout included).

Mechanics smoke-tested on the PC (see c4_vehicles/smoke_vehicles_pc.py).
Honest scope: a measuring vehicle, not a throughput competitor; speed is
reported, never claimed. Fixes-first sequencing for real-model LoRA work
is a separate gate and is not lifted by this build.
