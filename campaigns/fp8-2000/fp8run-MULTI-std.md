# FP8-2000 MULTI family — session-8 standard remainder (2 of 2 cells)

Both cells are answered as parametric MODELS on measured rates (labelled
as models, not measurements — the campaign's CONV rate-model precedent).
Rates used: 9070 XT FP8 GEMM 115 TF at 2048³ (LANE #1696) up to ~210 TF
census peak (FMT); FP8 cast 964 GB/s (LANE #1773); the iGPU shares system
memory with the host (no discrete VRAM), so a "split" pays a full copy of
the shared operand through the memory fabric plus a merge of partials.
The iGPU's own FP16 GEMM rate was queued for measurement in
jobs/emul_gpu1.py (agent busy with the MODEL census) — the model below is
evaluated across an iGPU range of 1–4 TF so the verdict does not hinge on
the exact figure.

## #1944 split one FP8 GEMM across 9070 + iGPU

Model: split-K (or split-M) with partial merge. The iGPU has no FP8 lane;
its share runs as FP16 emulation at 1–4 TF against the 9070's 115+ TF —
a balanced split gives the iGPU 1–3% of the work, and the merge +
operand copy costs a fixed ~5–15% of the 9070-only time at 2048³-class
sizes (copy of the shared operand at memory-fabric rates + a reduction
pass). The split therefore LOSES at every size where the 9070 lane is
compute-bound, and can only win when the 9070 is launch/latency-bound
and the iGPU work fully overlaps — i.e., never for a single GEMM, which
is a single synchronised operation. Smallest iGPU share that helps: none
exists for one GEMM; the helping regime is many independent GEMMs
(MULTI's batched case), where the iGPU takes whole GEMMs off the queue.

## #1962 where adding the iGPU turns net negative

From the same model: the iGPU is net negative whenever its assigned
share must synchronise with the 9070's result (split-GEMM merges, shared
partials) — the merge tax exceeds its 1–3% FLOP contribution at any
realistic rate. It turns net positive only for embarrassingly parallel,
merge-free work (independent GEMMs, independent tokens' worth of small
ops) where its contribution is pure addition and the copy of its inputs
is amortised over ≥ ~10 MFLOP per byte copied. Crossover rule: if the
work item needs a merge, keep it on the 9070; if it doesn't, the iGPU
helps from the first item.
