# AnyChip Vulkan Batch B — 5700 XT + iGPU, real-tensor formats

Jobs: `20261226-081259-anychip-vulkan-batchb-5700-igpu` (run 1) and a
re-run with a results-file write added (run 2) — both done, exit 0.
The re-run exists because the agent's output_tail cap (20,000 chars)
truncated the base64 results blob; run 2 also wrote the full JSON to a
file in the agent dir, fetched in slices. Full data:
`results-batchB.json`. Harness identical to batch A (same shaders, same
quantizer semantics, device-local memory fix included).

Devices verified by enumerated name in-job:
`0 = AMD Radeon RX 9070 XT`, `1 = AMD Radeon(TM) Graphics` (iGPU),
`2 = AMD Radeon RX 5700 XT`.

## Real-tensor elementwise grades (Qwen4 blk.10.ffn_gate_exps, 4,199,936 weights)

Host-computed quantization metrics — identical on both devices, and
identical to batch A's numbers, as they must be:

| format | rel RMS err | SNR dB |
|---|---|---|
| fp8_e4m3 | 0.0294 | 30.62 |
| fp8_e5m2 | 0.0527 | 25.57 |
| fp8_e3m4 | 0.1660 | 15.60 |
| fp4_e2m1 | 0.9990 | 0.008 |
| fp4_e1m2 | 0.9990 | 0.008 |

## GPU shader correctness

Subset grading (house / weight_small / wide / real pairs) on both the
5700 XT (gfx1010) and the iGPU (gfx1036): **decode mismatches = 0** in
every set and format; GPU dots equal the fp64 anchor over quantized
values (err_vs_quantized = 0.0). The packed shaders compute the same
formats on RDNA1 and the iGPU as on RDNA4.

## Throughput — batched dot 1024×4096×8, naive scalar unpack path

| format | 5700 XT Gelem/s | iGPU Gelem/s | (9070 XT, batch A) |
|---|---|---|---|
| fp32 | 39.5 | 12.3 | 108.9 |
| fp4_e2m1 | 18.3 | 5.5 | 57.8 |
| fp4_e1m2 | 18.2 | 5.6 | 58.1 |
| fp8_e4m3 | 16.9 | 4.3 | 51.2 |
| fp8_e5m2 | 16.7 | 4.5 | 52.7 |
| fp8_e3m4 | 16.6 | 4.5 | 51.2 |

Same shape as batch A on all three devices: on this unpack path the
packed formats are unpack-bound and plain fp32 wins. That is a property
of the scalar unpack shader, not of the formats — recorded as such.

## Verdict

Batch A's real-tensor verdict is now confirmed on all three roster
GPUs: **fp8_e4m3 is the fp8 pick; fp8_e3m4 is the worst fp8 on real
weights; bare fp4 (either split) collapses without per-block scales.**
No device showed a decode discrepancy.
