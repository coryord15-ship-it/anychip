# DRAFT - NOT POSTED

# Docs patch: gfx1201 INT4 WMMA library exposure

**Applies to:** rocWMMA data-type / precision docs and hipBLASLt
dtype notes for gfx12.

## Suggested text

On gfx1201 (RDNA4), clang accepts
`__builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12` and emits
`v_wmma_i32_16x16x32_iu4`. The settlement FB1 probe measured
482.5 TOPS
(rig-measured kernel microbench, register-resident issue-rate bound,
RX 9070 XT, ROCm 7.2.4). rocWMMA 7.2.4 headers carry no iu4
instantiation. hipBLASLt has no INT4 WMMA path in the campaign
record. The library INT4 grid cell is an emulation on an fp16
carrier at 36.295 TOPS (2048^3, Dec 12, 2026). Those two figures
have different measurement kinds and are not a speedup ratio.

Evidence: `chips/amd/gfx1201/profile.json` substrate `iu4_wmma`,
`campaigns/fp8-2000/WHY-PHASE-LOG.md`.

This patch is a draft. It is not submitted to an upstream docs repo.
