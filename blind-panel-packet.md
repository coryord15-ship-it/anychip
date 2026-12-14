Two GEMM kernels were produced by the same code generator for the same GPU (AMD RX 5700 XT, gfx1010). Kernel A computes in FP32 and produces exact results. Kernel B computes in FP16, with different feature flags enabled; its output values are all correct, but they are systematically misplaced in the output matrix.

The sample below is from a correctness harness run of the FP16 configuration (three algorithm variants, M = N = K = 64). The inputs were chosen so that the expected value of each output element equals that element's linear index in the matrix plus one, so the home position of any value can be read directly from the value itself. For each mismatch the harness prints the position it read, the value found there (got), and the value that belongs there (want).

Question: find the term in kernel B's store-address computation that accounts for the misplacement. State what that term computes, what it should compute instead, and show the arithmetic that connects the term to the offset observed in the sample. Excerpt B is the generated assembly of one of the FP16 kernels from that same run; excerpt A is the corresponding code from kernel A, included as the correct reference.

## Proof-output sample

```
DEVICE: AMD Radeon RX 5700 XT arch=gfx1010:xnack-
CASE ID_A_lo M=64 N=64 K=64 algos=3
  MISMATCH algo0 (i=0,j=0) got=1029 want=1
  MISMATCH algo0 (i=1,j=0) got=1093 want=65
  MISMATCH algo0 (i=2,j=0) got=1157 want=129
  MISMATCH algo0 (i=3,j=0) got=1221 want=193
  MISMATCH algo0 (i=4,j=0) got=1285 want=257
  algo 0 mismatches=2048 / 4096
  MISMATCH algo1 (i=0,j=0) got=521 want=1
  MISMATCH algo1 (i=1,j=0) got=585 want=65
  MISMATCH algo1 (i=2,j=0) got=649 want=129
  MISMATCH algo1 (i=3,j=0) got=713 want=193
  MISMATCH algo1 (i=4,j=0) got=777 want=257
  algo 1 mismatches=2048 / 4096
  MISMATCH algo2 (i=0,j=0) got=521 want=1
  MISMATCH algo2 (i=1,j=0) got=585 want=65
  MISMATCH algo2 (i=2,j=0) got=649 want=129
  MISMATCH algo2 (i=3,j=0) got=713 want=193
  MISMATCH algo2 (i=4,j=0) got=777 want=257
  algo 2 mismatches=2048 / 4096
```

## Kernel A — FP32, exact

Source file: TensileLibrary_SS_SS_HA_Bias_SAV_UA_Type_SS_Contraction_l_Ailk_Bjlk_Cijk_Dijk_gfx1010.co

```
label_toPGR1end_OptNLL:
s_and_b32 s8, s5, 0xff
s_cmp_eq_u32 s8, 2
s_cbranch_scc1 label_LoadExternalEpilogueStruct
s_load_dwordx8 s[48:55], s[0:1], 0x58
s_load_dword s56, s[0:1], 0x78
s_branch label_LoadExternalEpilogueStructEnd
label_LoadExternalEpilogueStruct:
s_load_dwordx4 s[48:51], s[0:1], 0x90
s_load_dwordx2 s[52:53], s[0:1], 0xa0
s_load_dwordx2 s[54:55], s[0:1], 0xb8
s_load_dword s56, s[0:1], 0xc0
label_LoadExternalEpilogueStructEnd:
v_lshrrev_b32_e32 v5, 3, v26
v_and_b32_e32 v4, 7, v26
v_mul_lo_u32 v6, v5, s44
v_mul_lo_u32 v7, v5, s42
s_mul_i32 s58, 16, s2
v_add_nc_u32_e32 v4, s58, v4
s_mul_i32 s60, 16, s3
v_add_nc_u32_e32 v5, s60, v5
s_waitcnt lgkmcnt(0)
s_mov_b64 s[28:29], s[48:49]
s_mov_b32 s31, 0x31004000
s_cmp_eq_u64 s[48:49], 0
s_cselect_b32 s30, 0, s24
s_mul_i32 s30, 4, s30
s_add_u32 s8, s4, 1
s_mul_i32 s8, s53, s8
s_cmp_eq_u32 s8, 0
s_cselect_b32 s8, s24, s8
s_mov_b64 s[32:33], s[50:51]
s_mov_b32 s35, 0x31004000
s_cmp_eq_u64 s[50:51], 0
s_cselect_b32 s34, 0, s8
s_mul_i32 s8, 16, s2
v_add_nc_u32_e32 v12, s8, v26
s_mul_i32 s34, 4, s34
s_mul_i32 s8, s53, s4
v_add_nc_u32_e32 v10, s8, v12
v_lshlrev_b32_e32 v10, 2, v10
v_lshlrev_b32_e32 v11, 2, v12
s_mul_i32 s8, 16, s3
v_add_nc_u32_e32 v12, s8, v26
buffer_load_dword v8, v10, s[32:35], 0 offen
buffer_load_dword v9, v11, s[28:31], 0 offen
v_lshlrev_b32_e32 v12, 2, v26
s_barrier
s_waitcnt vmcnt(1)
ds_write_b32 v12, v8
v_cmp_gt_u32_e64 s48, s30, 0
s_waitcnt vmcnt(0)
v_cndmask_b32_e64 v9, 1.0, v9, s48
ds_write_b32 v12, v9 offset:256
s_cmpk_eq_u32 s56, 0x3
s_cbranch_scc1 label_To_Activation_Gelu_VW1
s_cmpk_eq_u32 s56, 0x5
s_cbranch_scc1 label_To_Activation_Relu_VW1
s_cmpk_eq_u32 s56, 0x6
s_cbranch_scc1 label_To_Activation_Sigmoid_VW1
s_cmpk_eq_u32 s56, 0xb
s_cbranch_scc1 label_To_Activation_Silu_VW1
s_cmpk_eq_u32 s56, 0xd
s_cbranch_scc1 label_To_Activation_Clamp_VW1
label_To_Activation_None_VW1:
s_getpc_b64 s[12:13]
s_add_i32 s8, 0x1108, 4
s_add_u32 s12, s12, s8
s_addc_u32 s13, s13, 0
s_branch label_ActivationSetPCAddrEnd
label_To_Activation_Gelu_VW1:
s_getpc_b64 s[12:13]
s_add_i32 s8, 0x10f4, 4
s_add_u32 s12, s12, s8
s_addc_u32 s13, s13, 0
s_branch label_ActivationSetPCAddrEnd
label_To_Activation_Relu_VW1:
s_getpc_b64 s[12:13]
s_add_i32 s8, 0x1118, 4
s_add_u32 s12, s12, s8
s_addc_u32 s13, s13, 0
s_branch label_ActivationSetPCAddrEnd
label_To_Activation_Sigmoid_VW1:
s_getpc_b64 s[12:13]
s_add_i32 s8, 0x110c, 4
s_add_u32 s12, s12, s8
s_addc_u32 s13, s13, 0
s_branch label_ActivationSetPCAddrEnd
label_To_Activation_Silu_VW1:
s_getpc_b64 s[12:13]
s_add_i32 s8, 0x110c, 4
s_add_u32 s12, s12, s8
s_addc_u32 s13, s13, 0
s_branch label_ActivationSetPCAddrEnd
label_To_Activation_Clamp_VW1:
s_getpc_b64 s[12:13]
s_add_i32 s8, 0x1110, 4
s_add_u32 s12, s12, s8
s_addc_u32 s13, s13, 0
s_branch label_ActivationSetPCAddrEnd
label_GW_B0_OptNLL_MB:
s_mul_i32 s30, 16, s2
v_sub_nc_u32_e64 v13, v4, s30
v_lshlrev_b32_e32 v13, 2, v13
s_waitcnt lgkmcnt(0)
s_barrier
ds_read_b32 v14, v13
ds_read_b32 v15, v13 offset:256
ds_read_b32 v16, v13 offset:32
ds_read_b32 v17, v13 offset:288
v_add_lshl_u32 v11, v7, v4, 2
s_waitcnt lgkmcnt(2)
v_mul_f32_e32 v0, v15, v0
v_add_f32_e32 v8, v14, v0
s_swappc_b64 s[28:29], s[12:13]
v_mov_b32_e32 v0, v8
buffer_store_dword v0, v11, s[16:19], 0 offen
s_waitcnt lgkmcnt(0)
v_mul_f32_e32 v1, v17, v1
v_add_f32_e32 v8, v16, v1
s_swappc_b64 s[28:29], s[12:13]
v_mov_b32_e32 v1, v8
buffer_store_dword v1, v11, s[16:19], 0 offen offset:32
v_mul_f32_e32 v2, v15, v2
v_add_f32_e32 v8, v14, v2
s_swappc_b64 s[28:29], s[12:13]
v_mov_b32_e32 v2, v8
s_mul_i32 s30, s42, 32
s_add_u32 s16, s16, s30
s_addc_u32 s17, s17, 0
buffer_store_dword v2, v11, s[16:19], 0 offen
v_mul_f32_e32 v3, v17, v3
v_add_f32_e32 v8, v16, v3
s_swappc_b64 s[28:29], s[12:13]
v_mov_b32_e32 v3, v8
buffer_store_dword v3, v11, s[16:19], 0 offen offset:32
s_branch label_GW_End
label_GW_End:
s_endpgm
```

## Kernel B — FP16, misplacing

Source file: Cijk_Alik_Bljk_HSS_BH_Bias_HA_S_SAV_UserArgs_MT1IztkP4a1oKeLE6nV9emzjTw3KpzMg01f65nXdL4qABc=.s

```
label_Summation_End_OptNLL:
.set sgprAddressScaleAlphaVec, 48
.set sgprAddressBias, 50
.set sgprBiasType, 52
.set sgprBiasStride, 53
.set sgpractivationAlpha, 54
.set sgpractivationBeta, 55
.set sgprActivationType, 56
s_and_b32 s8, s[sgprArgType], 0xff
s_cmp_eq_u32 s8, 2
s_cbranch_scc1 label_LoadExternalEpilogueStruct
s_load_dwordx8 s[48:55], s[sgprKernArgAddress:sgprKernArgAddress+1], 88
s_load_dword s56, s[sgprKernArgAddress:sgprKernArgAddress+1], 120
s_branch label_LoadExternalEpilogueStructEnd
label_LoadExternalEpilogueStruct:
s_load_dwordx4 s[48:51], s[sgprKernArgAddress:sgprKernArgAddress+1], 144
s_load_dwordx2 s[52:53], s[sgprKernArgAddress:sgprKernArgAddress+1], 160
s_load_dwordx2 s[54:55], s[sgprKernArgAddress:sgprKernArgAddress+1], 184
s_load_dword s56, s[sgprKernArgAddress:sgprKernArgAddress+1], 192
label_LoadExternalEpilogueStructEnd:
.set sgprSrdScaleAlphaVec, 28
.set sgprSrdBias, 32
v_lshrrev_b32 v3, 3, v[vgprSerial]
v_and_b32 v2, 7, v[vgprSerial]
v_mul_lo_u32 v4, v3, s[sgprStrideC1J]
v_mul_lo_u32 v5, v3, s[sgprStrideD1J]
s_mul_i32 s58, 0x10, s[sgprWorkGroup0]
v_add_nc_u32 v2, s58, v2
s_mul_i32 s60, 0x8, s[sgprWorkGroup1]
v_add_nc_u32 v3, s60, v3
s_waitcnt lgkmcnt(0)
s_mov_b64 s[sgprSrdScaleAlphaVec+0:sgprSrdScaleAlphaVec+0+1], s[sgprAddressScaleAlphaVec+0:sgprAddressScaleAlphaVec+0+1]
s_mov_b32 s[sgprSrdScaleAlphaVec+3], Srd127_96
s_cmp_eq_u64 s[sgprAddressScaleAlphaVec+0:sgprAddressScaleAlphaVec+0+1], 0
s_cselect_b32 s[sgprSrdScaleAlphaVec+2], 0, s[sgprSizeI]
s_mul_i32 s[sgprSrdScaleAlphaVec+2], 0x4, s[sgprSrdScaleAlphaVec+2]
s_add_u32 s8, s[sgprWorkGroup2], 0x1
s_mul_i32 s8, s[sgprBiasStride], s8
s_cmp_eq_u32 s8, 0
s_cselect_b32 s8, s[sgprSizeI], s8
s_mov_b64 s[sgprSrdBias+0:sgprSrdBias+0+1], s[sgprAddressBias+0:sgprAddressBias+0+1]
s_mov_b32 s[sgprSrdBias+3], Srd127_96
s_cmp_eq_u64 s[sgprAddressBias+0:sgprAddressBias+0+1], 0
s_cselect_b32 s[sgprSrdBias+2], 0, s8
label_Load_Biasf32_0:
s_cmpk_lg_u32 s[sgprBiasType], 0
s_cbranch_scc1 label_Load_Biasf16_0
s_mul_i32 s8, 16, s[sgprWorkGroup0]
v_add_nc_u32 v10, s8, v[vgprSerial]
s_mul_i32 s[sgprSrdBias+2], 0x4, s[sgprSrdBias+2]
s_mul_i32 s8, s[sgprBiasStride], s[sgprWorkGroup2]
v_add_nc_u32 v8, s8, v10
v_lshlrev_b32 v8, 0x2, v8
v_lshlrev_b32 v9, 0x2, v10
s_mul_i32 s8, 8, s[sgprWorkGroup1]
v_add_nc_u32 v10, s8, v[vgprSerial]
buffer_load_dword v6, v8, s[sgprSrdBias:sgprSrdBias+3], 0 offen offset:0
buffer_load_dword v7, v9, s[sgprSrdScaleAlphaVec:sgprSrdScaleAlphaVec+3], 0 offen offset:0
v_lshlrev_b32 v10, 0x2, v[vgprSerial]
s_barrier
s_waitcnt vmcnt(1)
ds_write_b32 v10, v6 offset:0
v_cmp_gt_u32 s[sgprAddressScaleAlphaVec], s[sgprSrdScaleAlphaVec+2], 0
s_waitcnt vmcnt(0)
v_cndmask_b32 v7, 1.0, v7, s[sgprAddressScaleAlphaVec]
ds_write_b32 v10, v7 offset:256
s_branch label_Load_Bias_End
label_Load_Biasf16_0:
s_cmpk_lg_u32 s[sgprBiasType], 4
s_cbranch_scc1 label_Load_Bias_End
s_mul_i32 s8, 16, s[sgprWorkGroup0]
v_add_nc_u32 v10, s8, v[vgprSerial]
s_mul_i32 s[sgprSrdBias+2], 0x2, s[sgprSrdBias+2]
s_mul_i32 s8, s[sgprBiasStride], s[sgprWorkGroup2]
v_add_nc_u32 v8, s8, v10
v_lshlrev_b32 v8, 0x1, v8
v_lshlrev_b32 v9, 0x2, v10
s_mul_i32 s8, 8, s[sgprWorkGroup1]
v_add_nc_u32 v10, s8, v[vgprSerial]
buffer_load_short_d16 v6, v8, s[sgprSrdBias:sgprSrdBias+3], 0 offen offset:0
buffer_load_dword v7, v9, s[sgprSrdScaleAlphaVec:sgprSrdScaleAlphaVec+3], 0 offen offset:0
v_lshlrev_b32 v10, 0x2, v[vgprSerial]
s_barrier
s_waitcnt vmcnt(1)
v_cvt_f32_f16 v6, v6 src0_sel:WORD_0
ds_write_b32 v10, v6 offset:0
v_cmp_gt_u32 s[sgprAddressScaleAlphaVec], s[sgprSrdScaleAlphaVec+2], 0
s_waitcnt vmcnt(0)
v_cndmask_b32 v7, 1.0, v7, s[sgprAddressScaleAlphaVec]
ds_write_b32 v10, v7 offset:256
s_branch label_Load_Bias_End
label_Load_Bias_End:
.set sgprAddressScaleAlphaVec, UNDEF
.set sgprSrdScaleAlphaVec, UNDEF
s_cmpk_eq_u32 s[sgprActivationType], 3
s_cbranch_scc1 label_To_Activation_Gelu_VW1
s_cmpk_eq_u32 s[sgprActivationType], 5
s_cbranch_scc1 label_To_Activation_Relu_VW1
s_cmpk_eq_u32 s[sgprActivationType], 6
s_cbranch_scc1 label_To_Activation_Sigmoid_VW1
s_cmpk_eq_u32 s[sgprActivationType], 11
s_cbranch_scc1 label_To_Activation_Silu_VW1
s_cmpk_eq_u32 s[sgprActivationType], 13
s_cbranch_scc1 label_To_Activation_Clamp_VW1
label_To_Activation_None_VW1:
s_getpc_b64 s[12:13]
s_add_i32 s8, label_Activation_None_VW1, 4
s_add_u32 s12, s12, s8
s_addc_u32 s13, s13, 0
s_branch label_ActivationSetPCAddrEnd
label_To_Activation_Gelu_VW1:
s_getpc_b64 s[12:13]
s_add_i32 s8, label_Activation_Gelu_VW1, 4
s_add_u32 s12, s12, s8
s_addc_u32 s13, s13, 0
s_branch label_ActivationSetPCAddrEnd
label_To_Activation_Relu_VW1:
s_getpc_b64 s[12:13]
s_add_i32 s8, label_Activation_Relu_VW1, 4
s_add_u32 s12, s12, s8
s_addc_u32 s13, s13, 0
s_branch label_ActivationSetPCAddrEnd
label_To_Activation_Sigmoid_VW1:
s_getpc_b64 s[12:13]
s_add_i32 s8, label_Activation_Sigmoid_VW1, 4
s_add_u32 s12, s12, s8
s_addc_u32 s13, s13, 0
s_branch label_ActivationSetPCAddrEnd
label_To_Activation_Silu_VW1:
s_getpc_b64 s[12:13]
s_add_i32 s8, label_Activation_Silu_VW1, 4
s_add_u32 s12, s12, s8
s_addc_u32 s13, s13, 0
s_branch label_ActivationSetPCAddrEnd
label_To_Activation_Clamp_VW1:
s_getpc_b64 s[12:13]
s_add_i32 s8, label_Activation_Clamp_VW1, 4
s_add_u32 s12, s12, s8
s_addc_u32 s13, s13, 0
s_branch label_ActivationSetPCAddrEnd
label_ActivationSetPCAddrEnd:
label_GW_B0_OptNLL_MB:
label_GW_B0_FD0_OptNLL_MB:
label_GW_B0_FD0_VW1_OptNLL_MB_Then:
s_mul_i32 s8, 16, s[sgprWorkGroup0]
v_sub_nc_u32 v11, v2, s8
v_lshlrev_b32 v11, 0x2, v11
s_waitcnt lgkmcnt(0)
s_barrier
ds_read_b32 v12, v11 offset:0
ds_read_b32 v13, v11 offset:256
ds_read_b32 v14, v11 offset:32
ds_read_b32 v15, v11 offset:288
v_add_lshl_u32 v9, v5, v2, 2
s_waitcnt lgkmcnt(2)
v_mul_f32 v[vgprValuC+0], v13, v[vgprValuC+0]
v_add_f32 v6, v12, v[vgprValuC+0]
s_swappc_b64 s[28:29], s[12:13]
v_mov_b32 v0, v6
buffer_store_dword v0, v9, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0
s_waitcnt lgkmcnt(0)
v_mul_f32 v[vgprValuC+1], v15, v[vgprValuC+1]
v_add_f32 v6, v14, v[vgprValuC+1]
s_swappc_b64 s[28:29], s[12:13]
v_mov_b32 v1, v6
buffer_store_dword v1, v9, s[sgprSrdD:sgprSrdD+3], 0 offen offset:32
s_branch label_GW_End
label_GW_End:
s_endpgm
```
