## New evidence

New evidence from the complete output matrix of the same FP16 correctness run (M = N = K = 64) supersedes the reading suggested by the first packet's sample. The output is not a uniform translation. Each thread issues four batch stores meant for four different slots; all four land on the thread's slot-(0,0) address. Only the last store's value survives; the other three slot addresses are never written and remain 0. For algo0, exactly 512 of the 4096 outputs are nonzero, all of them in the slot-0 address quarter, and each surviving value equals the true value of element (i+16, j+4) — the slot-(1,1) element of the (16,4) subgroup tile. The same law holds for algo1 with the (8,8) subgroup tile: the surviving value at each slot-0 address is the true value of element (i+8, j+8).

## Question

The two excerpts below show the GlobalSplitU global-write region of the same kernel in two forms. Excerpt G is the writer-generated assembly text; its store blocks read as correct. Excerpt P is the disassembly of the code object that actually ran in the proof. Find where the per-element store address advance is lost between Excerpt G and Excerpt P. Name the instruction — or the missing step — responsible, and state what the generator should have emitted instead.

## Excerpt G — writer-generated assembly

Source file: Cijk_Alik_Bljk_HSS_BH_Bias_HA_S_SAV_UserArgs_MT1IztkP4a1oKeLE6nV9emzjTw3KpzMg01f65nXdL4qABc=.s

```
s_cbranch_scc0 label_GW_B1_GSU1
label_GW_B0_GSU1:
label_GW_B0_FD0_GSU1:
s_and_b32 s58, 15, s[sgprSizeI]
s_add_u32 s59, -0x1, s[sgprNumWorkGroups0]
s_cmp_ge_u32 s[sgprWorkGroup0], s59
s_cselect_b32 s58, s58, 0
s_cmpk_gt_u32 s58, 0
s_cbranch_scc1 label_GW_B0_FD0_VW1_GSU1_Else
s_and_b32 s58, 7, s[sgprSizeJ]
s_add_u32 s59, -0x1, s[sgprNumWorkGroups1]
s_cmp_ge_u32 s[sgprWorkGroup1], s59
s_cselect_b32 s58, s58, 0
s_cmpk_gt_u32 s58, 0
s_cbranch_scc1 label_GW_B0_FD0_VW1_GSU1_Then
label_GW_B0_FD0_VW1_GSU1_NonEdge:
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
v_mul_f32 v[vgprValuC+0], s[sgprAlpha], v[vgprValuC+0]
v_mul_f32 v[vgprValuC+0+1], s[sgprAlpha], v[vgprValuC+0+1]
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
s_branch label_GW_End_2
label_GW_B0_FD0_VW1_GSU1_NonEdgeEnd:
label_GW_B0_FD0_VW1_GSU1_Else:
label_GW_B0_FD0_VW1_GSU1_Then:
v_mov_b32 v8, BufferOOB
v_cmp_lt_u32 s58, v2, s[sgprSizeI]
v_cmp_lt_u32 s60, v3, s[sgprSizeJ]
s_and_b32 s60, s58, s60
s_mul_i32 s58, 16, s[sgprWorkGroup0]
v_sub_nc_u32 v12, v2, s58
v_lshlrev_b32 v12, 0x2, v12
s_waitcnt lgkmcnt(0)
s_barrier
ds_read_b32 v9, v12 offset:0
ds_read_b32 v10, v12 offset:256
v_add_lshl_u32 v11, v5, v2, 2
v_cndmask_b32 v11, v8, v11, s60
v_add_co_u32 v6, vcc_lo, v2, 8
v_cmp_lt_u32 s58, v6, s[sgprSizeI]
v_cmp_lt_u32 s60, v3, s[sgprSizeJ]
s_and_b32 s60, s58, s60
s_mul_i32 s58, 16, s[sgprWorkGroup0]
v_sub_nc_u32 v17, v6, s58
v_lshlrev_b32 v17, 0x2, v17
ds_read_b32 v13, v17 offset:0
ds_read_b32 v14, v17 offset:256
v_add_lshl_u32 v15, v5, v6, 2
v_cndmask_b32 v15, v8, v15, s60
v_mul_f32 v[vgprValuC+0], s[sgprAlpha], v[vgprValuC+0]
v_mul_f32 v[vgprValuC+0+1], s[sgprAlpha], v[vgprValuC+0+1]
s_waitcnt lgkmcnt(0)
v_mul_f32 v[vgprValuC+0], v10, v[vgprValuC+0]
v_add_f32 v6, v9, v[vgprValuC+0]
s_swappc_b64 s[28:29], s[12:13]
v_mov_b32 v0, v6
buffer_store_dword v0, v11, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0
v_mul_f32 v[vgprValuC+1], v14, v[vgprValuC+1]
v_add_f32 v6, v13, v[vgprValuC+1]
s_swappc_b64 s[28:29], s[12:13]
v_mov_b32 v1, v6
buffer_store_dword v1, v15, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0
s_branch label_GW_End_2
label_GW_B1_GSU1:
label_GW_B1_FD0_GSU1:
s_and_b32 s58, 15, s[sgprSizeI]
s_add_u32 s59, -0x1, s[sgprNumWorkGroups0]
s_cmp_ge_u32 s[sgprWorkGroup0], s59
s_cselect_b32 s58, s58, 0
s_cmpk_gt_u32 s58, 0
s_cbranch_scc1 label_GW_B1_FD0_VW1_GSU1_Else
s_and_b32 s58, 7, s[sgprSizeJ]
s_add_u32 s59, -0x1, s[sgprNumWorkGroups1]
s_cmp_ge_u32 s[sgprWorkGroup1], s59
s_cselect_b32 s58, s58, 0
s_cmpk_gt_u32 s58, 0
s_cbranch_scc1 label_GW_B1_FD0_VW1_GSU1_Then
label_GW_B1_FD0_VW1_GSU1_NonEdge:
v_add_lshl_u32 v10, v4, v2, 2
buffer_load_dword v12, v10, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0
s_mul_i32 s8, 16, s[sgprWorkGroup0]
v_sub_nc_u32 v11, v2, s8
v_lshlrev_b32 v11, 0x2, v11
s_waitcnt lgkmcnt(0)
s_barrier
ds_read_b32 v13, v11 offset:0
ds_read_b32 v14, v11 offset:256
buffer_load_dword v15, v10, s[sgprSrdC:sgprSrdC+3], 0 offen offset:32
ds_read_b32 v17, v11 offset:32
ds_read_b32 v18, v11 offset:288
v_add_lshl_u32 v9, v5, v2, 2
v_mul_f32 v[vgprValuC+0], s[sgprAlpha], v[vgprValuC+0]
v_mul_f32 v[vgprValuC+0+1], s[sgprAlpha], v[vgprValuC+0+1]
s_waitcnt lgkmcnt(2), vmcnt(1)
v_mul_f32 v[vgprValuC+0], v14, v[vgprValuC+0]
v_fmac_f32 v[vgprValuC+0], v12, s[sgprBeta]
v_add_f32 v6, v13, v[vgprValuC+0]
s_swappc_b64 s[28:29], s[12:13]
v_mov_b32 v0, v6
buffer_store_dword v0, v9, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0
s_waitcnt 0
v_mul_f32 v[vgprValuC+1], v18, v[vgprValuC+1]
v_fmac_f32 v[vgprValuC+1], v15, s[sgprBeta]
v_add_f32 v6, v17, v[vgprValuC+1]
s_swappc_b64 s[28:29], s[12:13]
v_mov_b32 v1, v6
buffer_store_dword v1, v9, s[sgprSrdD:sgprSrdD+3], 0 offen offset:32
s_branch label_GW_End_2
label_GW_B1_FD0_VW1_GSU1_NonEdgeEnd:
label_GW_B1_FD0_VW1_GSU1_Else:
label_GW_B1_FD0_VW1_GSU1_Then:
v_mov_b32 v8, BufferOOB
v_cmp_lt_u32 s58, v2, s[sgprSizeI]
v_cmp_lt_u32 s60, v3, s[sgprSizeJ]
s_and_b32 s60, s58, s60
v_add_lshl_u32 v12, v4, v2, 2
v_cndmask_b32 v12, v8, v12, s60
buffer_load_dword v9, v12, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0
s_mul_i32 s58, 16, s[sgprWorkGroup0]
v_sub_nc_u32 v13, v2, s58
v_lshlrev_b32 v13, 0x2, v13
s_waitcnt lgkmcnt(0)
s_barrier
ds_read_b32 v10, v13 offset:0
ds_read_b32 v11, v13 offset:256
v_add_lshl_u32 v12, v5, v2, 2
v_cndmask_b32 v12, v8, v12, s60
v_add_co_u32 v6, vcc_lo, v2, 8
v_cmp_lt_u32 s58, v6, s[sgprSizeI]
v_cmp_lt_u32 s60, v3, s[sgprSizeJ]
s_and_b32 s60, s58, s60
v_add_lshl_u32 v18, v4, v6, 2
v_cndmask_b32 v18, v8, v18, s60
buffer_load_dword v14, v18, s[sgprSrdC:sgprSrdC+3], 0 offen offset:0
s_mul_i32 s58, 16, s[sgprWorkGroup0]
v_sub_nc_u32 v19, v6, s58
v_lshlrev_b32 v19, 0x2, v19
ds_read_b32 v15, v19 offset:0
ds_read_b32 v17, v19 offset:256
v_add_lshl_u32 v18, v5, v6, 2
v_cndmask_b32 v18, v8, v18, s60
v_mul_f32 v[vgprValuC+0], s[sgprAlpha], v[vgprValuC+0]
v_mul_f32 v[vgprValuC+0+1], s[sgprAlpha], v[vgprValuC+0+1]
s_waitcnt 0
v_mul_f32 v[vgprValuC+0], v11, v[vgprValuC+0]
v_fmac_f32 v[vgprValuC+0], v9, s[sgprBeta]
v_add_f32 v6, v10, v[vgprValuC+0]
s_swappc_b64 s[28:29], s[12:13]
v_mov_b32 v0, v6
buffer_store_dword v0, v12, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0
v_mul_f32 v[vgprValuC+1], v17, v[vgprValuC+1]
v_fmac_f32 v[vgprValuC+1], v14, s[sgprBeta]
v_add_f32 v6, v15, v[vgprValuC+1]
s_swappc_b64 s[28:29], s[12:13]
v_mov_b32 v1, v6
buffer_store_dword v1, v18, s[sgprSrdD:sgprSrdD+3], 0 offen offset:0
s_branch label_GW_End_2
label_GW_End_2:
```

## Excerpt P — disassembly of the code object that ran

Source file: p5-dis.txt (disassembly of the extracted proof code object, first kernel)

```
	s_cbranch_scc0 label_GW_B1_FD0_GSU1

00000000000085b0 <label_GW_B0_GSU1>:
	s_and_b32 s58, 15, s24
	s_add_u32 s59, -1, s14
	s_cmp_ge_u32 s2, s59
	s_cselect_b32 s58, s58, 0
	s_cmpk_gt_u32 s58, 0x0
	s_cbranch_scc1 label_GW_B0_FD0_VW1_GSU1_Else
	s_and_b32 s58, 15, s25
	s_add_u32 s59, -1, s15
	s_cmp_ge_u32 s3, s59
	s_cselect_b32 s58, s58, 0
	s_cmpk_gt_u32 s58, 0x0
	s_cbranch_scc1 label_GW_B0_FD0_VW1_GSU1_Else

00000000000085e0 <label_GW_B0_FD0_VW1_GSU1_NonEdge>:
	s_mul_i32 s8, 16, s2
	v_sub_nc_u32_e64 v13, v4, s8
	v_lshlrev_b32_e32 v13, 2, v13
	s_waitcnt lgkmcnt(0)
	s_barrier
	ds_read_b32 v14, v13
	ds_read_b32 v15, v13 offset:256
	ds_read_b32 v16, v13 offset:32
	ds_read_b32 v17, v13 offset:288
	v_add_lshl_u32 v11, v7, v4, 2
	v_mul_f32_e32 v0, s36, v0
	v_mul_f32_e32 v1, s36, v1
	v_mul_f32_e32 v2, s36, v2
	v_mul_f32_e32 v3, s36, v3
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
	s_mul_i32 s8, s42, 32
	s_add_u32 s16, s16, s8
	s_addc_u32 s17, s17, 0
	buffer_store_dword v2, v11, s[16:19], 0 offen
	v_mul_f32_e32 v3, v17, v3
	v_add_f32_e32 v8, v16, v3
	s_swappc_b64 s[28:29], s[12:13]
	v_mov_b32_e32 v3, v8
	buffer_store_dword v3, v11, s[16:19], 0 offen offset:32
	s_branch label_GW_End_2

00000000000086a8 <label_GW_B0_FD0_VW1_GSU1_Then>:
	v_mov_b32_e32 v10, 0xfffff000
	v_cmp_lt_u32_e64 s58, v4, s24
	v_cmp_lt_u32_e64 s60, v5, s25
	s_and_b32 s60, s58, s60
	s_mul_i32 s58, 16, s2
	v_sub_nc_u32_e64 v14, v4, s58
	v_lshlrev_b32_e32 v14, 2, v14
	s_waitcnt lgkmcnt(0)
	s_barrier
	ds_read_b32 v11, v14
	ds_read_b32 v12, v14 offset:256
	v_add_lshl_u32 v13, v7, v4, 2
	v_cndmask_b32_e64 v13, v10, v13, s60
	v_add_co_u32 v8, vcc_lo, v4, 8
	v_cmp_lt_u32_e64 s58, v8, s24
	v_cmp_lt_u32_e64 s60, v5, s25
	s_and_b32 s60, s58, s60
	s_mul_i32 s58, 16, s2
	v_sub_nc_u32_e64 v18, v8, s58
	v_lshlrev_b32_e32 v18, 2, v18
	ds_read_b32 v15, v18
	ds_read_b32 v16, v18 offset:256
	v_add_lshl_u32 v17, v7, v8, 2
	v_cndmask_b32_e64 v17, v10, v17, s60
	v_add_co_u32 v5, vcc_lo, v5, 8
	s_mul_i32 s58, s44, 8
	v_add_nc_i32 v6, v6, s58
	s_mul_i32 s58, s42, 8
	v_add_nc_i32 v7, v7, s58
	v_cmp_lt_u32_e64 s58, v4, s24
	v_cmp_lt_u32_e64 s60, v5, s25
	s_and_b32 s60, s58, s60
	s_mul_i32 s58, 16, s2
	v_sub_nc_u32_e64 v20, v4, s58
	v_lshlrev_b32_e32 v20, 2, v20
	v_add_lshl_u32 v19, v7, v4, 2
	v_cndmask_b32_e64 v19, v10, v19, s60
	v_add_co_u32 v8, vcc_lo, v4, 8
	v_cmp_lt_u32_e64 s58, v8, s24
	v_cmp_lt_u32_e64 s60, v5, s25
	s_and_b32 s60, s58, s60
	s_mul_i32 s58, 16, s2
	v_sub_nc_u32_e64 v23, v8, s58
	v_lshlrev_b32_e32 v23, 2, v23
	v_add_lshl_u32 v21, v7, v8, 2
	v_cndmask_b32_e64 v21, v10, v21, s60
	v_mul_f32_e32 v0, s36, v0
	v_mul_f32_e32 v1, s36, v1
	v_mul_f32_e32 v2, s36, v2
	v_mul_f32_e32 v3, s36, v3
	s_waitcnt lgkmcnt(0)
	v_mul_f32_e32 v0, v12, v0
	v_add_f32_e32 v8, v11, v0
	s_swappc_b64 s[28:29], s[12:13]
	v_mov_b32_e32 v0, v8
	buffer_store_dword v0, v13, s[16:19], 0 offen
	v_mul_f32_e32 v1, v16, v1
	v_add_f32_e32 v8, v15, v1
	s_swappc_b64 s[28:29], s[12:13]
	v_mov_b32_e32 v1, v8
	buffer_store_dword v1, v17, s[16:19], 0 offen
	v_mul_f32_e32 v2, v12, v2
	v_add_f32_e32 v8, v11, v2
	s_swappc_b64 s[28:29], s[12:13]
	v_mov_b32_e32 v2, v8
	buffer_store_dword v2, v19, s[16:19], 0 offen
	v_mul_f32_e32 v3, v16, v3
	v_add_f32_e32 v8, v15, v3
	s_swappc_b64 s[28:29], s[12:13]
	v_mov_b32_e32 v3, v8
	buffer_store_dword v3, v21, s[16:19], 0 offen
	s_branch label_GW_End_2

0000000000008850 <label_GW_B1_GSU1>:
	s_and_b32 s58, 15, s24
	s_add_u32 s59, -1, s14
	s_cmp_ge_u32 s2, s59
	s_cselect_b32 s58, s58, 0
	s_cmpk_gt_u32 s58, 0x0
	s_cbranch_scc1 label_GW_B1_FD0_VW1_GSU1_Else
	s_and_b32 s58, 15, s25
	s_add_u32 s59, -1, s15
	s_cmp_ge_u32 s3, s59
	s_cselect_b32 s58, s58, 0
	s_cmpk_gt_u32 s58, 0x0
	s_cbranch_scc1 label_GW_B1_FD0_VW1_GSU1_Else

0000000000008880 <label_GW_B1_FD0_VW1_GSU1_NonEdge>:
	v_add_lshl_u32 v12, v6, v4, 2
	buffer_load_dword v14, v12, s[20:23], 0 offen
	s_mul_i32 s8, 16, s2
	v_sub_nc_u32_e64 v13, v4, s8
	v_lshlrev_b32_e32 v13, 2, v13
	s_waitcnt lgkmcnt(0)
	s_barrier
	ds_read_b32 v15, v13
	ds_read_b32 v16, v13 offset:256
	buffer_load_dword v17, v12, s[20:23], 0 offen offset:32
	ds_read_b32 v18, v13 offset:32
	ds_read_b32 v19, v13 offset:288
	s_mul_i32 s8, s44, 32
	s_add_u32 s20, s20, s8
	s_addc_u32 s21, s21, 0
	buffer_load_dword v20, v12, s[20:23], 0 offen
	buffer_load_dword v21, v12, s[20:23], 0 offen offset:32
	v_add_lshl_u32 v11, v7, v4, 2
	v_mul_f32_e32 v0, s36, v0
	v_mul_f32_e32 v1, s36, v1
	v_mul_f32_e32 v2, s36, v2
	v_mul_f32_e32 v3, s36, v3
	s_waitcnt vmcnt(3) lgkmcnt(2)
	v_mul_f32_e32 v0, v16, v0
	v_fmac_f32_e64 v0, v14, s37
	v_add_f32_e32 v8, v15, v0
	s_swappc_b64 s[28:29], s[12:13]
	v_mov_b32_e32 v0, v8
	buffer_store_dword v0, v11, s[16:19], 0 offen
	s_waitcnt vmcnt(2) lgkmcnt(0)
	v_mul_f32_e32 v1, v19, v1
	v_fmac_f32_e64 v1, v17, s37
	v_add_f32_e32 v8, v18, v1
	s_swappc_b64 s[28:29], s[12:13]
	v_mov_b32_e32 v1, v8
	buffer_store_dword v1, v11, s[16:19], 0 offen offset:32
	s_waitcnt vmcnt(1)
	v_mul_f32_e32 v2, v16, v2
	v_fmac_f32_e64 v2, v20, s37
	v_add_f32_e32 v8, v15, v2
	s_swappc_b64 s[28:29], s[12:13]
	v_mov_b32_e32 v2, v8
	s_mul_i32 s8, s42, 32
	s_add_u32 s16, s16, s8
	s_addc_u32 s17, s17, 0
	buffer_store_dword v2, v11, s[16:19], 0 offen
	s_waitcnt vmcnt(0)
	v_mul_f32_e32 v3, v19, v3
	v_fmac_f32_e64 v3, v21, s37
	v_add_f32_e32 v8, v18, v3
	s_swappc_b64 s[28:29], s[12:13]
	v_mov_b32_e32 v3, v8
	buffer_store_dword v3, v11, s[16:19], 0 offen offset:32
	s_branch label_GW_End_2

00000000000089a4 <label_GW_B1_FD0_VW1_GSU1_Then>:
	v_mov_b32_e32 v10, 0xfffff000
	v_cmp_lt_u32_e64 s58, v4, s24
	v_cmp_lt_u32_e64 s60, v5, s25
	s_and_b32 s60, s58, s60
	v_add_lshl_u32 v14, v6, v4, 2
	v_cndmask_b32_e64 v14, v10, v14, s60
	buffer_load_dword v11, v14, s[20:23], 0 offen
	s_mul_i32 s58, 16, s2
	v_sub_nc_u32_e64 v15, v4, s58
	v_lshlrev_b32_e32 v15, 2, v15
	s_waitcnt lgkmcnt(0)
	s_barrier
	ds_read_b32 v12, v15
	ds_read_b32 v13, v15 offset:256
	v_add_lshl_u32 v14, v7, v4, 2
	v_cndmask_b32_e64 v14, v10, v14, s60
	v_add_co_u32 v8, vcc_lo, v4, 8
	v_cmp_lt_u32_e64 s58, v8, s24
	v_cmp_lt_u32_e64 s60, v5, s25
	s_and_b32 s60, s58, s60
	v_add_lshl_u32 v19, v6, v8, 2
	v_cndmask_b32_e64 v19, v10, v19, s60
	buffer_load_dword v16, v19, s[20:23], 0 offen
	s_mul_i32 s58, 16, s2
	v_sub_nc_u32_e64 v20, v8, s58
	v_lshlrev_b32_e32 v20, 2, v20
	ds_read_b32 v17, v20
	ds_read_b32 v18, v20 offset:256
	v_add_lshl_u32 v19, v7, v8, 2
	v_cndmask_b32_e64 v19, v10, v19, s60
	v_add_co_u32 v5, vcc_lo, v5, 8
	s_mul_i32 s58, s44, 8
	v_add_nc_i32 v6, v6, s58
	s_mul_i32 s58, s42, 8
	v_add_nc_i32 v7, v7, s58
	v_cmp_lt_u32_e64 s58, v4, s24
	v_cmp_lt_u32_e64 s60, v5, s25
	s_and_b32 s60, s58, s60
	v_add_lshl_u32 v23, v6, v4, 2
	v_cndmask_b32_e64 v23, v10, v23, s60
	buffer_load_dword v21, v23, s[20:23], 0 offen
	s_mul_i32 s58, 16, s2
	v_sub_nc_u32_e64 v24, v4, s58
	v_lshlrev_b32_e32 v24, 2, v24
	v_add_lshl_u32 v23, v7, v4, 2
	v_cndmask_b32_e64 v23, v10, v23, s60
	v_add_co_u32 v8, vcc_lo, v4, 8
	v_cmp_lt_u32_e64 s58, v8, s24
	v_cmp_lt_u32_e64 s60, v5, s25
	s_and_b32 s60, s58, s60
	v_add_lshl_u32 v26, v6, v8, 2
	v_cndmask_b32_e64 v26, v10, v26, s60
	buffer_load_dword v25, v26, s[20:23], 0 offen
	s_mul_i32 s58, 16, s2
	v_sub_nc_u32_e64 v27, v8, s58
	v_lshlrev_b32_e32 v27, 2, v27
	v_add_lshl_u32 v26, v7, v8, 2
	v_cndmask_b32_e64 v26, v10, v26, s60
	v_mul_f32_e32 v0, s36, v0
	v_mul_f32_e32 v1, s36, v1
	v_mul_f32_e32 v2, s36, v2
	v_mul_f32_e32 v3, s36, v3
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mul_f32_e32 v0, v13, v0
	v_fmac_f32_e64 v0, v11, s37
	v_add_f32_e32 v8, v12, v0
	s_swappc_b64 s[28:29], s[12:13]
	v_mov_b32_e32 v0, v8
	buffer_store_dword v0, v14, s[16:19], 0 offen
	v_mul_f32_e32 v1, v18, v1
	v_fmac_f32_e64 v1, v16, s37
	v_add_f32_e32 v8, v17, v1
	s_swappc_b64 s[28:29], s[12:13]
	v_mov_b32_e32 v1, v8
	buffer_store_dword v1, v19, s[16:19], 0 offen
	v_mul_f32_e32 v2, v13, v2
	v_fmac_f32_e64 v2, v21, s37
	v_add_f32_e32 v8, v12, v2
	s_swappc_b64 s[28:29], s[12:13]
	v_mov_b32_e32 v2, v8
	buffer_store_dword v2, v23, s[16:19], 0 offen
	v_mul_f32_e32 v3, v18, v3
	v_fmac_f32_e64 v3, v25, s37
	v_add_f32_e32 v8, v17, v3
	s_swappc_b64 s[28:29], s[12:13]
	v_mov_b32_e32 v3, v8
	buffer_store_dword v3, v26, s[16:19], 0 offen
	s_branch label_GW_End_2

0000000000008bcc <label_KernelEnd>:
	s_endpgm
```
