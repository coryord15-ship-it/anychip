# FORMAT-ROSTER (FIXTURE DATA)

This roster is **FIXTURE DATA**. It is not the uncommitted
AnyChip suite FORMAT-ROSTER. The expander walks the committed
dtype registry (`dtype_registry.json`, 98 types) and uses this
file only as a labelled fallback class map.

When a real `FORMAT-ROSTER.md` is committed, the loader prefers
that file.

## Classes

| Class | Registry kinds | Notes |
| --- | --- | --- |
| home-fp8 | fp8_e4m3, fp8_e5m2 | Campaign home formats |
| fp8-split | fp8_e4m3_fnuz, fp8_e5m2_fnuz, fp8_e3m4, hif8 | Other 8-bit splits |
| ieee-float | fp16, bf16, fp32, tf32, fp64, fp80_x87, fp128, decimal* | Adapt FLOATSPEC |
| fp4-fp6 | fp4_e2m1, fp4_e1m2, fp6_e3m2, fp6_e2m3 | Low-bit floats |
| mx-nv | mxfp8, mxfp6, mxfp4, mxint8, nvfp4, nf4, bfp_block32 | Block-scaled |
| integer | int8, int4, int2, uint*, sat_int8, ... | No FP8 NaN/Inf |
| quant-method | gptq, awq, qtip, ... | Method-vs-method |
| accuracy-only | posit8, posit16, lns16 | Accuracy families only |
| non-gemm | power_state_hold, rotation_incoherence, methods, kivi, cross_processor_split, gf2_matrix | No GEMM cells |

Posits and LNS are accuracy-only. `power_state_hold` and
`rotation_incoherence` are not GEMM operands.
