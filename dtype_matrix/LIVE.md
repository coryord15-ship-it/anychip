# Phase 13 dtype-matrix — live commands

CI has no GPU. These commands are the owner step for Cory / Joe.
Dry-run and fixture harnesses invent no measurements. Every row
stays UNVERIFIED until a live run. BLOCKED is not a status.

A missing native function gets an emulation path plus a DRAFT
fix-pack stub. A feature the ISA does not have is a recorded wall.

## Catalog, filter, scheduler

```bash
anychip dtype-matrix list
anychip dtype-matrix stats
anychip dtype-matrix stats --json
python3 -m dtype_matrix stats
python3 battery_scheduler.py --dry-run --catalog dtype-matrix --plan-only --out /tmp/dtype-plan
python3 battery_scheduler.py --dry-run --catalog dtype-matrix --out /tmp/dtype-dry --seed 1
python3 battery_scheduler.py --resume --out /tmp/dtype-dry
```

## CPU fixture harness (CI path)

```bash
python3 -m dtype_matrix harness --family all --device gfx1201
python3 -m dtype_matrix harness --family packed_simd_math --format fp16 --device gfx1201
python3 -m dtype_matrix model
```

Fixture files under `tests/fixtures/dtype_matrix/` are labelled
FIXTURE DATA.

## RX 9070 XT (gfx1201)

Identify the card, then run one family or all:

```bash
anychip detect --adapter rocm
python3 -m dtype_matrix live --family packed_simd_math --device gfx1201 --out probes/records
python3 -m dtype_matrix live --family wave_wmma_swmmac --device gfx1201 --out probes/records
python3 -m dtype_matrix live --family denormal_ftz --device gfx1201 --out probes/records
python3 -m dtype_matrix live --family scale_factor_storage --device gfx1201 --out probes/records
python3 -m dtype_matrix live --family asymmetric_zero_point --device gfx1201 --out probes/records
python3 -m dtype_matrix live --family conversion_throughput --device gfx1201 --out probes/records
python3 -m dtype_matrix live --family lds_bank_conflicts --device gfx1201 --out probes/records
python3 -m dtype_matrix live --family grouped_gemm_moe --device gfx1201 --out probes/records
python3 -m dtype_matrix live --family launch_overhead_decode --device gfx1201 --out probes/records
python3 -m dtype_matrix live --family reduction_order --device gfx1201 --out probes/records
python3 -m dtype_matrix live --family atomic_throughput --device gfx1201 --out probes/records
python3 -m dtype_matrix live --family shuffle_dpp_reductions --device gfx1201 --out probes/records
python3 -m dtype_matrix live --family cache_hints --device gfx1201 --out probes/records
python3 -m dtype_matrix live --family kv_cache_dtype --device gfx1201 --out probes/records
python3 -m dtype_matrix live --family rounding_mode_matrix --device gfx1201 --out probes/records
python3 -m dtype_matrix live --family signed_unsigned_dot --device gfx1201 --out probes/records
python3 -m dtype_matrix live --family perf_per_watt --device gfx1201 --out probes/records
python3 -m dtype_matrix live --family h2d_transfer_rate --device gfx1201 --out probes/records
python3 -m dtype_matrix live --family fma_contraction --device gfx1201 --out probes/records
python3 -m dtype_matrix live --family sparsity_2_4_metadata --device gfx1201 --out probes/records
python3 -m dtype_matrix live --family output_dtype_matrix --device gfx1201 --out probes/records
python3 -m dtype_matrix live --family quantized_embedding_gather --device gfx1201 --out probes/records
python3 -m dtype_matrix live --family format_switch_cost --device gfx1201 --out probes/records
python3 -m dtype_matrix live --family batch_invariance --device gfx1201 --out probes/records
python3 -m dtype_matrix live --family data_dependent_timing --device gfx1201 --out probes/records
python3 -m dtype_matrix live --family all --device gfx1201 --out probes/records
```

Compile sketch for a packed / WMMA family (owner box):

```bash
hipcc --offload-arch=gfx1201 dtype_matrix/live/family_probe.hip -o /tmp/dtype_probe
HIP_VISIBLE_DEVICES=0 /tmp/dtype_probe --family packed_simd_math --format fp16
HIP_VISIBLE_DEVICES=0 /tmp/dtype_probe --family wave_wmma_swmmac --wave 32
HIP_VISIBLE_DEVICES=0 /tmp/dtype_probe --family wave_wmma_swmmac --wave 64
```

KV-cache: run K and V as separate launches (`--kv k` then `--kv v`).

## RX 5700 XT (gfx1010)

RDNA1 has wave32/wave64, packed FP16 math, DPP, LDS, and cache
hints. It has no WMMA, no SWMMAC, no native FP8, and no 2:4
structured-sparsity metadata path.

```bash
python3 -m dtype_matrix live --family packed_simd_math --device gfx1010 --out probes/records
python3 -m dtype_matrix live --family denormal_ftz --device gfx1010 --out probes/records
python3 -m dtype_matrix live --family conversion_throughput --device gfx1010 --out probes/records
python3 -m dtype_matrix live --family lds_bank_conflicts --device gfx1010 --out probes/records
python3 -m dtype_matrix live --family shuffle_dpp_reductions --device gfx1010 --out probes/records
python3 -m dtype_matrix live --family cache_hints --device gfx1010 --out probes/records
python3 -m dtype_matrix live --family atomic_throughput --device gfx1010 --out probes/records
python3 -m dtype_matrix live --family h2d_transfer_rate --device gfx1010 --out probes/records
python3 -m dtype_matrix live --family all --device gfx1010 --out probes/records
hipcc --offload-arch=gfx1010 dtype_matrix/live/family_probe.hip -o /tmp/dtype_probe_1010
```

ISA walls on gfx1010 (recorded, not skipped):

- `wave_wmma_swmmac`: ISA has no WMMA and no SWMMAC
- `sparsity_2_4_metadata`: ISA has no 2:4 metadata path

Missing native functions on gfx1010 (emulation + fix-pack stub):

- FP8 / exotic packed SIMD dtypes
- WMMA bring-up emulation stub (ISA wall still recorded)

## Strix Halo

The bandwidth-capped roofline model is in `dtype_matrix/strix_halo.py`.
Live data stays UNVERIFIED until the box exists.

```bash
python3 -m dtype_matrix model
anychip dtype-matrix model
```

## After the live run

```bash
anychip report gfx1201 --format both --out reports
anychip report gfx1010 --format both --out reports
anychip report --system --inventory-fixtures tests/fixtures/inventory/owner-rig.json --out /tmp/system-cards
```

Nothing is posted upstream.
