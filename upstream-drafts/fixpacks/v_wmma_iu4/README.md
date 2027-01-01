# DRAFT - NOT POSTED

**Finding:** `v_wmma_iu4` — INT4 WMMA iu4 library-unexposed on gfx1201
**Type:** `exposure_gap`
**Status:** draft only. Cory's explicit go is required before any use.

This pack is suggested software for the finding. It stays in this
repository as a draft. Nothing here opens an upstream issue or pull
request.

## Upstream process (owner rule)

1. Search existing issues and PRs first. If a thread already covers the
   finding, reply there with the measurements instead of opening a duplicate.
2. Nothing posts without Cory's approval.
3. If upstream does not move in 7 days (maintainer response, label, linked
   fix, or closure), the finding goes to our own page.
4. Duplicate-search record for this pack: status `placeholder`
   (ledger id `none`). See `duplicate-search.json`.

## Before / after numbers

Before numbers are copied from repo evidence with boundary fields.
After numbers are `not yet measured` unless a repo record already measured
that exact path. Invented figures are refused.

```json
{
  "correctness_record": "exact on constant-fill checks, signed and unsigned arms (WHY-PHASE-LOG, added item INT4)",
  "library_exposure": null,
  "library_path": {
    "boundary": {
      "accumulator": "fp32 (fp16 carrier)",
      "clang": null,
      "date": "2026-12-12",
      "device": "gfx1201 (RX 9070 XT)",
      "driver": "in-tree amdgpu",
      "job_id": "20261212-181818-discovery-9070-emulated (job05 rerun)",
      "layout": "TT",
      "rocm": "7.2.4",
      "shape": "2048^3",
      "source_record": "chips/amd/gfx1201/profile.json",
      "upstream_lock": "upstream.lock.json (ROCm 7.2.4, /opt/rocm-7.2.4)"
    },
    "evidence": [
      "chips/amd/gfx1201/profile.json"
    ],
    "kind": "library_gemm",
    "label": "emulated INT4 library/grid path",
    "status": "emulated",
    "unit": "TOPS",
    "value": 36.295
  },
  "raw_builtin": {
    "boundary": {
      "accumulator": "int32",
      "clang": "22.0.0git roc-7.2.4",
      "clock": "WHY figure UNSTAMPED; settlement figures stamped sclk median 2,516 MHz, perflevel pinned high",
      "date": "2027-01-01",
      "device": "gfx1201 (RX 9070 XT)",
      "driver": "in-tree amdgpu (kernel 7.0.0-56-generic)",
      "job_id": "WHY: 20270101-105949/110002/110011-why-int4-main; settlement: 20270101-125937-settle-rig, 20270101-130054-settle-clock",
      "layout": "wave32",
      "rocm": "7.2.4",
      "shape": "16x16x32 WMMA tile (register-resident issue-rate bound)",
      "source_record": "chips/amd/gfx1201/profile.json",
      "upstream_lock": "upstream.lock.json (ROCm 7.2.4, /opt/rocm-7.2.4)"
    },
    "builtin": "__builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12",
    "evidence": [
      "chips/amd/gfx1201/profile.json"
    ],
    "instruction": "v_wmma_i32_16x16x32_iu4",
    "kind": "kernel_microbench",
    "label": "rig-measured FB1 issue-rate bound",
    "measurement_class": "rig-measured",
    "sclk_stamp": 2535,
    "unit": "TOPS",
    "value": 482.5
  }
}
```

After:

- `wrapper_gemm`: not yet measured
- `wrapper_microbench`: not yet measured
- `note`: This pack's wrapper has not been run on the GPU. The 482.5 TOPS figure is the existing FB1 builtin probe, not a measurement of this wrapper. Live run is the owner/Joe step.

## Regression plan (sentinel set)

Source: `campaigns/SENTINEL-SET.md`. Re-run: S2, S9.
Re-run the listed sentinels on the same stack after applying the draft locally. A moved sentinel marks dependent verdicts STALE. Results append; they do not overwrite.
Sentinel GPU legs are the owner/Joe step. CI runs CPU fixture tests only.

## Repro

See `repro.sh`. CPU fixture tests run without a GPU. A live GPU compile
and run is the owner/Joe step.


## Patch

`kernel/int4_wmma_gfx1201.hip` is a minimal wrapper around
`__builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12`. Correctness uses the
WHY-phase constant-fill arms. `cpu_reference.py` and `cpu_reference.cpp`
are the CPU answer key.

Target repo format: a HIP kernel a library or rocWMMA instantiation
could wrap. This draft does not modify an upstream tree.

