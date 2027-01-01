# DRAFT - NOT POSTED

**Finding:** `F-18669-fp16tt2048` — FP16 2048^3 TT/NN orientation cliff on gfx1201
**Type:** `bad_kernel_pick`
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
4. Duplicate-search record for this pack: status `from_ledger`
   (ledger id `F-18669-fp16tt2048`). See `duplicate-search.json`.

## Before / after numbers

Before numbers are copied from repo evidence with boundary fields.
After numbers are `not yet measured` unless a repo record already measured
that exact path. Invented figures are refused.

```json
{
  "nn_2048": {
    "evidence": [
      "findings-ledger.json"
    ],
    "kind": "library_gemm",
    "layout": "NN",
    "shape": "2048^3",
    "unit": "TFLOPS",
    "value": 110.64
  },
  "tt_2048": {
    "evidence": [
      "findings-ledger.json",
      "chips/amd/gfx1201/profile.json"
    ],
    "kind": "library_gemm",
    "layout": "TT",
    "shape": "2048^3",
    "unit": "TFLOPS",
    "value": 38.25
  }
}
```

After:

- `fixed_tt`: not yet measured
- `note`: No picker override has been run for this draft.

## Regression plan (sentinel set)

Source: `campaigns/SENTINEL-SET.md`. Re-run: S3, S5, S9.
Re-run the listed sentinels on the same stack after applying the draft locally. A moved sentinel marks dependent verdicts STALE. Results append; they do not overwrite.
Sentinel GPU legs are the owner/Joe step. CI runs CPU fixture tests only.

## Repro

See `repro.sh`. CPU fixture tests run without a GPU. A live GPU compile
and run is the owner/Joe step.


## Finding

FP16 2048^3 orientation cliff on gfx1201 (torch lane, settlement-measured Jan 1, 2027): TT 38.25 TF vs NN 110.64 TF (2.9x at the same shape) - the TT stock pick (35.99 TF, this repo's fp16 cell, Dec 12 grid protocol) sits ~3x under the same-shape NN rate. Full record: anychip-suite BATTERY-LOG.md, settlement session point 3 and settlement follow-up point 3.

Ledger status: RECORDED - NOT POSTED. This pack is a draft comment on
ROCm/rocm-libraries #18669. Nothing is posted.

