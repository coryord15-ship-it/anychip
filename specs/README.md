# Claimed silicon specs

Per-SKU **claimed** numbers for the AnyChip report card. A claimed
value is entered only when an official or reputable source states it.
If no such source was found, the field stays `null` and carries a
note. Derived peaks (for example `gemm_predict.py` card constants)
are not copied here.

Each non-null field has:

- `value` — the claimed number or string, exactly as sourced
- `unit` — when the value is numeric
- `sources` — one or more `{url, claims}` records
- `note` — optional clarification (sparse vs dense, "up to", sibling SKU)

Each null field has `value: null`, empty `sources`, and a `note`
saying why the claim was left blank.

## SKUs

| File | SKU | Device ids |
|---|---|---|
| `rx-9070-xt.json` | AMD Radeon RX 9070 XT | `gfx1201`, `rx-9070-xt`, `9070xt` |
| `rx-5700-xt.json` | AMD Radeon RX 5700 XT | `gfx1010`, `rx-5700-xt`, `5700xt` |
| `ryzen-9-9900x3d.json` | AMD Ryzen 9 9900X3D | `9900x3d`, `ryzen-9-9900x3d`, `cpu` |
| `strix-halo.json` | AMD Ryzen AI Max+ 395 (Strix Halo) | `strix-halo`, `gfx1151` |
| `dgx-spark.json` | NVIDIA DGX Spark (GB10) | `dgx-spark`, `gb10` |
| `apple-m4-max.json` | Apple M4 Max | `apple-m4-max`, `apple-silicon` |

`index.json` maps those ids onto the files.

## MATCH / BEATS / MISSES / UNVERIFIED

The report card grades each row with one of four marks. There is no
`BLOCKED` status. Missing claimed data, missing measured data, a
missing evidence record, mismatched units, or a measurement kind that
must not be compared with the claim (kernel microbenchmark vs
real-workload tok/s) all grade **UNVERIFIED**. A guess is never
substituted for a missing number.

**Relative numeric rows** (throughput, bandwidth, clocks, power):
tolerance is **5%** of the claimed value.

- **MATCH** — `|measured − claimed| / |claimed| ≤ 0.05`
- **BEATS** — `measured > claimed × 1.05`
- **MISSES** — `measured < claimed × 0.95`

A claimed "up to" boost clock or bandwidth uses the same 5% band.
Sustained clocks above the published ceiling by more than 5% grade
BEATS.

**Exact identity rows** (CU/core counts, cache sizes, codec yes/no,
library-exposure strings):

- **MATCH** — measured equals claimed
- **BEATS** — numeric measured is strictly greater than claimed
- **MISSES** — measured is present and not equal (and, for counts,
  not greater)

**Library-path GEMM vs claimed peak.** A grid-protocol library GEMM
is graded against the closest claimed peak for that format, and the
row is labeled as a library-path measurement, not a peak-seeking
microbenchmark. Those rows typically MISSES; that is the claim-vs-
delivery comparison, not a silicon-peak measurement.

**Substrate WMMA issue-rate** rows stay separate from library GEMM
rows and from real-workload tok/s rows. Packed-dot Gelem/s stays
separate from matrix TOPS. 2:4 sparse SWMMAC rows are labeled
`effective, 2:4 sparse` and graded against the matching sparse
claimed peak when that peak is published.

**Hold rule.** The pre-settlement WHY-phase dense f16 figure is not a
current value. Settled F16 dense rows are rig-measured and graded as
percent of the clock-scaled peak, not MISSES.

Power TBP/TDP is graded only against a comparable board-power or
package-power measurement. A GEMV-load watt reading is recorded and
left UNVERIFIED against TBP.
