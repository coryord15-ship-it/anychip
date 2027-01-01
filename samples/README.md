# Unit samples (Phase 9)

Schema for one physical card or chip of a SKU. Multi-sample mode
compares several units of the **same SKU**: clock, voltage, leakage
proxy (power at the observed clock and voltage, sensors permitting),
and throughput spread.

Machine-readable schema: [`schema.json`](schema.json).

## Identity fields

| Field | Rule |
|---|---|
| `sample_id` | Stable id for this unit in this repo or submission. |
| `serial_hash` | `sha256:` plus 64 lowercase hex digits. SHA-256 of the serial. **Never a raw serial.** |
| `sku_id` | `rx-9070-xt`, `rx-5700-xt`, `ryzen-9-9900x3d`, or a later SKU slug. |
| `board_vendor` | Board partner or OEM string as read, or null. |
| `bios_version` | GPU VBIOS, or host BIOS / firmware on a CPU sample. `vbios_version` is accepted on ingest and stored here. |
| `stack_pin` | ROCm, driver, clang, kernel, lockfile path at measurement time. |
| `origin` | `owner` or `community`. |

Raw serial keys (`serial`, `serial_number`, `unique_id`, `asic_serial`,
`board_serial`, and the camelCase forms) are rejected. Ingest hashes a
raw serial if a reader produced one, then drops the raw value before
the record is written.

## Measurements

- `clock_mhz` — observed clock. Clocks are never written.
- `voltage_mv` — observed voltage when a sensor exposes it.
- `leakage_proxy_w` — power in watts at that observed clock and
  voltage. This is a proxy, not a lab leakage measurement. If the
  sensor path is missing, the field stays null and a wall is recorded.
- `throughput` — `{value, unit, kind}`. Kinds are not mixed.

Statistics over a same-SKU set: **n, mean, sample stdev (n−1), min,
max, p50, p90, p99**. Percentiles use linear interpolation on the
sorted samples, rank `(p/100)*(n-1)`. Stdev is null when `n < 2`.
Missing values are omitted from that metric; they are never filled
with zero.

## Community samples (Phase 10 signing)

The schema accepts `origin: community` records. Unsigned community
samples still validate, and they stay off the default report card.
Phase 10 requires an Ed25519 signature (`anychip export --sign` /
`anychip verify`) before a community sample enters the signed census.
Public bundles carry serial hashes only. Nothing is posted upstream.

```json
"community": {
  "submitted": true,
  "signature": "<base64 ed25519 signature>",
  "signature_alg": "ed25519",
  "public_key_id": "sha256:<hex>",
  "signing_status": "signed"
}
```

## Live records

Owner live runs write `samples/records/<sku_id>.json` (gitignored).
Fixture files under `tests/fixtures/unit_variation/` are labelled
**FIXTURE DATA** and are not measurements.

## Owner standing rule

For any chip, a function it lacks natively gets an emulation path
(probe, test, build, emulate), packaged through the Phase 4 fix-pack
system for the relevant upstream repo. Nothing posts without owner
approval. For Phase 9: if a census or sensor path is missing on a
device, the run records a wall and uses a fallback reader when a
legitimate read-only alternative exists.
