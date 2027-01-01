# Sample silicon report cards

Generated from in-repo claimed specs (`specs/`) and measured evidence
records (profiles, WHY-phase logs, power-state grades, wave-4 log,
`upstream.lock.json`).

```bash
anychip report gfx1201 --format both --out reports \
  --fixtures tests/fixtures/adapters/owner-roster.json
anychip report gfx1010 --format both --out reports \
  --fixtures tests/fixtures/adapters/owner-roster.json
anychip report 9900x3d --format both --out reports \
  --fixtures tests/fixtures/adapters/owner-roster.json
```

A missing measurement is UNVERIFIED. These files are snapshots of the
repo record; regenerate them after evidence changes.

Each verdict carries an Expiry column. A verdict is STALE when
`upstream.lock.json` differs from the stack it was measured on.

The Graphics / media section is fed from Phase 6 GPU probe records
(`probes/records/<sku>.json` after the owner's live run). A row with
no live field stays UNVERIFIED. Fixture files are not copied onto
these cards.

The Platform section is fed from Phase 8 records
(`probes/records/platform-<sku>.json` after the owner's live run).
A row with no live field stays UNVERIFIED. Compute rows gain a
Perf/W column; the value is filled only when both throughput and
power exist.

The Unit variation section is fed from Phase 9 sample records
(`samples/records/<sku>.json` after the owner's live run) and the
read-only enabled-unit census. A row with no live field stays
UNVERIFIED. The RX 9070 XT card records the owner expectation
"full Navi 48, 64 CUs"; that expectation is not a live measurement.

The 9900X3D card also carries a CPU probes / CCD comparison section.
Live 9900X3D probe numbers are filled only from
`chips/amd/cpu-package-0/records/cpu_package_0/cpu-probes-9900x3d.json` after the owner's `--live` run.
Until then those rows are UNVERIFIED.

The Exposure gaps section is fed from `anychip gaps`. JSON records:

```bash
anychip gaps gfx1201 --out reports
anychip gaps gfx1010 --out reports
anychip gaps 9900x3d --out reports
```
