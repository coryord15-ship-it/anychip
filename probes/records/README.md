# Live GPU probe records

The owner's live run writes `rx-9070-xt.json` (and other SKUs) here:

```bash
anychip gpu-probes live --family all --device gfx1201 --out probes/records
```

These files are measurements only after that run. This directory does
not ship fabricated GPU numbers. Until a live record exists, the
report card Graphics / media rows stay UNVERIFIED.

Phase 8 platform records are `platform-<sku>.json`:

```bash
anychip platform-probes live --family all --device gfx1201 --out probes/records
```

Until those files exist, Platform rows stay UNVERIFIED.
