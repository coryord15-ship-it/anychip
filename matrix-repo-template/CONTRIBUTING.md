# Contributing

Submissions are **data only**. Open a pull request that adds one or
more signed JSON bundles under `submissions/incoming/`.

## How to submit

1. Measure on your machine with AnyChip.
2. Sign the export:

```bash
anychip export --sign --device <device> --sku <sku_id> \
  --sclk <mhz> --out submissions/incoming/<sku_id>-<date>.json
anychip verify submissions/incoming/<sku_id>-<date>.json
```

3. Open a pull request. CI checks schema, signature, duplicates, and
   flags outliers versus other samples of the same SKU for human
   review. Outliers are not auto-rejected.

## Rules

- JSON bundles only. No scripts, notebooks, or binaries.
- Samples store `serial_hash` only. Never a raw serial, hostname, or
  username.
- Kernel microbench numbers stay in kernel columns and are labelled
  **rig-measured**. They are not the chip ceiling.
- Workload numbers stay in workload columns.
- A function the chip lacks natively is recorded as EMULATED (link to
  the emulation code / fix pack) or WALL. Emulation code is shared
  upstream only through the owner process: search existing issues/PRs
  first and reply there; nothing posts without owner approval; if
  upstream does not move in 7 days the finding goes to our own page.

Do not paste fixture numbers into a live submission.
