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
