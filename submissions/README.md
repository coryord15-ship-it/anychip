# Public results format (Phase 10)

Versioned JSON schema: [`schema.json`](schema.json). Schema id
`anychip.submission.v1`.

A submission bundle carries:

- `environment` — device identity, driver / ROCm / clang, OS, stack pin
  from `upstream.lock.json`, tool version and commit, sclk stamp
- `environment_hash` — SHA-256 of the canonical environment object
- `boundary` — the same stamp fields plus the measurement date
- `records` — result records (kernel microbench and workload numbers
  stay in separate records; they are never mixed)
- `samples` — Phase 9 unit samples with `serial_hash` only
- `result_hash` — SHA-256 of records + boundary + samples + sku_id
- `signature` — Ed25519 over `{schema, environment_hash, result_hash,
  public_key_id}`

```bash
anychip keygen --out ~/.anychip/ed25519.json
anychip export --sign --device gfx1201 --sku rx-9070-xt \
  --samples tests/fixtures/unit_variation/samples-three.json \
  --sclk 2516 --out /tmp/bundle.json
anychip verify /tmp/bundle.json
anychip import /tmp/bundle.json --out imported/last-import.json
anychip report gfx1201
```

`--private` keeps the run fully local and redacts serials, hostnames,
and usernames from every record. Nothing is uploaded.

Community samples stay unsigned until the submitter signs the bundle.
Raw serial keys are rejected. Fixture files are labelled **FIXTURE DATA**.
BLOCKED is not a status. Nothing is posted upstream.
