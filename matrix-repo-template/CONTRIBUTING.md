# Contributing signed results

## Run AnyChip

```bash
git clone https://github.com/coryord15-ship-it/anychip.git
cd anychip
pip install -e .[dev]
anychip detect
anychip keygen --out ~/.config/anychip/signing-key.json
```

On unreleased silicon, add `--private` to every command. Private mode
is fully local.

## Export and verify

```bash
anychip export --sign --key ~/.config/anychip/signing-key.json \
  --device gfx1201 --out my-bundle.json
anychip verify my-bundle.json
```

The bundle is `anychip.submission.v1` JSON: records, boundary fields,
environment hash, result hash, Ed25519 signature, and Phase 9 samples
with serial hashes only.

## Submit

1. Fork the public chip-matrix repository.
2. Add **only** the JSON bundle under `submissions/<your-id>.json`.
3. Open a pull request. Do not add scripts, notebooks, or binaries.
4. Wait for schema validation, signature verification, duplicate
   detection, and outlier flagging.

Outliers versus other samples of the same SKU are flagged for human
review. They are not auto-rejected.

## Standing rules

For any chip, functions it lacks natively get emulation code (probe,
test, build, emulate) shared to the relevant upstream repos via fix
packs.

Search existing issues/PRs first and reply there. Nothing posts
without owner approval. If upstream does not move in 7 days, the
finding goes to our own page.
