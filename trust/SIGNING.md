# Signed results (Phase 10)

## Choice: Ed25519 via Python `cryptography`

AnyChip signs with **Ed25519** through the Python `cryptography`
package.

Why this standard:

- Private mode must work with **zero network**. Sigstore keyless
  signing talks to Fulcio and Rekor, so it cannot be the private-mode
  path.
- minisign is a separate binary. CI images and vendor laptops may not
  have it.
- `cryptography` is a standard, audited Python package already used
  across the ecosystem. Ed25519 is deterministic, compact, and
  JSON-native (hex public key, base64 signature).

The signed payload is canonical JSON of:

```json
{"schema": "anychip.submission.v1", "environment_hash": "sha256:…", "result_hash": "sha256:…"}
```

Canonical JSON uses sorted keys, compact separators, and UTF-8.
SHA-256 hashes cover:

- **environment**: device identity, driver / ROCm / clang, OS, stack
  pin from `upstream.lock.json`, AnyChip tool version and git commit
- **result**: records (including boundary fields) and Phase 9 samples
  with serial hashes only

Two machines stay comparable because the hashes are over the
measurement payload, not over host-specific encodings. Tampering with
a number, a boundary field, or the environment changes a hash and
fails `anychip verify`.

## Commands

```bash
anychip keygen --out /tmp/anychip-key.json
anychip export --sign --key /tmp/anychip-key.json --from-records records.json --out bundle.json
anychip verify bundle.json
anychip import bundle.json
anychip --private export --sign --key /tmp/anychip-key.json --from-records records.json --out bundle.json
```
