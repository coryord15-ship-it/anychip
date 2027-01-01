# Signing choice

AnyChip Phase 10 signs result bundles with **Ed25519** through the
Python [`cryptography`](https://cryptography.io/) package.

## Why Ed25519 + cryptography

- Offline. `--private` must make zero network calls. Sigstore needs
  Fulcio and Rekor.
- No extra binary. minisign is a solid detached-signature tool, but
  CI and contributor machines would need the minisign executable.
  `cryptography` is a pip dependency.
- Comparable across machines. The signature covers the environment
  hash and the result hash. Two machines that measured the same
  records on the same stamped environment produce comparable hashes;
  a changed byte fails verification.
- The public bundle is JSON. Algorithm, public key, key id, and
  signature travel with the records.

## What is hashed

Environment hash inputs:

- device identity
- driver, ROCm, clang
- OS
- stack pin from `upstream.lock.json` (including the lockfile hash)
- tool version and git commit
- sclk stamp
- counting basis `tops_v1: instr/s x dense-equivalent MACs x 2`
  and the per-instruction MAC table (iu4 wmma 8192, iu8 wmma 4096,
  f16 wmma 4096, swmmac 16x16x32 8192 effective, swmmac iu4
  16x16x64 16384 effective)

Device attribution is checked before a stamp or signature: hwmon
path, PCI address, HIP/ROCm device index, and DRM card node must
name the same device. A mismatch records a wall `attribution mismatch`
and the record is not signed.

Result hash inputs:

- boundary fields
- records
- Phase 9 samples (`serial_hash` only)
- `sku_id`

The Ed25519 signature covers the canonical JSON of
`{schema, environment_hash, result_hash, public_key_id}`.

Canonical JSON uses sorted keys, no extra whitespace, and UTF-8.

## Keys

```bash
anychip keygen --out ~/.anychip/ed25519.json
```

The private key file is mode `0600`. The public key id is
`sha256:` plus the SHA-256 of the raw 32-byte public key.

Fixture tests may use a documented 32-byte seed. That seed is
**FIXTURE DATA**, not a submitter key.
