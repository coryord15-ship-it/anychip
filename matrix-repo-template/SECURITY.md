# Security policy

## Reporting a vulnerability

Use GitHub private vulnerability reporting on this repository. Do not
open a public issue for a suspected vulnerability.

## Submission rules

- Submissions are JSON data only.
- CI runs on `pull_request`, never `pull_request_target`.
- GitHub-hosted runners only. Never attach self-hosted runners to this
  public repository.
- Workflows pin third-party actions to full commit SHAs.
- Signature verification uses Ed25519. Tampered bundles fail CI.

## Private / unreleased silicon

Vendors running AnyChip on unreleased silicon must use `--private`.
Private mode stays fully local, redacts device serials, hostnames, and
usernames, and must not upload results.
