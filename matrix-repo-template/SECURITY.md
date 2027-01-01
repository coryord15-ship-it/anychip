# Security

This repository accepts **JSON submission bundles only**. It never
runs submitter code.

## Reporting a vulnerability

Use GitHub private vulnerability reporting on this repository
(Settings → Code security → Private vulnerability reporting).
Do not open a public issue for a security report.

## What this repo will not do

- It will not run on self-hosted runners. Public-repo workflows use
  GitHub-hosted runners only (`ubuntu-latest`).
- Pull requests are validated with `pull_request`, never
  `pull_request_target`.
- Workflow `permissions` stay minimal (`contents: read` on validation).
- Third-party actions are pinned to full commit SHAs.

## Signing

Accepted records carry an Ed25519 signature over the environment hash
and the result hash. A tampered bundle fails verification.
