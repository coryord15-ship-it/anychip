# AnyChip public chip matrix

Starter contents for the separate public GitHub repository the owner
will create. This folder is a scaffold, not the live matrix repo.

The matrix has **one row per chip** (CPU, GPU, SoC, NPU, any vendor,
including Apple Metal with no baseline yet) and **one column per
feature/format**. Each cell is:

- **NATIVE** — measured number + link to the signed record
- **EMULATED** — link to the emulation code or fix pack
- **WALL** — documented wall

Empty cells are unmeasured. Apple Metal and the NPU placeholder start
with no baseline.

## Submissions are data only

Pull requests add JSON bundles under `submissions/`. Executable code
is rejected. Each bundle follows `anychip.submission.v1`: records,
boundary fields, Ed25519 signatures, and Phase 9 samples with
**serial hashes only**.

## Build the matrix

```bash
python3 build_matrix.py --include-fixtures --out docs
```

`--include-fixtures` reads `submissions/fixtures/`, which are labelled
**FIXTURE DATA** and are not real measurements. After the live repo
exists, accepted bundles live in `accepted/` and
`build_matrix.py --out docs` renders Markdown + static HTML for
GitHub Pages.

## Owner standing rules

For any chip, functions it lacks natively get emulation code (probe, test, build, emulate) shared to the relevant upstream repos via fix packs.

Upstream posting: search existing issues/PRs first and reply there.
Nothing posts without owner approval. If upstream does not move in
7 days, the finding goes to our own page.

## Security

- Submission CI runs on `pull_request`, never `pull_request_target`.
- GitHub-hosted runners only. Never attach self-hosted runners to this
  public repository.
- Workflow `permissions:` stay minimal (`contents: read` on submission
  checks).
- Third-party actions are pinned to full commit SHAs.

See `SETUP.md` for the repository settings the owner must click on
after creating the public repo.

## Signing

AnyChip signs with Ed25519 via Python `cryptography`. The signed
payload is the pair of SHA-256 hashes (`environment_hash`,
`result_hash`) over canonical JSON, so results from different machines
stay comparable and tamper-evident.
