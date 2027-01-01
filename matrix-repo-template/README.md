# AnyChip public chip matrix

Public, signed results for any chip: CPU, GPU, SoC, or NPU, any
vendor, including Apple Metal (no AnyChip baseline yet).

This starter lives in the AnyChip tree under `matrix-repo-template/`.
The owner creates the separate public GitHub repository and copies
these files there. See [SETUP.md](SETUP.md).

## Matrix

One row per chip. One column per feature or format. Each cell is:

| Cell | Meaning |
|---|---|
| **NATIVE** | Measured number + link to the signed record |
| **EMULATED** | Link to emulation code / fix pack |
| **WALL** | The function is not available on this chip / stack |

`build_matrix.py` renders Markdown (`site/index.md`) and static HTML
(`site/index.html`) for GitHub Pages from accepted submissions.

**Rig-measured** microbench numbers are labelled `rig-measured`. They
are never presented as the chip ceiling. Kernel microbench columns
are never mixed with workload columns.

Until real signed submissions land, the matrix is built from fixture
submissions labelled **FIXTURE DATA**. Those numbers are not
measurements.

```bash
pip install -r requirements.txt
python build_matrix.py --fixtures --out site
```

## Submissions are data only

A submission is a signed JSON bundle (`anychip.submission.v1`):
records, boundary fields, environment hash, result hash, Ed25519
signature, and Phase 9 samples with serial hashes only.

Executable files are refused. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Owner rules

For any chip, a function it lacks natively gets emulation code
(probe, test, build, emulate), shared to the relevant upstream repos
via fix packs.

Upstream posting:

1. Search existing issues and PRs first and reply there.
2. Nothing posts without owner approval.
3. If upstream does not move in 7 days, the finding goes to our own
   page.

Nothing in this starter posts upstream.

## Security

- Workflows run on `pull_request`, never `pull_request_target`
- GitHub-hosted runners only — never self-hosted runners on a public
  repo
- Validation permissions: `contents: read`
- Third-party actions pinned to full commit SHAs
- CodeQL, Dependabot (pip + github-actions), secret scanning, and
  private vulnerability reporting: see [SETUP.md](SETUP.md) and
  [SECURITY.md](SECURITY.md)

CODEOWNERS: `coryord15-ship-it`.
