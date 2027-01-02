# Evidence

Everything in this folder is a primary record: the job scripts that
produced the published numbers, their raw outputs, and the working
packets behind the panel reviews. Files here were **moved, never
edited** — content is byte-identical to what was originally committed
at the repository root (git history follows each file).

- `jobs/` — one-off job scripts (`job-20261211-*.py`, the profile
  promotion jobs) and their recorded outputs (`*-output.txt`,
  `*-status.json`, `*-jobid.txt`, `storage-log.md`).
- `excerpts/` — the `hp2-*` help-packet extraction scripts and
  excerpts, the blind panel packet, and a draft live-test write-up.

**Paths inside these files reflect the original machine.** Job scripts
and logs contain absolute paths from the box that ran them (for example
`/home/hatch/...` and `/home/cory/...`). They are left exactly as
recorded — altering them would falsify the record. The supported tools
at the repository root contain no machine-specific paths.
