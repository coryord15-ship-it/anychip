# Contributing

Read [`LEARNING.md`](LEARNING.md) and [`chips/LAYOUT.json`](chips/LAYOUT.json)
first.

## Nobody pushes to main

Nobody pushes to `main`: humans or AI agents (Joe/Muse, Grok, Claude,
and others). Open a pull request.

## Outside contributors

Fork the repo, run `anychip inventory`, then
`anychip chip init --device <id-or-alias>` in the fork, and open a PR.

## Branches

- `data/<chip-id>/<topic>` for measurements
- `feat/` or `fix/` for code

## Data PRs

A data PR touches only `chips/<vendor>/<chip-id>/` plus generated
indexes (`findings-ledger.json`, `FINDINGS-LEDGER.md`).

Required record fields: sclk stamp from the device's own sensor,
device attribution (PCI/hwmon source), config, measurement_class,
tops_v1 counting_basis, source commit/log, and settings_id.

Superseded values are marked with a pointer, never silently edited.

Include an AI-driver disclosure line.

One topic per PR.

CI must pass, then owner approval and merge.

## PR guard

Every pull request runs the `pr-guard` check. It fails on hidden
prompt-injection text, secrets, dangerous new code, record edits
that skip supersede, and chip schema problems. The measurement
exceptions apply only under `campaigns/`, `records/`, or
`chips/**/records/`, and only for `.md`, `.json`, `.jsonl`,
`.csv`, and `.txt`. In those files, only the measurement phrases
on the short allowlist (the words system and prompt, written with
a space or a hyphen) warn when they appear alone. Greek delta
(U+0394) and the other listed math letters are allowed next to a
Latin identifier. Every other path stays strict, including
`README.md`, `docs/`, other JSON, and code files even inside those
folders. Every other instruction phrase still fails. Cyrillic
lookalikes, Unicode tag characters, and injection patterns still
fail. A passing PR can
still be `auto_merge_eligible: false` when it touches `.github/`,
the guard or its rules, MCP safety gates, CODEOWNERS, LICENSE, or
dependency pins. Those need Cory.

If the guard flags a false positive, say so on the PR and ask for
Cory's review. Do not weaken the rules in the same PR that needs
the exception.

Upstream findings stay `RECORDED - NOT POSTED` until the owner
approves, after a duplicate check.

Use [`.github/PULL_REQUEST_TEMPLATE/data.md`](.github/PULL_REQUEST_TEMPLATE/data.md).
