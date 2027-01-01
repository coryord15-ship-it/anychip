# AnyChip roadmap (this stack)

This file is the roadmap served to MCP clients on the Phase 14
branch. It describes the stacked pull requests that land on top of
`main`. It is not a measurement record.

Standing rules match [`RUNBOOK.md`](RUNBOOK.md) and [`AGENTS.md`](AGENTS.md):
exact numbers only, FIXTURE DATA labels, BLOCKED is not a status,
kernel TF/TOPS stay separate from tok/s, nothing posts upstream
without approval.

## Built on this stack

| Phase | Status | Notes |
| --- | --- | --- |
| Scheduler | Built | staged all-format battery, CPU dry-run |
| 1 adapters | Built | `anychip detect` |
| 2 report card | Built | claimed vs measured; UNVERIFIED when missing |
| 3 exposure gaps | Built | silicon / compiler / library |
| 4 fix packs | Built | DRAFT - NOT POSTED |
| 5 regression | Built | stack diffs, STALE verdicts |
| 6 GPU probes | Built | non-AI families |
| 7 CPU probes | Built | smoke on CI; live is the owner step |
| 8 platform probes | Built | destructive tests default off |
| 9 unit variation | Built | read-only census |
| 10 trust | Built | Ed25519 bundles, private mode |
| inventory | Built | per-chip / class / system |
| 12 questions | Built | every registry format |
| 13 dtype-matrix | Built | families × dtypes |
| 11 AI boxes | Built | Strix Halo, DGX Spark, Apple Silicon |
| 14 AI driver | This PR | MCP server, `--json` CLI, RUNBOOK |

## Phase 14 — drive AnyChip from any AI

**Build:** MCP stdio server (official Python `mcp` SDK optional),
typed tools (`inventory`, `plan`, `run`, `report`, `verify`,
`submit`, `ids_resolve`, `fixpack`), resources for this file and
`RUNBOOK.md`, `--json` on every command, safety gates in code.

**Done when:** fixture handler tests pass, a scripted dry-run session
works through MCP and through `--json`, the destructive-confirmation
gate is tested, CI stays green on Python 3.10 and 3.12.

Live measurements remain the owner step. Dry-run numbers are
simulated, not silicon results.
