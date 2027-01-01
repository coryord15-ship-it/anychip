# AnyChip `--json` output schemas

Phase 14. Every `anychip` command, `battery_scheduler.py`, and the
probe CLIs accept `--json`. Agents that cannot speak MCP use this
surface. Dry-run is the default. Live execution needs `--live`.

These schemas describe the JSON printed to stdout. Human text stays
the default when `--json` is omitted, except `anychip plan|run|submit`,
which print JSON by default.

Signing keys are never included. `BLOCKED` is not a status. Fixture
files are labelled `FIXTURE DATA`. Kernel TF/TOPS stay separate from
tok/s.

## Envelope used by plan / run / submit / MCP tools

```json
{
  "ok": true,
  "tool": "plan",
  "dry_run": true,
  "driver": {
    "agent_name": "unspecified",
    "agent_version": "unspecified",
    "anychip_version": "0.1.0",
    "timestamp": "2027-01-01T00:00:00Z"
  },
  "result": {}
}
```

`agent_name` and `agent_version` are whatever the caller declares
(`--agent-name`, `--agent-version`, `ANYCHIP_AGENT_NAME`,
`ANYCHIP_AGENT_VERSION`, or MCP `clientInfo`).

On failure: `"ok": false`, `"error"`, `"code"`, plus `driver`.

## inventory

`anychip inventory --json`

Native inventory object: `devices`, `n_devices`, optional `plan`,
optional `fixture` / `label`. Same shape as before Phase 14.

## detect

`anychip detect --json` — adapter report (`adapters`, `devices`).

## plan

`anychip plan --json --catalog planned|questions|dtype-matrix|ai-boxes`

Envelope `tool=plan`. `result` contains `catalog`, `n_cells`, `plan`,
and axis summaries `questions`, `dtype_matrix`, `ai_boxes`.
Counts come from the expander / scheduler, not from estimates.

## run

`anychip run --json` defaults to dry-run catalog `fake`.
`--live` is required for live execution.
`--allow-destructive` also needs `--confirm-token` from `anychip confirm`.

## deps

`anychip deps check --json` — `schema` `anychip.deps.check.v1`.
Each entry reports `present`, `missing`, `wrong-version`, or
`needs-evidence`. `--fixture` loads labelled FIXTURE DATA.

`anychip deps install --dry-run --json` — gap-only plan. Dry-run is
the default. `--live` is required for a live flag. This tree does
not float pins or run sudo/network installs.

## compare

`anychip compare <chip-id> --json` — `schema` `anychip.compare.v1`.
Fields: `n_units`, `unit_ids`, `groups` (clock-normalized spread,
confidence interval, outliers, settings-explained vs unexplained
decomposition), `best_known` (label `correlation, n=<units>` or
`confirmed`), `controlled_ab`, `ab_experiments`. Every unit is kept.
Kernel TF/TOPS stay separate from tok/s. `--fixture` loads labelled
FIXTURE DATA and never writes it under `chips/`.

## report

`anychip report <device> --json` — report card object.
`anychip report --system --json` — system card object.

## verify

`anychip verify bundle.json --json` — Phase 10 verdict
(`ok`, hashes, `signature_ok`). MCP `verify` also reports
attribution and `tops_v1` counting_basis problems.

## submit / export

`anychip submit --json` / `anychip export --json`

Bundle fields: `environment_hash`, `result_hash`, `public_key_id`,
`signature` (public key + value). Never `private_key`.
`posted` is false.

## ids resolve

`anychip ids resolve --json` — lookup result with `provenance`
`looked-up`, `hits`, `never_auto_push`.

## fixpack

`anychip fixpack <id> --json` — `status` is `DRAFT - NOT POSTED`.

## battery_scheduler.py --json

- `--plan-only --json`: `schema` `anychip.battery.plan.v1`, `n_cells`, `plan`
- run `--json`: `schema` `anychip.battery.run.v1`, `summary`
- `--device/--system --json`: `schema` `anychip.battery.device-plan.v1`

## Probe CLIs

`python3 -m gpu_probes list --json`
`python3 -m platform_probes list --json`
`python3 cpu_probe.py --list-families --json`
`anychip questions stats --json`
`anychip dtype-matrix stats --json`
`anychip ai-boxes list --json`

Each prints the command's native object. See RUNBOOK.md for the
fixed detect → plan → run → verify → report → submit sequence.
