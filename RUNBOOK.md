# AnyChip RUNBOOK

Fixed sequence for every AI driver (Claude, Grok, Gemini, Muse,
OpenAI, and others) and for a human at a shell. Results must not
depend on which agent drove the tools.

Standing rules: exact numbers only; never invent measurements;
fixture files are labelled **FIXTURE DATA**; **BLOCKED is not a
status**; kernel TF/TOPS stay separate from tok/s; nothing posts to
GitHub or upstream from these tools.

## Sequence

Do these steps in order. Do not skip verify. Do not submit unless
asked.

1. **detect** — `inventory` (per-chip, `--class`, or `--system`)
2. **plan** — scheduler dry-run for the chosen catalog
3. **run** — dry-run unless a human asked for live
4. **verify** — attribution + `tops_v1` counting_basis (+ bundle signature)
5. **report** — per-chip card and/or system cards
6. **submit** — optional; sign locally; write a bundle; do not post

MCP tools use the same names: `inventory`, `plan`, `run`, `verify`,
`report`, `submit`, plus `ids_resolve` and `fixpack` (DRAFT only).

## Safety (enforced in code)

- Dry-run is the default. Live needs `live=true` / `--live`.
- Hang / destructive tests and `--allow-destructive` need a one-time
  human-confirmation token from `anychip confirm` on the local
  terminal. The MCP server cannot mint that token.
- Signing keys stay on the PC. Tool output never includes
  `private_key`.
- Every record stamps `driver.agent_name`, `driver.agent_version`
  (as the caller declares them), `driver.anychip_version`, and
  `driver.timestamp`.

## Shell (--json)

```bash
pip install -e .

anychip inventory --json --fixtures tests/fixtures/inventory/owner-rig.json
anychip plan --catalog planned --json --out /tmp/anychip-plan \
  --agent-name shell --agent-version 1
anychip plan --catalog questions --json --out /tmp/anychip-q
anychip plan --catalog dtype-matrix --json --out /tmp/anychip-dm
anychip plan --catalog ai-boxes --json --out /tmp/anychip-ab
anychip run --catalog fake --json --out /tmp/anychip-run --stop-after 8
anychip report gfx1201 --json
anychip report --system --inventory-fixtures tests/fixtures/inventory/owner-rig.json --json
anychip ids resolve --offline --json --query pci_id=1002:13ff
anychip fixpack --list --json
```

Live (owner hardware only):

```bash
<venv-with-torch>/bin/python -m live_battery --live --catalog planned --device gpu0 --out /tmp/anychip-live
# stage-0 only:
anychip run --live --catalog planned --device gpu0 --quick --out /tmp/anychip-stage0
# destructive hang tests, after a human types the code from:
anychip confirm --action destructive
anychip platform-probes live --family error_recovery --allow-destructive \
  --confirm-token <code> --json
```

Optional submit (local key; nothing posted):

```bash
anychip keygen --out ~/.anychip/ed25519.json
anychip submit --sign --key ~/.anychip/ed25519.json \
  --records tests/fixtures/trust/records-fixture.json \
  --device gfx1201 --sku rx-9070-xt --fixture \
  --label "FIXTURE DATA - not a real measurement" \
  --out /tmp/bundle.json --json
anychip verify /tmp/bundle.json --json
```

JSON schemas: [`driver/JSON.md`](driver/JSON.md).

## MCP

```bash
pip install -e '.[mcp]'
anychip mcp
# or: python3 -m driver
# or: anychip-mcp
```

The server speaks MCP over stdio. If the official `mcp` package is
absent, a stdlib JSON-RPC stdio loop still serves the same tools so
CI can run offline.

Resources: `anychip://ROADMAP.md`, `anychip://RUNBOOK.md`.

Declare the agent in MCP `clientInfo` (`name`, `version`).

### Claude Desktop

`claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "anychip": {
      "command": "anychip-mcp",
      "args": [],
      "cwd": "/path/to/anychip"
    }
  }
}
```

### Claude Code

```bash
claude mcp add anychip -- anychip-mcp
```

Or in project `.mcp.json`:

```json
{
  "mcpServers": {
    "anychip": {
      "command": "python3",
      "args": ["-m", "driver"],
      "cwd": "/path/to/anychip"
    }
  }
}
```

### Cursor

`.cursor/mcp.json`:

```json
{
  "mcpServers": {
    "anychip": {
      "command": "anychip-mcp",
      "args": [],
      "cwd": "/path/to/anychip"
    }
  }
}
```

### Gemini CLI

`~/.gemini/settings.json`:

```json
{
  "mcpServers": {
    "anychip": {
      "command": "anychip-mcp",
      "args": [],
      "cwd": "/path/to/anychip"
    }
  }
}
```

### OpenAI Codex CLI

`~/.codex/config.toml`:

```toml
[mcp_servers.anychip]
command = "anychip-mcp"
args = []
cwd = "/path/to/anychip"
```

### Generic MCP client

stdio:

- command: `python3`
- args: `["-m", "driver"]`
- cwd: the AnyChip checkout
- env (optional): `ANYCHIP_AGENT_NAME`, `ANYCHIP_AGENT_VERSION`

Protocol: JSON-RPC, `initialize` → `tools/list` → `tools/call`.
Read `RUNBOOK.md` from resources before the first tool call.

## Catalogs

| Catalog | What it plans |
| --- | --- |
| `planned` | registry × probe families after the GEMM filter |
| `questions` | Phase 12 question axis |
| `dtype-matrix` | Phase 13 families × applicable dtypes |
| `ai-boxes` | Phase 11 families × boxes |
| `fake` | small CPU dry-run catalog |

Question, dtype-matrix, and AI-box rows stay **UNVERIFIED** until a
live run. Dry-run timings are simulated, not measurements.
