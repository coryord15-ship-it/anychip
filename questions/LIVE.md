# Phase 12 question battery — live commands

CI has no GPU. These commands are the owner step for Cory / Joe.
Dry-run and fixture expansion invent no measurements. Every row
stays UNVERIFIED until a live run.

The committed catalog files (`FORMAT-ROSTER.md`, `GRID-RULES.md`,
`QUEUE.md`, `ideas.json`, `fp8run-*.md`) were absent when this
landed. Drop them in the repo root, `campaigns/ideas-catalog/`,
`questions/`, or `questions/catalog/` and re-run. The old
`campaigns/fp8-2000/` path still loads. `ideas.json` is the
canonical ideas source; `fp8-2000-ideas.md` is still read if
present. `fp8run-*.md` files stay FP8 measurement records.
Stats stay FIXTURE DATA until GRID-RULES.md has 2,000
per-id tag lines. Type-specific ideas are listed for review.

## Catalog and expander

```bash
anychip questions stats
anychip questions stats --format fp16
anychip questions list --format fp16 --limit 20
anychip questions expand --format fp16 --out /tmp/q-fp16
anychip questions expand --out /tmp/q-all
python3 -m questions stats --json
```

## Scheduler dry-run (question axis)

```bash
python3 battery_scheduler.py --dry-run --catalog questions --plan-only --out /tmp/q-plan
python3 battery_scheduler.py --dry-run --catalog questions --plan-only --device gpu0 --fixtures tests/fixtures/inventory/owner-rig.json --out /tmp/q-gpu0
python3 battery_scheduler.py --dry-run --catalog questions --plan-only --class gpu --fixtures tests/fixtures/inventory/owner-rig.json --out /tmp/q-gpu
python3 battery_scheduler.py --dry-run --catalog questions --plan-only --system --fixtures tests/fixtures/inventory/owner-rig.json --out /tmp/q-system
python3 battery_scheduler.py --dry-run --catalog planned --plan-only --out /tmp/gemm-plan
```

## Report cards

```bash
anychip report gfx1201 --format both --out /tmp/cards
anychip report --system --inventory-fixtures tests/fixtures/inventory/owner-rig.json --out /tmp/system-cards
anychip inventory --cards --fixtures tests/fixtures/inventory/owner-rig.json --out /tmp/inv-cards
```

Live question runs on the RX 9070 XT / gfx1201 stay the owner
step. Nothing is posted upstream.
