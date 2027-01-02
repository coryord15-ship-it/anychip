#!/bin/bash
# Lane A: the engine's own full planned catalog, live on gpu0 (9070 XT).
# Uses the repo's own CLI + live_battery, same shape as the firsttimer
# runbook but over the whole planned catalog instead of the runbook subset.
set -x
cd ~/anychip
OUT=~/anychip/full_grid/results/lane-a
mkdir -p "$OUT"
~/anychip/.venv/bin/anychip plan --catalog planned --json --device gpu0 --out "$OUT/plan"
~/torch211-venv/bin/python -m live_battery --preflight
~/torch211-venv/bin/python -m live_battery --live --catalog planned --device gpu0 --out "$OUT/run"
N=$(find "$OUT/run" -name '*.json' 2>/dev/null | wc -l)
echo "result files: $N"
echo "CELLS $N"
