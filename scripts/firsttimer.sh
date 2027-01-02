#!/usr/bin/env bash
# Human-launched AnyChip first-timer run.
# The owner runs this once. An assistant can then read the results
# without executing the cloned tree.
set -euo pipefail

SCRIPT_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
LIB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/firsttimer_lib.py"
REPO_URL="https://github.com/coryord15-ship-it/anychip.git"

die() {
  echo "firsttimer: $*" >&2
  exit 1
}

in_anychip_clone() {
  local root="$1"
  [[ -f "$root/anychip_cli.py" && -f "$root/scripts/firsttimer.sh" ]] || return 1
  git -C "$root" rev-parse --is-inside-work-tree >/dev/null 2>&1
}

# If this script is not inside an AnyChip clone, clone first and re-exec.
SCRIPT_ROOT="$(cd "$(dirname "$SCRIPT_PATH")/.." && pwd)"
if ! in_anychip_clone "$SCRIPT_ROOT"; then
  CLONE_DIR="$(pwd)/anychip"
  if [[ -e "$CLONE_DIR" ]]; then
    die "not inside an AnyChip clone, and $CLONE_DIR already exists"
  fi
  echo "firsttimer: cloning $REPO_URL"
  git clone "$REPO_URL" "$CLONE_DIR"
  exec bash "$CLONE_DIR/scripts/firsttimer.sh" "$@"
fi

REPO="$SCRIPT_ROOT"
cd "$REPO"

if [[ ! -f "$LIB" ]]; then
  die "missing $LIB"
fi

PARSED="$(python3 "$LIB" parse -- "$@")" || exit $?
if [[ "$PARSED" != SHA=* ]]; then
  printf '%s\n' "$PARSED"
  exit 0
fi
SHA=""
DEVICE=""
NO_LIVE=0
OUT=""
while IFS= read -r line; do
  case "$line" in
    SHA=*) SHA="${line#SHA=}" ;;
    DEVICE=*) DEVICE="${line#DEVICE=}" ;;
    NO_LIVE=*) NO_LIVE="${line#NO_LIVE=}" ;;
    OUT=*) OUT="${line#OUT=}" ;;
  esac
done <<< "$PARSED"

STARTED="$(python3 -c 'import sys; sys.path.insert(0, "scripts"); from firsttimer_lib import utc_now; print(utc_now())')"

if [[ -z "$OUT" ]]; then
  STAMP="$(python3 -c 'import sys; sys.path.insert(0, "scripts"); from firsttimer_lib import utc_stamp; print(utc_stamp())')"
  OUT="results/first-timer/$STAMP"
fi

# Keep results inside the clone.
OUT_ABS="$(python3 -c 'import os, sys; print(os.path.abspath(sys.argv[1]))' "$OUT")"
REPO_ABS="$(python3 -c 'import os; print(os.path.abspath("."))')"
case "$OUT_ABS" in
  "$REPO_ABS"|"$REPO_ABS"/*) ;;
  *) die "--out must stay inside the clone: $OUT" ;;
esac

mkdir -p "$OUT_ABS"
LOG="$OUT_ABS/log.txt"
STEPS_JSON="$OUT_ABS/steps.json"
: > "$LOG"
echo "[]" > "$STEPS_JSON"

FAILED=0
INSTALL_OK=0
CHIP_ID=""
CHIP_PATH=""

log() {
  printf '%s\n' "$*" | tee -a "$LOG"
}

record_step() {
  local name="$1" cmd="$2" exit_code="$3" seconds="$4" status="$5" note="$6"
  python3 -c '
import json, sys
path, name, cmd, exit_code, seconds, status, note = sys.argv[1:]
steps = json.loads(open(path, encoding="utf-8").read())
exit_value = None if exit_code == "" else int(exit_code)
seconds_value = None if seconds == "" else float(seconds)
steps.append({
    "name": name,
    "cmd": cmd,
    "exit": exit_value,
    "seconds": seconds_value,
    "status": status,
    "note": note,
})
open(path, "w", encoding="utf-8").write(json.dumps(steps, indent=2) + "\n")
' "$STEPS_JSON" "$name" "$cmd" "$exit_code" "$seconds" "$status" "$note"
  if [[ "$status" == "fail" ]]; then
    FAILED=1
  fi
}

tail_text() {
  local file="$1"
  python3 -c '
import sys
text = open(sys.argv[1], encoding="utf-8", errors="replace").read().splitlines()
print("\n".join(text[-40:]))
' "$file"
}

run_step() {
  local name="$1"
  shift
  local cmd_display="$*"
  local out_file="$OUT_ABS/${name}.out"
  local err_file="$OUT_ABS/${name}.err"
  local start end seconds rc
  log ""
  log "== $name =="
  log "command: $cmd_display"
  start="$(python3 -c 'import time; print(time.time())')"
  set +e
  "$@" >"$out_file" 2>"$err_file"
  rc=$?
  set -e
  end="$(python3 -c 'import time; print(time.time())')"
  seconds="$(python3 -c 'import sys; print(round(float(sys.argv[2]) - float(sys.argv[1]), 3))' "$start" "$end")"
  cat "$out_file" >> "$LOG"
  cat "$err_file" >> "$LOG"
  log "exit: $rc"
  log "seconds: $seconds"
  log "output tail:"
  tail_text "$out_file" | tee -a "$LOG"
  tail_text "$err_file" | tee -a "$LOG"
  if [[ "$rc" -eq 0 ]]; then
    record_step "$name" "$cmd_display" "$rc" "$seconds" "pass" ""
  else
    record_step "$name" "$cmd_display" "$rc" "$seconds" "fail" "step exited $rc"
  fi
  return 0
}

skip_step() {
  local name="$1" cmd="$2" note="$3"
  log ""
  log "== $name =="
  log "skipped: $note"
  record_step "$name" "$cmd" "" "" "skipped" "$note"
}

finish() {
  local finished
  finished="$(python3 -c 'import sys; sys.path.insert(0, "scripts"); from firsttimer_lib import utc_now; print(utc_now())')"
  set +e
  python3 "$LIB" write-summary \
    --out "$OUT_ABS" \
    --sha "${HEAD_SHA:-}" \
    --device "${DEVICE:-}" \
    --started "$STARTED" \
    --finished "$finished" \
    --steps "$STEPS_JSON"
  set -e
  log ""
  log "Results: $OUT_ABS"
  log "Share SUMMARY.md/summary.json with your assistant."
  if [[ "$FAILED" -ne 0 ]]; then
    exit 1
  fi
  exit 0
}

HEAD_SHA="$(git rev-parse HEAD)"
if [[ -z "$SHA" ]]; then
  SHA="$HEAD_SHA"
fi

# Resolve the requested commit when git knows it. A mismatch exits.
if RESOLVED="$(git rev-parse --verify "${SHA}^{commit}" 2>/dev/null)"; then
  SHA="$RESOLVED"
fi
if [[ "$HEAD_SHA" != "$SHA" ]]; then
  log "HEAD is $HEAD_SHA; requested SHA is $SHA"
  record_step "sha-check" "git rev-parse HEAD" "1" "0" "fail" \
    "HEAD $HEAD_SHA does not equal --sha $SHA"
  finish
fi
record_step "sha-check" "git rev-parse HEAD" "0" "0" "pass" "HEAD equals $SHA"
log "clone verified at $SHA"

run_step "venv" python3 -m venv .venv
if [[ ! -x "$REPO/.venv/bin/python" ]] || ! "$REPO/.venv/bin/python" -m pip --version >/dev/null 2>&1; then
  skip_step "pip-install" "python3 -m pip install -e .[dev]" \
    "virtual environment was not created, or pip is missing inside .venv"
  finish
fi

run_step "pip-install" "$REPO/.venv/bin/python" -m pip install -e ".[dev]"
if [[ -x "$REPO/.venv/bin/anychip" ]]; then
  INSTALL_OK=1
else
  INSTALL_OK=0
fi

ANYCHIP="$REPO/.venv/bin/anychip"
PYTEST_PY="$REPO/.venv/bin/python"

if [[ "$INSTALL_OK" -ne 1 ]]; then
  skip_step "deps-check" "anychip deps check" "package install did not finish"
  skip_step "version" "anychip --version" "package install did not finish"
  skip_step "inventory" "anychip inventory --json" "package install did not finish"
  skip_step "chip-init" "anychip chip init --device <id>" "package install did not finish"
  skip_step "questions-stats" "anychip questions stats" "package install did not finish"
  skip_step "pytest" "pytest -q" "package install did not finish"
else
  run_step "deps-check" "$ANYCHIP" deps check
  run_step "version" "$ANYCHIP" --version

  if [[ -z "$DEVICE" ]]; then
    run_step "inventory" "$ANYCHIP" inventory --json
    if DEVICE="$(python3 "$LIB" pick-device "$OUT_ABS/inventory.out" 2>/dev/null)"; then
      log "device: $DEVICE"
    else
      DEVICE=""
      log "could not read the first inventory device"
    fi
  else
    run_step "inventory" "$ANYCHIP" inventory --json --device "$DEVICE"
  fi

  if [[ -z "$DEVICE" ]]; then
    skip_step "chip-init" "anychip chip init --device <id>" \
      "no device id was available"
  else
    run_step "chip-init" "$ANYCHIP" chip init --device "$DEVICE" --json
    if FIELDS="$(python3 "$LIB" chip-fields "$OUT_ABS/chip-init.out" 2>/dev/null)"; then
      while IFS= read -r line; do
        case "$line" in
          CHIP_ID=*) CHIP_ID="${line#CHIP_ID=}" ;;
          CHIP_PATH=*) CHIP_PATH="${line#CHIP_PATH=}" ;;
        esac
      done <<< "$FIELDS"
    fi
  fi

  run_step "questions-stats" "$ANYCHIP" questions stats
  run_step "pytest" "$PYTEST_PY" -m pytest -q
fi

if [[ "$NO_LIVE" == "1" ]]; then
  skip_step "runbook-inventory" "anychip inventory --device <id>" \
    "--no-live skipped the RUNBOOK live sequence"
  skip_step "runbook-plan" "anychip plan --catalog planned --device <id>" \
    "--no-live skipped the RUNBOOK live sequence"
  skip_step "runbook-run-live" "anychip run --live --catalog planned --device <id>" \
    "--no-live skipped the RUNBOOK live sequence"
  skip_step "runbook-verify" "anychip validate <chip-path>" \
    "--no-live skipped the RUNBOOK live sequence"
  skip_step "runbook-report" "anychip report <chip-id>" \
    "--no-live skipped the RUNBOOK live sequence"
  skip_step "runbook-submit" "anychip submit" \
    "submit is optional and this script never posts, signs, or opens a pull request"
elif [[ "$INSTALL_OK" -ne 1 ]]; then
  skip_step "runbook-inventory" "anychip inventory --device <id>" "package install did not finish"
  skip_step "runbook-plan" "anychip plan --catalog planned --device <id>" "package install did not finish"
  skip_step "runbook-run-live" "anychip run --live --catalog planned --device <id>" "package install did not finish"
  skip_step "runbook-verify" "anychip validate <chip-path>" "package install did not finish"
  skip_step "runbook-report" "anychip report <chip-id>" "package install did not finish"
  skip_step "runbook-submit" "anychip submit" \
    "submit is optional and this script never posts, signs, or opens a pull request"
else
  if [[ -n "$DEVICE" ]]; then
    run_step "runbook-inventory" "$ANYCHIP" inventory --json --device "$DEVICE"
    run_step "runbook-plan" "$ANYCHIP" plan --catalog planned --json \
      --device "$DEVICE" --out "$OUT_ABS/plan"
    run_step "runbook-run-live" "$ANYCHIP" run --live --catalog planned \
      --device "$DEVICE" --out "$OUT_ABS/run-live"
  else
    skip_step "runbook-inventory" "anychip inventory --device <id>" "no device id was available"
    skip_step "runbook-plan" "anychip plan --catalog planned --device <id>" "no device id was available"
    skip_step "runbook-run-live" "anychip run --live --catalog planned --device <id>" "no device id was available"
  fi

  # RUNBOOK verify checks attribution and tops_v1 on the records.
  # CLI `anychip verify` takes a submission bundle path. This run does
  # not create a bundle, so the documented chip validator is the real
  # command that checks those fields.
  if [[ -n "$CHIP_PATH" ]]; then
    run_step "runbook-verify" "$ANYCHIP" validate "$CHIP_PATH"
  else
    skip_step "runbook-verify" "anychip validate <chip-path>" \
      "chip init did not return a chip folder; CLI anychip verify needs a bundle path"
  fi

  if [[ -n "$CHIP_ID" ]]; then
    run_step "runbook-report" "$ANYCHIP" report "$CHIP_ID"
  else
    skip_step "runbook-report" "anychip report <chip-id>" \
      "chip init did not return a chip-id"
  fi

  skip_step "runbook-submit" "anychip submit" \
    "submit is optional and this script never posts, signs, or opens a pull request"
fi

finish
