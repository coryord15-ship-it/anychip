#!/bin/bash
# Watcher for the issue2-stock-bench lane.
# Exits 0 printing CLEAR when the Windows Joe Link agent has been
# continuously idle (no current job, empty queue) for IDLE_NEED seconds.
# Handles a possible hard hang: agent unreachable -> keep waiting;
# when it responds again, restart the idle window (baseline re-check
# is done by the caller before firing).
PROXY="${HTTPS_PROXY%:*}:3130"
URL="http://<tailscale-ip>:8799/status"
IDLE_NEED=1200          # 20 min sustained idle
POLL=120                # poll every 2 min
MAX_WAIT=$((20*3600))   # give up after 20 h -> exit 2
LOG=~/workspace/contribution-scout-20261227/wait_for_idle.log

start=$(date +%s)
idle_since=""
unreach_since=""
echo "[$(date '+%F %T')] watcher start" >> "$LOG"

while true; do
  now=$(date +%s)
  elapsed=$((now-start))
  if [ "$elapsed" -ge "$MAX_WAIT" ]; then
    echo "STILL_BLOCKED after ${elapsed}s"
    echo "[$(date '+%F %T')] STILL_BLOCKED" >> "$LOG"
    exit 2
  fi
  resp=$(curl -s -x "$PROXY" --max-time 25 "$URL" 2>/dev/null)
  if [ -z "$resp" ]; then
    if [ -z "$unreach_since" ]; then
      unreach_since=$now
      echo "[$(date '+%F %T')] agent UNREACHABLE (possible hang) - waiting for recovery" >> "$LOG"
    fi
    idle_since=""
    sleep "$POLL"
    continue
  fi
  if [ -n "$unreach_since" ]; then
    echo "[$(date '+%F %T')] agent reachable again after $((now-unreach_since))s unreachable - idle window restarted" >> "$LOG"
    unreach_since=""
  fi
  cur=$(printf '%s' "$resp" | python3 -c 'import sys,json; d=json.load(sys.stdin); print(d.get("current_job") or "")' 2>/dev/null)
  qlen=$(printf '%s' "$resp" | python3 -c 'import sys,json; d=json.load(sys.stdin); print(len(d.get("queue") or []))' 2>/dev/null)
  if [ -z "$cur" ] && [ "$qlen" = "0" ]; then
    if [ -z "$idle_since" ]; then
      idle_since=$now
      echo "[$(date '+%F %T')] agent idle - window start" >> "$LOG"
    fi
    idle_for=$((now-idle_since))
    echo "[$(date '+%F %T')] idle for ${idle_for}s / ${IDLE_NEED}s needed"
    if [ "$idle_for" -ge "$IDLE_NEED" ]; then
      echo "CLEAR idle_for=${idle_for}s"
      echo "[$(date '+%F %T')] CLEAR" >> "$LOG"
      exit 0
    fi
  else
    if [ -n "$idle_since" ]; then
      echo "[$(date '+%F %T')] busy again: current_job=$cur queue=$qlen - window reset" >> "$LOG"
    fi
    idle_since=""
    echo "[$(date '+%F %T')] busy: current_job=$cur queue=$qlen"
  fi
  sleep "$POLL"
done
