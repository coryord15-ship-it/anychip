#!/bin/bash
# Poll the issue2-stock-bench job until it reaches a terminal state.
PROXY="${HTTPS_PROXY%:*}:3130"
JOB="20261228-034300-issue2-bench-diag2"
URL="http://<tailscale-ip>:8799/jobs/$JOB"
for i in $(seq 1 30); do
  resp=$(curl -s -x "$PROXY" --max-time 30 "$URL" 2>/dev/null)
  state=$(printf '%s' "$resp" | python3 -c 'import sys,json; print(json.load(sys.stdin).get("state",""))' 2>/dev/null)
  prog=$(printf '%s' "$resp" | python3 -c 'import sys,json; d=json.load(sys.stdin); t=d.get("output_tail") or ""; ls=[l for l in t.splitlines() if "PROGRESS" in l]; print(ls[-1] if ls else "")' 2>/dev/null)
  echo "[$(date '+%T')] state=$state $prog"
  if [ "$state" = "done" ] || [ "$state" = "failed" ] || [ "$state" = "killed" ]; then
    echo "TERMINAL $state"
    exit 0
  fi
  sleep 180
done
echo "POLL_TIMEOUT"
exit 2
