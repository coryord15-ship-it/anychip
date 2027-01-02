#!/bin/bash
PROXY="${HTTPS_PROXY%:*}:3130"
LOG=~/workspace/contribution-scout-20261227/queue-watch.log
for i in $(seq 1 240); do
  TS=$(date +%H:%M:%S)
  S=$(curl -s -x "$PROXY" --max-time 20 http://<tailscale-ip>:8799/status 2>/dev/null)
  CJ=$(echo "$S" | python3 -c "import sys,json; d=json.load(sys.stdin); print(d.get('current_job'), len(d.get('queue',[])))" 2>/dev/null || echo "ERR")
  echo "[$TS] current=$CJ" >> "$LOG"
  sleep 60
done
