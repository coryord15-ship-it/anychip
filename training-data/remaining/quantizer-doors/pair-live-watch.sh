#!/bin/bash
# Exits the moment the door3-pair job is the agent's current job (or appears
# in watch-data), printing the PC status picture at that moment.
PROXY="${HTTPS_PROXY%:*}:3130"
BASE="http://<tailscale-ip>:8799"
for i in $(seq 1 90); do
  st=$(curl -s -m 15 -x "$PROXY" "$BASE/status")
  cur=$(echo "$st" | python3 -c "import json,sys; print(json.load(sys.stdin).get('current_job') or '')" 2>/dev/null)
  if echo "$cur" | grep -q 'door3-pair'; then
    echo "PAIR LIVE at $(date)"
    echo "$st"
    sleep 45
    echo "--- +45s ---"
    curl -s -m 15 -x "$PROXY" "$BASE/status"
    echo
    curl -s -m 15 -x "$PROXY" "$BASE/jobs/$cur" | python3 -c "import json,sys; d=json.load(sys.stdin); print(d.get('output_tail','')[-900:])"
    exit 0
  fi
  sleep 60
done
echo "watch timed out after 90 min; pair not live yet"
curl -s -m 15 -x "$PROXY" "$BASE/status"
