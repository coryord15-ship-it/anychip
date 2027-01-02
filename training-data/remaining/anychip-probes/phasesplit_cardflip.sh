#!/bin/bash
# Flip card 21 to done once the Joe Link agent is idle (it is busy with
# another workstream's MapLibre job). Retries for up to ~3 hours.
cd ~/workspace/anychip-probes
for i in $(seq 1 180); do
  PROXY="${HTTPS_PROXY%:*}:3130"
  IDLE=$(curl -s -x "$PROXY" --max-time 25 http://<tailscale-ip>:8799/status | python3 -c "
import json,sys
try:
    d=json.load(sys.stdin)
    print('yes' if not d.get('current_job') and not d.get('queue') else 'no')
except Exception:
    print('no')" 2>/dev/null)
  if [ "$IDLE" = "yes" ]; then
    python3 queue_card_generic.py "21." done "DONE Dec 26 - phase-split DEAD (switch 10.5-32 s; win window 18.1k tok > 16k ctx; no KV handoff). Routing wins: P placement when prompt > ~0.85x reply. 12k/512: 34.4 s (D) vs 19.7 s (P)."
    echo "FLIP_ATTEMPTED at try $i: $(date)"
    exit 0
  fi
  sleep 60
done
echo "FLIP_GAVE_UP after 180 tries: $(date)"
