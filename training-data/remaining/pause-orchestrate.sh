#!/bin/bash
PROXY="${HTTPS_PROXY%:*}:3130"
BASE="http://<tailscale-ip>:8799"
DEADLINE=$(( $(date +%s) + 3000 ))   # 50 min cap
JOBID=""
while [ $(date +%s) -lt $DEADLINE ]; do
  CUR=$(curl -s -x "$PROXY" --max-time 20 "$BASE/ping" | python3 -c "import sys,json;print(json.load(sys.stdin).get('current_job') or '')" 2>/dev/null)
  if [ -z "$CUR" ]; then
    RESP=$(python3 - "$BASE" "$PROXY" <<'PY'
import sys, json, urllib.request
base, proxy = sys.argv[1], sys.argv[2]
code = open('~/workspace/pause-freeze-job.py').read()
op = urllib.request.build_opener(urllib.request.ProxyHandler({'http': proxy, 'https': proxy}))
req = urllib.request.Request(base + '/submit', data=json.dumps({'name': 'pause-productions-freeze', 'script': code, 'budget': 900}).encode(), headers={'Content-Type': 'application/json'}, method='POST')
try:
    with op.open(req, timeout=30) as r:
        print(r.read().decode())
except urllib.error.HTTPError as e:
    print('HTTPERR', e.code, e.read().decode()[:200])
PY
)
    echo "submit resp: $RESP"
    JOBID=$(echo "$RESP" | python3 -c "import sys,json;d=json.load(sys.stdin);print(d.get('job_id') or '')" 2>/dev/null)
    if [ -n "$JOBID" ]; then break; fi
  else
    echo "$(date +%H:%M:%S) slot busy: $CUR"
  fi
  sleep 20
done
if [ -z "$JOBID" ]; then echo "FAILED: never got the slot"; exit 1; fi
echo "MY JOB: $JOBID"
# poll status until finished
while [ $(date +%s) -lt $DEADLINE ]; do
  ST=$(curl -s -x "$PROXY" --max-time 20 "$BASE/status?id=$JOBID")
  STATE=$(echo "$ST" | python3 -c "import sys,json;print(json.load(sys.stdin).get('state') or '')" 2>/dev/null)
  echo "$(date +%H:%M:%S) state=$STATE"
  if [ "$STATE" != "running" ] && [ -n "$STATE" ]; then
    echo "$ST" | python3 -c "import sys,json;print(json.load(sys.stdin).get('output_tail') or '')" > ~/workspace/pause-freeze-output.txt
    echo "=== JOB OUTPUT SAVED ==="
    cat ~/workspace/pause-freeze-output.txt
    exit 0
  fi
  sleep 15
done
echo "FAILED: job did not finish before deadline"
