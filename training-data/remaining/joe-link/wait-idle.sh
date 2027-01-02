#!/bin/bash
# Poll Joe Link until the PC is idle: no llama processes AND no
# active Joe Link job, for 3 consecutive checks ~3 min apart.
cd ~/workspace/joe-link || exit 1
idle=0
for i in $(seq 1 12); do
  ts=$(date +%H:%M:%S)
  ping=$(python3 joe_link.py ping 2>/dev/null)
  cur=$(echo "$ping" | python3 -c 'import sys,json; d=json.load(sys.stdin); print(d.get("current_job")); q=d.get("queue") or []; print("queue_len", len(q))' 2>/dev/null | tr '\n' ' ')
  out=$(python3 joe_link.py submit cleanup-idle-check.py --name cleanup-idle-check --timeout 120 2>/dev/null)
  id=$(echo "$out" | python3 -c 'import sys,json;print(json.load(sys.stdin)["id"])' 2>/dev/null)
  sleep 15
  st=$(python3 joe_link.py status "$id" 2>/dev/null)
  if echo "$st" | grep -q "LLAMA PROCESSES:" && echo "$st" | grep -A2 "LLAMA PROCESSES:" | grep -q "(none)"; then
    llama_free=1
  else
    llama_free=0
  fi
  echo "check $i $ts ping:[$cur] job=$id llama_free=$llama_free"
  echo "$st" | grep -E "llama-|C: free|D: free" | head -5
  if [ "$llama_free" = "1" ] && echo "$cur" | grep -q "None"; then
    idle=$((idle+1))
  else
    idle=0
  fi
  echo "consecutive idle: $idle"
  if [ "$idle" -ge 3 ]; then
    echo "IDLE CONFIRMED"
    exit 0
  fi
  sleep 165
done
echo "NOT IDLE after 12 checks"
exit 1
