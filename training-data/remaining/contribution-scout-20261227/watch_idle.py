#!/usr/bin/env python3
"""Wait-for-idle watcher for the #30039 bisect (third in line on Cory's PC).

Polls the Joe Link agent /status every 120 s. Prints READY and exits 0 when:
  - current_job is null and queue is empty for 6 consecutive polls (~12 min), AND
  - at least one door3 job has been seen in a done state (Door 3 lane finished something), AND
  - if a #18474/hipblaslt job is ever seen running, it must later be seen done
    before READY can fire (idle counter resets while it runs).
Exits 2 after ~7 hours without READY.
"""
import json, os, subprocess, sys, time

PROXY = os.environ.get("HTTPS_PROXY", "").rsplit(":", 1)[0] + ":3130"
BASE = "http://<tailscale-ip>:8799"
POLL = 120
NEED_IDLE = 6
MAX_POLLS = 210  # ~7 h

def fetch(path):
    out = subprocess.run(
        ["curl", "-s", "-x", PROXY, "--max-time", "30", BASE + path],
        capture_output=True, text=True, timeout=60)
    return json.loads(out.stdout)

def main():
    idle = 0
    door3_done_seen = False
    blas_seen_running = False
    blas_done_seen = False
    for i in range(MAX_POLLS):
        try:
            st = fetch("/status")
            wd = fetch("/watch-data")
        except Exception as e:
            print(f"[{time.strftime('%H:%M:%S')}] poll {i}: fetch failed ({e}); idle reset", flush=True)
            idle = 0
            time.sleep(POLL)
            continue
        cur = st.get("current_job")
        queue = st.get("queue") or []
        hist = wd.get("history") or []
        wjob = wd.get("job") or {}
        if wjob.get("state") == "running":
            cur = cur or wjob.get("id")
        names = " ".join(str(h.get("name", "")) + str(h.get("id", "")) for h in hist)
        if "door3" in names and any(h.get("state") == "done" and "door3" in (str(h.get("name",""))+str(h.get("id",""))) for h in hist):
            door3_done_seen = True
        cur_s = str(cur or "")
        if cur and ("18474" in cur_s or "hipblas" in cur_s.lower() or "blas" in cur_s.lower()):
            blas_seen_running = True
            blas_done_seen = False
        if blas_seen_running and any(h.get("state") == "done" and ("18474" in (str(h.get("name",""))+str(h.get("id",""))) or "blas" in (str(h.get("name",""))+str(h.get("id",""))).lower()) for h in hist):
            blas_done_seen = True
        blas_ok = blas_done_seen or not blas_seen_running
        if cur is None and not queue:
            idle += 1
        else:
            idle = 0
        print(f"[{time.strftime('%H:%M:%S')}] poll {i}: current={cur} queue={len(queue)} idle_streak={idle} door3_done={door3_done_seen} blas_ok={blas_ok}", flush=True)
        if idle >= NEED_IDLE and door3_done_seen and blas_ok:
            print("READY: sustained idle, door3 done seen, blas lane clear", flush=True)
            return 0
        time.sleep(POLL)
    print("TIMEOUT: never reached READY", flush=True)
    return 2

if __name__ == "__main__":
    sys.exit(main())
