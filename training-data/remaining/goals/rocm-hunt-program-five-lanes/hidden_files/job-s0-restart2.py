#!/usr/bin/env python3
"""Hunt Step 0 fix: inspect joe-link.service state, then launch a fresh
detached waiter that restarts it at an idle gap (this job exits first)."""
import os, subprocess, time
os.nice(10)
def out(s=""): print(s, flush=True)
def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    return (r.stdout or "") + (r.stderr or "")

out(run(["systemctl", "--user", "show", "joe-link.service",
         "-p", "ActiveEnterTimestamp", "-p", "MainPID", "-p", "ActiveState", "-p", "SubState"]))
out("--- journal tail ---")
out(run(["journalctl", "--user", "-u", "joe-link.service", "-n", "15", "--no-pager"])[-1500:])
out("--- transient timers ---")
out(run(["systemctl", "--user", "list-timers", "--all", "--no-pager"]).split("NEXT")[0][-400:])

WAITER = "~/joe-link/hunt_restart_waiter2.py"
src = '''import json, subprocess, time, urllib.request
LOG = "~/joe-link/hunt_restart2.log"
def log(m):
    try:
        with open(LOG, "a") as f: f.write(m + "\\n")
    except Exception: pass
def cur_job():
    try:
        with urllib.request.urlopen("http://127.0.0.1:8799/ping", timeout=5) as r:
            return json.loads(r.read().decode()).get("current_job")
    except Exception:
        return "unknown"
log("waiter2 start")
time.sleep(10)
nulls = 0
deadline = time.time() + 1800
fired = False
while time.time() < deadline:
    cj = cur_job()
    if cj is None:
        nulls += 1
        if nulls >= 2:
            fired = True
            break
    else:
        nulls = 0
    time.sleep(3)
if not fired:
    log("waiter2 gave up: agent never idle")
else:
    p = subprocess.run(["systemctl", "--user", "restart", "joe-link.service"],
                       capture_output=True, text=True)
    log("direct restart rc=%s out=%s err=%s" % (p.returncode, p.stdout.strip()[-200:], p.stderr.strip()[-300:]))
    time.sleep(5)
    try:
        with urllib.request.urlopen("http://127.0.0.1:8799/hunt/plan", timeout=8) as r:
            log("post-restart /hunt/plan HTTP %s" % r.status)
    except Exception as e:
        log("post-restart /hunt/plan FAILED: %r" % (e,))
log("waiter2 done")
'''
with open(WAITER, "w") as f:
    f.write(src)
p = subprocess.Popen(["python3", WAITER], start_new_session=True,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
out(f"waiter2 launched pid={p.pid}")
out("RESTART2 JOB DONE")
