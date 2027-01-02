#!/usr/bin/env python3
"""Close the idle Linux Firefox (it holds the bookmarks DB open), then run
the already-submitted import job's script. Cory's order: just import them.
Firefox's startup pages (watch page + muse.ai) reopen on next launch.
"""
import subprocess, time, os

def run(cmd, timeout=120):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return -99, f"HANG after {timeout}s"

rc, out = run("pkill -TERM -x firefox; sleep 3; pgrep -a firefox || echo gone")
print(out, flush=True)
for _ in range(6):
    rc, out = run("pgrep -x firefox || echo gone")
    if "gone" in out:
        break
    time.sleep(2)
rc, out = run("pgrep -a firefox || echo gone")
print("AFTER_TERM:", out, flush=True)
if "gone" not in out:
    run("pkill -KILL -x firefox; sleep 2")
    rc, out = run("pgrep -a firefox || echo gone")
    print("AFTER_KILL:", out, flush=True)

job = "~/joe-link/jobs/20261210-213348-import-win-bookmarks/job.py"
print("IMPORT_SCRIPT_EXISTS:", os.path.exists(job), flush=True)
if os.path.exists(job):
    rc, out = run(f"python3 {job}", 300)
    print(out, flush=True)
    print("import rc:", rc, flush=True)
print("DONE_CLOSE_AND_IMPORT", flush=True)
