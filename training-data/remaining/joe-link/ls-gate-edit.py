import hashlib, os, shutil, subprocess, sys

P = "~/joe-link/joe-link-linux.py"
BAK = P + ".bak-livestrip-gate"
EXPECTED_SHA = "733df9cd02db6c4ee4d3593e84e40c1312f79bd0d9fd61611f00d1290b5eec81"

src = open(P).read()
sha = hashlib.sha256(src.encode()).hexdigest()
print("FOUND_SHA", sha, "SIZE", len(src))
if sha != EXPECTED_SHA:
    print("ABORT: file changed since the livestrip edit; not editing")
    sys.exit(0)
if os.path.exists(BAK):
    print("ABORT: backup .bak-livestrip-gate already exists; not editing")
    sys.exit(0)

PAIRS = [
    ("""    live = _live_now()
    devices = []""",
     """    live = _live_now()
    live_dev = None
    if live:
        # The device the running job belongs to: named in the job
        # itself, else activity.json's device. Candidate RUNNING
        # rows light only on that device's list.
        live_dev = _device_from_text(live["name"]) or active_id
    devices = []""", 1),
    ("""            job_prog = None
            if live:""",
     """            job_prog = None
            if live and did == live_dev:""", 1),
]

for old, new, want in PAIRS:
    n = src.count(old)
    if n != want:
        print("ABORT: anchor count", n, "want", want, "for", repr(old[:70]))
        sys.exit(0)
    src = src.replace(old, new)

shutil.copy2(P, BAK)
print("BACKUP", BAK, os.path.getsize(BAK))
open(P, "w").write(src)
newsha = hashlib.sha256(src.encode()).hexdigest()
print("WROTE", len(src), "SHA", newsha)
r = subprocess.run(["python3", "-m", "py_compile", P],
                   capture_output=True, text=True)
print("PY_COMPILE rc", r.returncode, (r.stderr or "")[-400:])
if r.returncode != 0:
    shutil.copy2(BAK, P)
    print("RESTORED from backup after compile failure")
    sys.exit(0)

WAITER_SH = """#!/bin/bash
idle=0
for i in $(seq 1 90); do
  cur=$(curl -s --max-time 5 http://127.0.0.1:8799/ping | python3 -c 'import sys,json;print(json.load(sys.stdin).get("current_job"))' 2>/dev/null)
  if [ "$cur" = "None" ]; then idle=$((idle+1)); else idle=0; fi
  if [ "$idle" -ge 2 ]; then
    systemctl --user restart joe-link.service
    echo "restarted $(date)" >> ~/joe-link/livestrip-gate-waiter.log
    exit 0
  fi
  sleep 5
done
echo "gave up $(date)" >> ~/joe-link/livestrip-gate-waiter.log
exit 1
"""
waiter = "~/joe-link/livestrip-gate-waiter.sh"
open(waiter, "w").write(WAITER_SH)
os.chmod(waiter, 0o755)
r = subprocess.run(["systemd-run", "--user", "--unit=livestrip-gate-waiter",
                    "--collect", "/bin/bash", waiter],
                   capture_output=True, text=True)
print("SYSTEMD_RUN rc", r.returncode, ((r.stdout or "") + (r.stderr or ""))[-300:])
r2 = subprocess.run(["systemctl", "--user", "is-active",
                     "livestrip-gate-waiter.service"],
                    capture_output=True, text=True)
print("WAITER_ACTIVE:", (r2.stdout or "").strip())
print("EDIT_DONE")
