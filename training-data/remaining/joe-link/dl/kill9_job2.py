import json, subprocess, time, urllib.request

def run(cmd, timeout=30):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (r.stdout + r.stderr).strip()
    except Exception as e:
        return f"ERR {e}"

def dl_list():
    with urllib.request.urlopen("http://127.0.0.1:8798/dl/list", timeout=10) as r:
        return json.loads(r.read())["downloads"]

print("PROGRESS label=killwait done=0 total=100 value=waiting-for-target", flush=True)
target = None
deadline = time.time() + 3000
while time.time() < deadline:
    try:
        ds = [d for d in dl_list() if d["state"] in ("downloading", "queued", "probing")]
    except Exception as e:
        print("dlm unreachable:", e, flush=True)
        time.sleep(5)
        continue
    if not ds:
        print("PROGRESS label=killwait done=0 total=100 value=no-active-download-yet", flush=True)
        time.sleep(10)
        continue
    d = ds[0]
    total = d.get("total_size") or 0
    done = d.get("bytes_done") or 0
    pct = int(100 * done / total) if total else 0
    print(f"PROGRESS label=killwait done={pct} total=100 value={done}/{total}", flush=True)
    if total and done >= 0.40 * total:
        target = d
        break
    time.sleep(5)

if target:
    print(f"KILLING at bytes_done={target['bytes_done']} total={target['total_size']} id={target['id']}", flush=True)
    print("daemon pid before:", run("systemctl --user show joe-link-dlm.service -p MainPID --value"), flush=True)
    print(run("systemctl --user kill --signal=SIGKILL joe-link-dlm.service; echo kill_rc=$?"), flush=True)
    time.sleep(2)
    print("daemon pid right after:", run("systemctl --user show joe-link-dlm.service -p MainPID --value"), flush=True)
    print("service:", run("systemctl --user is-active joe-link-dlm.service"), flush=True)
else:
    print("NO_TARGET_FOUND", flush=True)
print("KILL_DONE", flush=True)
