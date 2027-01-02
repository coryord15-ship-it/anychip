import json, subprocess, sys, time

deadline = time.time() + 45 * 60
attempt = 0
while time.time() < deadline:
    attempt += 1
    try:
        r = subprocess.run(
            [sys.executable, "joe_link.py", "ping"],
            cwd="~/workspace/joe-link",
            capture_output=True, text=True, timeout=60)
        d = json.loads(r.stdout)
        cur, q = d.get("current_job"), d.get("queue")
        print(f"[{time.strftime('%H:%M:%S')}] attempt {attempt}: "
              f"current_job={cur} queue={q}", flush=True)
        if cur is None and not q:
            print("IDLE_GAP_FOUND", flush=True)
            sys.exit(0)
    except Exception as e:
        print(f"attempt {attempt}: ping error {e!r}", flush=True)
    time.sleep(60)
print("NO_IDLE_GAP_IN_45_MIN", flush=True)
sys.exit(1)
