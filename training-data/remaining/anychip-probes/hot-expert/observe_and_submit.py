import json, subprocess, sys, time
sys.path.insert(0, "~/workspace/quantizer-doors")
PROXY = subprocess.run(['bash', '-c', 'echo "${HTTPS_PROXY%:*}:3130"'],
                       capture_output=True, text=True).stdout.strip()
BASE = "http://<tailscale-ip>:8799"
def get(path):
    try:
        out = subprocess.run(['curl', '-s', '-x', PROXY, '--max-time', '25', BASE + path],
                             capture_output=True, text=True).stdout
        return json.loads(out)
    except Exception:
        return None
idle_streak = 0
for i in range(5):
    st = get('/status')
    cur = (st or {}).get('current_job'); q = (st or {}).get('queue')
    print(f"[{time.strftime('%H:%M:%S')}] poll {i}: current={cur} queue={q}", flush=True)
    if st and not cur and not q:
        idle_streak += 1
    else:
        idle_streak = 0
    if idle_streak >= 3:
        print("STABLE_IDLE x3 - proceeding to submit via wait_submit", flush=True)
        break
    time.sleep(150)
else:
    print("NO_STABLE_IDLE_WINDOW", flush=True); sys.exit(3)
r = subprocess.run([sys.executable, "~/workspace/quantizer-doors/wait_submit.py",
                    "hot-expert-histogram",
                    "~/workspace/anychip-probes/hot-expert/job_body.py",
                    "3600", "1800"])
sys.exit(r.returncode)
