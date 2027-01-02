import json, os, time, urllib.request

PROXY = os.environ["HTTPS_PROXY"].rsplit(":", 1)[0] + ":3130"
opener = urllib.request.build_opener(urllib.request.ProxyHandler({"http": PROXY}))

def get(path):
    with opener.open("http://<tailscale-ip>:8799" + path, timeout=30) as r:
        return json.loads(r.read().decode())

deadline = time.time() + 3000  # 50 min cap
idle = 0
seen = {}
while time.time() < deadline:
    try:
        wd = get("/watch-data")
        cur = (wd.get("job") or {}).get("id")
        for h in wd.get("history", []):
            seen[h["id"]] = h.get("state")
        done18474 = any("18474" in k and v == "done" for k, v in seen.items())
        donebisect = any(("30039" in k or "bisect" in k.lower()) and v == "done" for k, v in seen.items())
        if cur is None:
            idle += 1
        else:
            idle = 0
        print(f"[{time.strftime('%H:%M:%S')}] current={cur} idle={idle} "
              f"18474done={done18474} bisectdone={donebisect}", flush=True)
        if idle >= 3 and done18474 and donebisect:
            print("QUEUE_CLEAR", flush=True)
            break
    except Exception as e:
        print("poll error:", e, flush=True)
    time.sleep(60)
else:
    print("WAITER_TIMEOUT", flush=True)
print("SEEN:", json.dumps(seen, indent=0)[:1500], flush=True)
