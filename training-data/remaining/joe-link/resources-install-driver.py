import json, time, urllib.request, urllib.error, os, sys

proxy = os.environ["HTTPS_PROXY"].rsplit(":", 1)[0] + ":3130"
os.environ["http_proxy"] = proxy; os.environ["https_proxy"] = proxy
BASE = "http://<tailscale-ip>:8799"

def get(path):
    req = urllib.request.Request(BASE + path)
    return json.loads(urllib.request.urlopen(req, timeout=30).read().decode())

def current_job():
    try:
        return get("/ping").get("current_job") or ""
    except Exception as e:
        return f"<ping err {e}>"

SERVER_SRC = open(os.path.expanduser(
    "~/workspace/joe-link/resources_server_linux.py")).read()

INSTALL = r'''
import json, os, subprocess, sys, time, urllib.request

HOME = os.path.expanduser("~")
DIR = os.path.join(HOME, "joe-link-resources")
SRC = __SERVER_SRC__
os.makedirs(DIR, exist_ok=True)
SERVER = os.path.join(DIR, "resources_server.py")
with open(SERVER, "w") as f:
    f.write(SRC)
print("wrote", SERVER, len(SRC), "bytes", flush=True)
print("user:", os.environ.get("USER"), "uid:", os.getuid(), flush=True)
print(subprocess.run(["python3", "--version"], capture_output=True, text=True).stdout.strip(), flush=True)

def run(cmd, env=None, timeout=30):
    e = dict(os.environ); e.update(env or {})
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=e)
    return r.returncode, (r.stdout + r.stderr).strip()

def port_answers():
    try:
        with urllib.request.urlopen("http://127.0.0.1:8801/data", timeout=3) as r:
            return r.status == 200
    except Exception:
        return False

if port_answers():
    print("NOTE: 8801 already answers /data before install", flush=True)

uid = os.getuid()
xdg = os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{uid}"
env = {"XDG_RUNTIME_DIR": xdg,
       "DBUS_SESSION_BUS_ADDRESS": f"unix:path={xdg}/bus"}
mode = None
linger = "unknown"
rc, out = run(["systemctl", "--user", "is-system-running"], env=env)
print("systemctl --user is-system-running rc:", rc, out[:100], flush=True)
if os.path.isdir(xdg) and rc in (0, 1):  # 0=running, 1=degraded: both usable
    unit_dir = os.path.join(HOME, ".config", "systemd", "user")
    os.makedirs(unit_dir, exist_ok=True)
    unit = ("[Unit]\nDescription=Joe Link Resources page (Linux)\n"
            "After=network.target\n\n[Service]\n"
            f"ExecStart=/usr/bin/python3 {SERVER}\n"
            "Restart=on-failure\nRestartSec=3\n\n"
            "[Install]\nWantedBy=default.target\n")
    with open(os.path.join(unit_dir, "joe-link-resources.service"), "w") as f:
        f.write(unit)
    print(run(["systemctl", "--user", "daemon-reload"], env=env), flush=True)
    print("enable:", run(["systemctl", "--user", "enable", "joe-link-resources"], env=env), flush=True)
    print("restart:", run(["systemctl", "--user", "restart", "joe-link-resources"], env=env), flush=True)
    time.sleep(2)
    rc2, out2 = run(["systemctl", "--user", "is-active", "joe-link-resources"], env=env)
    print("is-active:", rc2, out2, flush=True)
    if rc2 == 0:
        mode = "systemd-user"
    rc3, out3 = run(["loginctl", "show-user", os.environ.get("USER", ""), "-p", "Linger", "--value"])
    linger = out3.strip() or "unknown"
    if linger != "yes":
        run(["loginctl", "enable-linger", os.environ.get("USER", "")])
        run(["sudo", "-n", "loginctl", "enable-linger", os.environ.get("USER", "")])
        rc3, out3 = run(["loginctl", "show-user", os.environ.get("USER", ""), "-p", "Linger", "--value"])
        linger = out3.strip() or linger
    print("linger:", linger, flush=True)

if mode is None:
    print("falling back to detached nohup", flush=True)
    run(["pkill", "-f", "joe-link-resources/resources_server.py"])
    time.sleep(1)
    log = open(os.path.join(DIR, "server.log"), "ab")
    p = subprocess.Popen(["/usr/bin/python3", SERVER], stdout=log,
                         stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                         start_new_session=True, cwd=DIR)
    print("nohup pid:", p.pid, flush=True)
    mode = "nohup"

ok = False
for _ in range(15):
    if port_answers():
        ok = True
        break
    time.sleep(1)
print("port 8801 answers /data:", ok, flush=True)
if ok:
    with urllib.request.urlopen("http://127.0.0.1:8801/data", timeout=5) as r:
        d = json.loads(r.read())
    with urllib.request.urlopen("http://127.0.0.1:8801/", timeout=5) as r:
        page = r.read().decode("utf-8", "replace")
        print("page status:", r.status, "has RESOURCES tab:", "RESOURCES" in page, flush=True)
    print("DATA gpus:", [(g["name"], g["vram_total"], g["fan"]) for g in d["gpus"]], flush=True)
    print("DATA ram total GB:", round(d["ram"]["total"] / 1073741824, 1) if d["ram"] else None,
          "cpu pct:", d["cpu"]["pct"], "cpu model:", d["cpu"]["model"], flush=True)
    print("DATA disks:", [(x["label"], x["pct"]) for x in d["disks"]], flush=True)
    print("DATA job (should be THIS install job):", d["job"], flush=True)
    print("DATA case_fans:", d["case_fans"]["text"][:160], flush=True)
    print("DATA sys:", d["sys"], flush=True)
rc4, out4 = run(["bash", "-c", "ss -ltnp 2>/dev/null | grep 8801 || ss -ltn | grep 8801"])
print("listener:", out4[:200], flush=True)
print("MODE=" + str(mode), "LINGER=" + str(linger), flush=True)
print("INSTALL DONE" if ok else "INSTALL FAILED - page not answering", flush=True)
'''

job_script = INSTALL.replace("__SERVER_SRC__", repr(SERVER_SRC))

# 1. Wait for a free slot (A/B #3 may still be running — queue behind it).
deadline = time.time() + 55 * 60
while time.time() < deadline:
    cur = current_job()
    print("current_job:", cur, flush=True)
    if cur == "":
        break
    time.sleep(45)
else:
    print("TIMEOUT waiting for free slot")
    sys.exit(2)

# 2. Submit (retry briefly on 409 in case something grabbed the slot).
job_id = None
for attempt in range(6):
    req = urllib.request.Request(BASE + "/submit",
        data=json.dumps({"name": "resources-page-linux", "script": job_script,
                         "budget": 900}).encode(),
        headers={"Content-Type": "application/json"})
    try:
        resp = json.loads(urllib.request.urlopen(req, timeout=30).read().decode())
        job_id = resp.get("job_id")
        print("submitted:", resp, flush=True)
        break
    except urllib.error.HTTPError as e:
        print("submit HTTP", e.code, e.read().decode()[:200], flush=True)
        time.sleep(30)
    except Exception as e:
        print("submit raised (known quirk — verify via /ping):", e, flush=True)
        time.sleep(10)
        cur = current_job()
        if "resources-page-linux" in cur:
            job_id = cur
            break
        time.sleep(20)
if not job_id:
    print("SUBMIT FAILED")
    sys.exit(3)
print("job_id:", job_id, flush=True)

# 3. Poll /status until finished.
deadline = time.time() + 16 * 60
while time.time() < deadline:
    try:
        st = get(f"/status?id={job_id}")
    except Exception as e:
        print("status err:", e, flush=True)
        time.sleep(20)
        continue
    print("state:", st.get("state"), flush=True)
    if st.get("state") == "finished":
        print("=== INSTALL JOB OUTPUT ===", flush=True)
        print(st.get("output_tail", ""), flush=True)
        sys.exit(0)
    time.sleep(20)
print("TIMEOUT waiting for install job")
sys.exit(4)
