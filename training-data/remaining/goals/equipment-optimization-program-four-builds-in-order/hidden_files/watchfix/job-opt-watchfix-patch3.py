import shutil, subprocess, sys, datetime, time

SRC = "~/joe-link/joe-link-linux.py"
ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
BAK = SRC + ".bak-" + ts + "-opt-progress-bars-regexfix"
src = open(SRC).read()
print("SRC_LEN", len(src))
shutil.copy2(SRC, BAK)
print("BACKUP", BAK)

OLD = "match(/^Build ([1-6])\\b/)"   # literal backslash-b as stored in the source file
NEW = "match(/^Build ([1-6]) /)"
n = src.count(OLD)
print("ANCHOR_COUNT", n)
assert n == 1, n
src = src.replace(OLD, NEW)
open(SRC, "w").write(src)
print("NEW_SRC_LEN", len(src))
r = subprocess.run([sys.executable, "-m", "py_compile", SRC], capture_output=True, text=True)
print("PY_COMPILE_RC", r.returncode, r.stderr[-500:])
assert r.returncode == 0
print("HAS_NEW_REGEX", NEW in src)

WAITER = r'''
import time, json, urllib.request, subprocess, datetime
LOG = "~/joe-link/restart-waiter.log"
def log(m):
    with open(LOG, "a") as f: f.write(datetime.datetime.now().isoformat() + " " + m + "\n")
log("waiter started (opt progress bars regex fix)")
time.sleep(15)
deadline = time.time() + 1800
quiet = 0
while time.time() < deadline:
    try:
        d = json.load(urllib.request.urlopen("http://127.0.0.1:8799/ping", timeout=10))
        busy = d.get("current_job")
    except Exception as e:
        busy = "unknown:" + str(e)
    if busy is None:
        quiet += 1
        log(f"idle check {quiet}/4")
        if quiet >= 4:
            log("confirmed idle gap (20s quiet) -> restarting joe-link.service")
            r = subprocess.run(["systemctl", "--user", "restart", "joe-link.service"], capture_output=True, text=True)
            log(f"restart rc={r.returncode} out={r.stdout} err={r.stderr}")
            time.sleep(3)
            try:
                d = json.load(urllib.request.urlopen("http://127.0.0.1:8799/ping", timeout=10))
                log(f"post-restart ping: {d}")
            except Exception as e:
                log(f"post-restart ping FAILED: {e}")
            break
    else:
        if quiet: log(f"busy again ({busy}); quiet counter reset")
        quiet = 0
    time.sleep(5)
else:
    log("ABORT: no idle gap within 30 min; service NOT restarted")
log("waiter done")
'''
wp = "~/joe-link/restart-waiter.py"
open(wp, "w").write(WAITER)
subprocess.Popen(["/usr/bin/nohup", sys.executable, wp], stdout=open("~/joe-link/restart-waiter.out", "ab"), stderr=subprocess.STDOUT, start_new_session=True, cwd="~/joe-link")
print("WAITER_LAUNCHED", wp)
print("PATCH3_HOLD", flush=True)
time.sleep(20)
print("[done] opt-watchfix-patch3")
