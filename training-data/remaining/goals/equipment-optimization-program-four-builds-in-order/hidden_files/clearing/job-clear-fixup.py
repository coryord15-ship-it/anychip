import shutil, subprocess, sys, os, hashlib, datetime, json

SRC = "~/joe-link/joe-link-linux.py"
ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
BAK = SRC + ".bak-" + ts + "-opt-clear-fixup"
shutil.copy2(SRC, BAK)
print("BACKUP", BAK)
src = open(SRC).read()
print("SRC_LEN", len(src))
assert src.count("tabHip") == 0 and src.count("tabSurvey") == 0 and src.count("pageHip") == 0 and src.count("pageSurvey") == 0

def rep(old, new, count=1):
    global src
    n = src.count(old)
    assert n == count, f"anchor count {n} != {count} for: {old[:90]!r}"
    src = src.replace(old, new)

# OptPlan button becomes the active tab; its page div starts visible (plain double quotes in source)
rep('<button class="tab" id="tabOptPlan">', '<button class="tab on" id="tabOptPlan">')
rep('<div id="pageOptPlan" style="display:none">', '<div id="pageOptPlan">')

open(SRC, "w").write(src)
print("NEW_SRC_LEN", len(src))
r = subprocess.run([sys.executable, "-m", "py_compile", SRC], capture_output=True, text=True)
print("PY_COMPILE_RC", r.returncode, r.stdout, r.stderr)
assert r.returncode == 0
for needle in ["tabHip", "tabSurvey", "pageHip", "pageSurvey"]:
    assert src.count(needle) == 0, needle
print("TAB_ON_OK", '<button class="tab on" id="tabOptPlan">' in src)
print("OPTPLAN_VISIBLE_OK", '<div id="pageOptPlan">' in src)
print("TAB_DEFAULT_OK", "let TAB='optplan';" in src)

WAITER = r'''
import time, json, urllib.request, subprocess, datetime
LOG = "~/joe-link/restart-waiter.log"
def log(m):
    with open(LOG, "a") as f: f.write(datetime.datetime.now().isoformat() + " " + m + "\n")
log("waiter started (hip/survey clearing fixup)")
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
wp = "~/joe-link/restart-waiter-fixup.py"
open(wp, "w").write(WAITER)
subprocess.Popen(["/usr/bin/nohup", sys.executable, wp], stdout=open("~/joe-link/restart-waiter.out", "ab"), stderr=subprocess.STDOUT, start_new_session=True, cwd="~/joe-link")
print("WAITER_LAUNCHED", wp)
print("[done] clear-fixup")
import time; print("FIXUP_CAPTURE_HOLD", flush=True); time.sleep(25)
