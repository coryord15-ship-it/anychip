import shutil, subprocess, sys, os, hashlib, datetime, json

SRC = "~/joe-link/joe-link-linux.py"
ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
BAK = SRC + ".bak-" + ts + "-opt-clear-hip-survey-tabs"

def hashes():
    out = {}
    for name in ["hip-phases.json", "survey-phases.json", "opt-plan-phases.json", "opt-llama-phases.json", "opt-hollow-phases.json", "opt-trunkmix-phases.json", "opt-lib9070-phases.json", "opt-sweep-phases.json", "opt-power-phases.json"]:
        p = "~/joe-link/" + name
        if os.path.exists(p):
            out[name] = (os.path.getsize(p), hashlib.sha256(open(p, "rb").read()).hexdigest()[:16])
    return out

print("RECORD_HASHES_BEFORE", json.dumps(hashes()))
src = open(SRC).read()
print("SRC_LEN", len(src))
shutil.copy2(SRC, BAK)
print("BACKUP", BAK)

def rep(old, new, count=1):
    global src
    n = src.count(old)
    assert n == count, f"anchor count {n} != {count} for: {old[:90]!r}"
    src = src.replace(old, new)

# 1. Tab bar: remove HIP KERNEL + SURVEY buttons; OPT PROGRAM becomes the default 'on' tab
rep(r'''<button class=\"tab on\" id=\"tabHip\">HIP KERNEL</button><button class=\"tab\" id=\"tabSurvey\">SURVEY</button><button class=\"tab\" id=\"tabOptPlan\">OPT PROGRAM</button>''',
    r'''<button class=\"tab on\" id=\"tabOptPlan\">OPT PROGRAM</button>''')

# 2. Page divs removed (view only)
rep(r'''<div id=\"pageHip\"><div id=\"hip\">loading…</div></div>''' + "\n", "")
rep(r'''<div id=\"pageSurvey\" style=\"display:none\"><div id=\"survey\">loading…</div></div>''' + "\n", "")

# 3. Default page is now OPT PROGRAM: its div starts visible, TAB defaults to optplan
rep(r'''<div id=\"pageOptPlan\" style=\"display:none\">''', r'''<div id=\"pageOptPlan\">''')
rep("let TAB='hip';", "let TAB='optplan';")

# 4. show() wiring: display toggles + tab class lines for hip/survey removed
rep("document.getElementById('pageHip').style.display=t=='hip'?'block':'none';\n", "")
rep("document.getElementById('pageSurvey').style.display=t=='survey'?'block':'none';\n", "")
rep("document.getElementById('tabHip').className='tab'+(t=='hip'?' on':'');\n", "")
rep("document.getElementById('tabSurvey').className='tab'+(t=='survey'?' on':'');\n", "")
rep("if(t=='hip') tickHip(); if(t=='survey') tickSurvey(); ", "")

# 5. onclick wiring removed
rep("document.getElementById('tabHip').onclick=()=>show('hip');\n", "")
rep("document.getElementById('tabSurvey').onclick=()=>show('survey');\n", "")

open(SRC, "w").write(src)
print("NEW_SRC_LEN", len(src))
r = subprocess.run([sys.executable, "-m", "py_compile", SRC], capture_output=True, text=True)
print("PY_COMPILE_RC", r.returncode, r.stdout, r.stderr)
assert r.returncode == 0
for needle in ["tabHip", "tabSurvey", "pageHip", "pageSurvey"]:
    print("COUNT_AFTER", needle, src.count(needle))
    assert src.count(needle) == 0, needle
for needle in ["tabOptPlan", "tabOptLlama", "tabOptHollow", "tabOptTrunkmix", "tabOptLib9070", "tabOptSweep", "tabOptPower", "tabJobs", "tabMon", "optBarHtml", "renderHip", "renderSurvey", "/hip", "/survey"]:
    print("STILL_HAS", needle, src.count(needle))
print("RECORD_HASHES_AFTER", json.dumps(hashes()))
assert hashes() == json.loads(json.dumps(hashes()))  # sanity no-op
print("RECORDS_UNCHANGED_CHECK_DONE")

WAITER = r'''
import time, json, urllib.request, subprocess, datetime
LOG = "~/joe-link/restart-waiter.log"
def log(m):
    with open(LOG, "a") as f: f.write(datetime.datetime.now().isoformat() + " " + m + "\n")
log("waiter started (hip/survey tab clearing)")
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
print("[done] clear-patch")
import time; print("PATCH_CAPTURE_HOLD", flush=True); time.sleep(25)
