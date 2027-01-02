import shutil, subprocess, sys, os, hashlib, datetime, json, glob

SRC = "~/joe-link/joe-link-linux.py"
JL = "~/joe-link"
ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
BAK = SRC + ".bak-" + ts + "-opt-clear-finished-tabs"

def hashes():
    out = {}
    for p in sorted(glob.glob(JL + "/opt-*-phases.json")):
        out[os.path.basename(p)] = hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]
    return out

BEFORE = hashes()
print("PHASE_HASHES_BEFORE", json.dumps(BEFORE))

src = open(SRC).read()
print("SRC_LEN", len(src))
shutil.copy2(SRC, BAK)
print("BACKUP", BAK)

lines = src.splitlines(keepends=True)

REMOVE_TABS = ["tabOptLlama", "tabOptHollow", "tabOptTrunkmix", "tabOptLib9070", "tabOptSweep", "tabOptGrab"]
REMOVE_PAGES = ["pageOptLlama", "pageOptHollow", "pageOptTrunkmix", "pageOptLib9070", "pageOptSweep", "pageOptGrab"]

# 1. Tab bar line: drop the six removed button segments (split on '<button', filter by tab id)
_tb = [j for j, l in enumerate(lines) if "tabOptGrab" in l and "<button" in l]
assert len(_tb) == 1, _tb
i = _tb[0]
parts = lines[i].split("<button")
head, segs = parts[0], ["<button" + p for p in parts[1:]]
kept = [s for s in segs if not any(t in s for t in REMOVE_TABS)]
assert len(segs) - len(kept) == 6, (len(segs), len(kept))
lines[i] = head + "".join(kept)
print("TABBAR_NOW", lines[i][:260])

# 2. Page div lines removed entirely (view only; phases files stay on disk)
def remove_div_line(div_id):
    global lines
    idx = [i for i, l in enumerate(lines) if "<div id=" in l and div_id in l]
    assert len(idx) == 1, f"div line for {div_id}: {idx}"
    del lines[idx[0]]
for d in REMOVE_PAGES:
    remove_div_line(d)
print("DIVS_REMOVED", len(REMOVE_PAGES))

# 3. show() wiring lines removed (whole lines): page display, tab className, tab onclick
def remove_lines_with(substr, count=1):
    global lines
    idx = [i for i, l in enumerate(lines) if substr in l]
    assert len(idx) == count, f"{substr!r}: {idx}"
    for i in reversed(idx):
        del lines[i]
for p in REMOVE_PAGES:
    remove_lines_with(f"getElementById('{p}')")
for t in REMOVE_TABS:
    remove_lines_with(f"getElementById('{t}').className")
    remove_lines_with(f"getElementById('{t}').onclick")
print("WIRING_REMOVED")

# 4. OPTKEYS + OPTLABELS: drop the six finished keys
def rep(old, new, count=1):
    global lines
    joined = "".join(lines)
    n = joined.count(old)
    assert n == count, f"anchor count {n} != {count} for: {old[:90]!r}"
    lines = joined.replace(old, new).splitlines(keepends=True)
rep("OPTKEYS=['plan','llama','hollow','trunkmix','lib9070','sweep','power','grab','hiptensor']",
    "OPTKEYS=['plan','power','hiptensor']")
rep("OPTLABELS={plan:'OPT PROGRAM',llama:'B8-X2 LLAMA',hollow:'HOLLOW LIBS',trunkmix:'TRUNKMIX',lib9070:'9070 LIBRARY',sweep:'STACK SWEEP',power:'POWER PROFILE',grab:'MODEL GRAB',hiptensor:'HIPTENSOR'}",
    "OPTLABELS={plan:'OPT PROGRAM',power:'POWER PROFILE',hiptensor:'HIPTENSOR'}")
print("OPTKEYS_LABELS_TRIMMED")

src = "".join(lines)

# In-memory needle checks BEFORE writing
for needle in REMOVE_TABS + REMOVE_PAGES:
    assert src.count(needle) == 0, f"still present: {needle} x{src.count(needle)}"
for needle in ["tabOptPlan", "tabOptPower", "tabOptHiptensor", "tabJobs", "tabMon",
               "pageOptPlan", "pageOptPower", "pageOptHiptensor",
               "OPTKEYS=['plan','power','hiptensor']"]:
    assert src.count(needle) >= 1, f"kept needle missing: {needle}"
for tv in ["optllama", "opthollow", "opttrunkmix", "optlib9070", "optsweep", "optgrab"]:
    print("TVALUE_COUNT", tv, src.count(tv))

open(SRC, "w").write(src)
print("NEW_SRC_LEN", len(src))
r = subprocess.run([sys.executable, "-m", "py_compile", SRC], capture_output=True, text=True)
print("PY_COMPILE_RC", r.returncode, r.stdout, r.stderr)
assert r.returncode == 0

AFTER = hashes()
for name, h in BEFORE.items():
    assert AFTER.get(name) == h, "pre-existing phases file changed: " + name
print("ALL_PHASES_FILES_UNCHANGED", len(BEFORE))

# ---------- detached restart waiter (idle gap only) ----------
WAITER = r'''
import time, json, urllib.request, subprocess, datetime
LOG = "~/joe-link/restart-waiter.log"
def log(m):
    with open(LOG, "a") as f: f.write(datetime.datetime.now().isoformat() + " " + m + "\n")
log("waiter started (clear finished tabs: llama/hollow/trunkmix/lib9070/sweep/grab)")
time.sleep(15)
deadline = time.time() + 6000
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
    log("ABORT: no idle gap within 100 min; service NOT restarted")
log("waiter done")
'''
wp = "~/joe-link/restart-waiter.py"
open(wp, "w").write(WAITER)
subprocess.Popen(["/usr/bin/nohup", sys.executable, wp], stdout=open("~/joe-link/restart-waiter.out", "ab"), stderr=subprocess.STDOUT, start_new_session=True, cwd="~/joe-link")
print("WAITER_LAUNCHED", wp)
print("[done] tabclear2-patch")
import time; print("PATCH_CAPTURE_HOLD", flush=True); time.sleep(25)
