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

BEFORE = hashes()
print("RECORD_HASHES_BEFORE", json.dumps(BEFORE))
src = open(SRC).read()
print("SRC_LEN", len(src))
shutil.copy2(SRC, BAK)
print("BACKUP", BAK)

lines = src.splitlines(keepends=True)

def find_line(substr, count=1):
    idx = [i for i, l in enumerate(lines) if substr in l]
    assert len(idx) == count, f"line count {len(idx)} != {count} for {substr!r}: {idx}"
    return idx

# 1. Tab bar line (contains tabHip): drop the Hip and Survey button segments, make OptPlan the 'on' tab.
#    Segments are delimited by '<button' in that line; rebuild from the segments we keep.
_tb = [j for j, l in enumerate(lines) if "tabHip" in l and "<button" in l]
assert len(_tb) == 1, _tb
i = _tb[0]
line = lines[i]
parts = line.split("<button")
head, segs = parts[0], ["<button" + p for p in parts[1:]]
kept = [s for s in segs if "tabHip" not in s and "tabSurvey" not in s]
assert len(segs) - len(kept) == 2, (len(segs), len(kept))
kept = [s.replace('class=' + chr(92) + chr(34) + "tab" + chr(92) + chr(34), 'class=' + chr(92) + chr(34) + "tab on" + chr(92) + chr(34), 1) if "tabOptPlan" in s else s for s in kept]
lines[i] = head + "".join(kept)
print("TABBAR_NOW", lines[i][:200])

# 2. Page div lines removed entirely (view only; div lines are the ones starting with the div-id markup)
def remove_div_line(div_id):
    global lines
    idx = [i for i, l in enumerate(lines) if ('<div id=' in l and div_id in l)]
    assert len(idx) == 1, f"div line for {div_id}: {idx}"
    del lines[idx[0]]
remove_div_line("pageHip")
remove_div_line("pageSurvey")

# 3. OptPlan div starts visible (it is the default tab now)
idx = [i for i, l in enumerate(lines) if "<div id=" in l and "pageOptPlan" in l]
assert len(idx) == 1, idx
lines[idx[0]] = lines[idx[0]].replace(' style=' + chr(92) + chr(34) + "display:none" + chr(92) + chr(34), "")
print("OPTPLAN_DIV_NOW", lines[idx[0]][:120])

# 4. Default TAB
idx = [i for i, l in enumerate(lines) if l.strip() == "let TAB='hip';"]
assert len(idx) == 1, idx
lines[idx[0]] = lines[idx[0]].replace("let TAB='hip';", "let TAB='optplan';")

# 5. show() wiring + onclick lines for hip/survey removed (whole lines)
def remove_lines_with(substr, count):
    global lines
    idx = [i for i, l in enumerate(lines) if substr in l]
    assert len(idx) == count, f"{substr!r}: {idx}"
    for i in reversed(idx):
        del lines[i]
remove_lines_with("getElementById('pageHip')", 1)
remove_lines_with("getElementById('pageSurvey')", 1)
remove_lines_with("getElementById('tabHip').className", 1)
remove_lines_with("getElementById('tabSurvey').className", 1)
remove_lines_with("getElementById('tabHip').onclick", 1)
remove_lines_with("getElementById('tabSurvey').onclick", 1)

# 6. show() tail: drop the hip/survey tick calls, keep the rest of the line
idx = [i for i, l in enumerate(lines) if "tickHip()" in l and "tickOpt" in l]
assert len(idx) == 1, idx
lines[idx[0]] = lines[idx[0]].replace("if(t=='hip') tickHip(); if(t=='survey') tickSurvey(); ", "")
print("SHOW_TAIL_NOW", lines[idx[0]][:200])

src = "".join(lines)
open(SRC, "w").write(src)
print("NEW_SRC_LEN", len(src))
r = subprocess.run([sys.executable, "-m", "py_compile", SRC], capture_output=True, text=True)
print("PY_COMPILE_RC", r.returncode, r.stdout, r.stderr)
assert r.returncode == 0
for needle in ["tabHip", "tabSurvey", "pageHip", "pageSurvey"]:
    print("COUNT_AFTER", needle, src.count(needle))
    assert src.count(needle) == 0, needle
for needle in ["tabOptPlan", "tabOptLlama", "tabOptHollow", "tabOptTrunkmix", "tabOptLib9070", "tabOptSweep", "tabOptPower", "tabJobs", "tabMon", "optBarHtml", "renderHip", "renderSurvey"]:
    print("STILL_HAS", needle, src.count(needle))
AFTER = hashes()
print("RECORD_HASHES_AFTER", json.dumps(AFTER))
print("RECORDS_UNCHANGED", BEFORE == AFTER)
assert BEFORE == AFTER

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
print("[done] clear-patch2")
import time; print("PATCH_CAPTURE_HOLD", flush=True); time.sleep(25)
