import shutil, subprocess, sys, os, hashlib, datetime, json, glob

SRC = "~/joe-link/joe-link-linux.py"
JL = "~/joe-link"
ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
BAK = SRC + ".bak-" + ts + "-opt-rocjpeg-tab"

def hashes():
    out = {}
    for p in sorted(glob.glob(JL + "/opt-*-phases.json")):
        out[os.path.basename(p)] = hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]
    return out

BEFORE = hashes()
print("PHASE_HASHES_BEFORE", json.dumps(BEFORE))

# ---------- 1: write the new phases file (verbatim mirror of hidden_files/rocjpeg-phases.json) ----------
RJ_TEXT = '{"headline": "rocJPEG / rocDecode \\u2014 the Build 5 sweep\'s two NOT INSTALLED cells: no headers and no .so in /opt/rocm, and no source project anywhere on the box (both are standalone ROCm repos, not part of the pinned rocm-libraries monorepo). This series: source recon, then from-source build attempts for gfx1201 + gfx1010, load + grade whatever builds. Record: record-rocjpeg-rocdecode-builds.md.", "items": [{"name": "Source recon: are rocJPEG / rocDecode sources in the pinned rocm-libraries tree or anywhere on the box \\u2014 and what blocked them in the Build 5 sweep", "note": "DONE \\u2014 pinned tree @ a834f960: 25 projects, neither rocJPEG nor rocDecode among them (grep rc=1); no standalone clone in ~/src; find /opt/rocm -iname \'*rocjpeg*\'/\'*rocdecode*\' empty, no include dir, no .so (Build 5 sweep record \\u00a71/\\u00a73, re-verified by probe job opt-rocjpegtab-probe, Dec 14). Blocker: both libraries live upstream as standalone ROCm repos outside the monorepo \\u2014 sources must be fetched before any build can start.", "state": "done"}, {"name": "rocJPEG build attempt: from-source, GPU_TARGETS gfx1201 + gfx1010, side prefix, stock /opt/rocm untouched", "note": "Not started \\u2014 this tab went live first, per Cory\'s rule (page updated before the work begins, every time).", "state": "pending"}, {"name": "rocJPEG load + grade: dlopen probe per chip (card name-asserted) + a real JPEG decode graded against a CPU reference", "note": "Not started \\u2014 runs only on whatever the build attempt produces.", "state": "pending"}, {"name": "rocDecode build attempt: from-source, GPU_TARGETS gfx1201 + gfx1010, side prefix, stock /opt/rocm untouched", "note": "Not started \\u2014 this tab went live first, per Cory\'s rule.", "state": "pending"}, {"name": "rocDecode load + grade: dlopen probe per chip (card name-asserted) + a real video decode graded against a CPU reference", "note": "Not started \\u2014 runs only on whatever the build attempt produces.", "state": "pending"}, {"name": "Verdict record: per-library, per-chip verdicts written to record-rocjpeg-rocdecode-builds.md and reported to Cory", "note": "Not started.", "state": "pending"}], "updated": "2026-12-14T19:10:02"}'
p = os.path.join(JL, "opt-rocjpeg-phases.json")
parsed = json.loads(RJ_TEXT)
assert len(parsed.get("items", [])) == 6
if os.path.exists(p):
    prev = json.load(open(p))
    assert len(prev.get("items", [])) == 6, "existing rocjpegtab phases file differs"
    print("EXISTS_OK (idempotent)", p)
else:
    with open(p, "w", encoding="utf-8") as f:
        f.write(RJ_TEXT + "\n")
    print("WROTE", p, os.path.getsize(p), "items:", len(parsed["items"]))

# ---------- 2: patch the page source (anchors probed live, plain quotes) ----------
src = open(SRC).read()
print("SRC_LEN", len(src))
shutil.copy2(SRC, BAK)
print("BACKUP", BAK)

def rep(old, new, count=1):
    global src
    n = src.count(old)
    assert n == count, f"anchor count {n} != {count} for: {old[:90]!r}"
    src = src.replace(old, new)

# 2a: server whitelist for /opt/<key>
rep('    if key not in ("plan", "llama", "hollow", "trunkmix", "lib9070", "sweep", "power", "grab", "hiptensor"):',
    '    if key not in ("plan", "llama", "hollow", "trunkmix", "lib9070", "sweep", "power", "grab", "hiptensor", "rocjpeg"):')

# 2b: tab bar button (insert before JOBS)
rep('<button class="tab" id="tabOptHiptensor">HIPTENSOR</button><button class="tab" id="tabJobs">JOBS</button>',
    '<button class="tab" id="tabOptHiptensor">HIPTENSOR</button><button class="tab" id="tabOptRocjpeg">ROCJPEG/DECODE</button><button class="tab" id="tabJobs">JOBS</button>')

# 2c: page div (insert after the HIPTENSOR page div)
rep('<div id="pageOptHiptensor" style="display:none"><div id="opt-hiptensor">loading…</div></div>',
    '<div id="pageOptHiptensor" style="display:none"><div id="opt-hiptensor">loading…</div></div>' + chr(10) + '<div id="pageOptRocjpeg" style="display:none"><div id="opt-rocjpeg">loading…</div></div>')

# 2d: show() display toggle
rep("document.getElementById('pageOptHiptensor').style.display=t=='opthiptensor'?'block':'none';",
    "document.getElementById('pageOptHiptensor').style.display=t=='opthiptensor'?'block':'none';\ndocument.getElementById('pageOptRocjpeg').style.display=t=='optrocjpeg'?'block':'none';")

# 2e: show() tab class line
rep("document.getElementById('tabOptHiptensor').className='tab'+(t=='opthiptensor'?' on':'');",
    "document.getElementById('tabOptHiptensor').className='tab'+(t=='opthiptensor'?' on':'');\ndocument.getElementById('tabOptRocjpeg').className='tab'+(t=='optrocjpeg'?' on':'');")

# 2f: onclick wiring
rep("document.getElementById('tabOptHiptensor').onclick=()=>show('opthiptensor');",
    "document.getElementById('tabOptHiptensor').onclick=()=>show('opthiptensor');\ndocument.getElementById('tabOptRocjpeg').onclick=()=>show('optrocjpeg');")

# 2g: OPTKEYS + OPTLABELS
rep("const OPTKEYS=['plan','power','hiptensor'];",
    "const OPTKEYS=['plan','power','hiptensor','rocjpeg'];")
rep("const OPTLABELS={plan:'OPT PROGRAM',power:'POWER PROFILE',hiptensor:'HIPTENSOR'};",
    "const OPTLABELS={plan:'OPT PROGRAM',power:'POWER PROFILE',hiptensor:'HIPTENSOR',rocjpeg:'ROCJPEG/DECODE'};")

open(SRC, "w").write(src)
print("NEW_SRC_LEN", len(src))
r = subprocess.run([sys.executable, "-m", "py_compile", SRC], capture_output=True, text=True)
print("PY_COMPILE_RC", r.returncode, r.stdout, r.stderr)
assert r.returncode == 0
for needle in ["tabOptRocjpeg", "pageOptRocjpeg", "opt-rocjpeg", "optrocjpeg",
               "'rocjpeg'", '"rocjpeg"', "ROCJPEG/DECODE",
               "tabOptPlan", "tabOptPower", "tabOptHiptensor", "tabJobs", "tabMon",
               "pageOptPlan", "pageOptPower", "pageOptHiptensor"]:
    print("HAS", needle, src.count(needle))
    assert src.count(needle) >= 1, needle

AFTER = hashes()
for name, h in BEFORE.items():
    assert AFTER.get(name) == h, "pre-existing phases file changed: " + name
print("PREEXISTING_PHASES_UNCHANGED", len(BEFORE))
print("PHASE_HASHES_AFTER", json.dumps(AFTER))

# ---------- 3: detached restart waiter (idle gap only) ----------
WAITER = r'''
import time, json, urllib.request, subprocess, datetime
LOG = "~/joe-link/restart-waiter.log"
def log(m):
    with open(LOG, "a") as f: f.write(datetime.datetime.now().isoformat() + " " + m + "\n")
log("waiter started (ROCJPEG/DECODE tab)")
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
print("[done] rocjpegtab-patch")
import time; print("PATCH_CAPTURE_HOLD", flush=True); time.sleep(25)
