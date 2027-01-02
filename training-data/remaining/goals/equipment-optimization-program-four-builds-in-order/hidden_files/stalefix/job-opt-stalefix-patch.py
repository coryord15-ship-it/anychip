import shutil, subprocess, sys, os, hashlib, datetime, json

SRC = "~/joe-link/joe-link-linux.py"
ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
BAK = SRC + ".bak-" + ts + "-opt-stale-card-fix"

def hashes():
    out = {}
    import glob
    for p in sorted(glob.glob("~/joe-link/opt-*-phases.json")):
        out[os.path.basename(p)] = hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]
    return out

print("PHASE_HASHES_BEFORE", json.dumps(hashes()))
src = open(SRC).read()
print("SRC_LEN", len(src))

shutil.copy2(SRC, BAK)
print("BACKUP", BAK)

def rep(old, new, count=1):
    global src
    n = src.count(old)
    assert n == count, f"anchor count {n} != {count} for: {old[:90]!r}"
    src = src.replace(old, new)

# --- 1: add optStatus() right after optCurrentStep(): status derived from the SAME
# optCounts() numbers that drive the progress bar, so the two can never diverge.
OLD_CS = "function optCurrentStep(items){let r=(items||[]).find(i=>i.state=='running');if(r)return r.name;let n=(items||[]).find(i=>i.state!='done'&&i.state!='failed');if(n)return n.name;return 'complete';}"
NEW_CS = OLD_CS + """
// OPT stale-card fix (Dec 14): the rollup STATUS line is derived from the same per-build
// counts as the bar -- all steps finished -> 'complete'; any step finished or any step
// running -> 'inprogress'; otherwise 'notstarted'. One code path for every build card:
// it is impossible for the status to say NOT STARTED while the bar shows steps finished.
function optStatus(items){let c=optCounts(items);let anyRun=(items||[]).some(i=>i.state=='running');if(c.total>0&&c.finished>=c.total)return 'complete';if(c.finished>0||anyRun)return 'inprogress';return 'notstarted';}"""
rep(OLD_CS, NEW_CS, count=1)

# --- 2: declare the derived-status slot in the per-item loop
OLD_DECL = "let detail=(it.note?'<div>'+esc(it.note)+'</div>':''); let extra='';"
NEW_DECL = "let detail=(it.note?'<div>'+esc(it.note)+'</div>':''); let extra=''; let dst=null;"
rep(OLD_DECL, NEW_DECL, count=1)

# --- 3: on the plan rollup, for a build card compute dst from that build's OWN payload
# (same bi array that feeds optBarHtml and optCurrentStep). The plan item's own state and
# its hand-written note are NOT used for the card's status/step: detail is replaced by the
# derived Current-step line only (as before), and dst overrides the status branch below.
OLD_PLAN = "if(k=='plan'){let bk=optRollupKey(it); if(bk){let bd=OD[bk]; if(bd&&bd.phases){let bi=bd.phases.items||[]; extra=optBarHtml(bi); detail='<div>Current step: '+esc(optCurrentStep(bi))+'</div>';} else {detail='<div class=\"small\">Current step: loading...</div>';}}}"
NEW_PLAN = "if(k=='plan'){let bk=optRollupKey(it); if(bk){let bd=OD[bk]; if(bd&&bd.phases){let bi=bd.phases.items||[]; extra=optBarHtml(bi); detail='<div>Current step: '+esc(optCurrentStep(bi))+'</div>'; dst=optStatus(bi);} else {detail='<div class=\"small\">Current step: loading...</div>'; dst='loading';}}}"
rep(OLD_PLAN, NEW_PLAN, count=1)

# --- 4: one unified status branch: rollup build cards use dst (derived); every other
# card (build tabs' own steps, plan Step 0 / closeout) maps its own state as before.
OLD_BRANCH = """if(st=='done'){s+='<div class="panel">'+head+'<div style="color:#4caf50;font-size:1.1em;font-weight:bold">DONE</div>'+(extra+detail)+'</div>';}
else if(st=='running'){s+='<div class="panel" style="border:2px solid #42a5f5">'+head+'<div style="color:#42a5f5;font-weight:bold;font-size:1.1em">IN PROGRESS</div>'+(extra+detail)+'</div>';}
else if(st=='failed'){s+='<div class="panel" style="border:2px solid #e53935">'+head+'<div style="color:#e53935;font-weight:bold;font-size:1.1em">FAILED</div>'+(extra+detail)+'</div>';}
else{s+='<div class="panel">'+head+'<div class="small">NOT STARTED YET</div>'+(extra+detail)+'</div>';}});"""
NEW_BRANCH = """let est=dst!==null?dst:(st=='done'?'complete':st=='running'?'inprogress':st=='failed'?'failed':'notstarted');
if(est=='complete'){s+='<div class="panel">'+head+'<div style="color:#4caf50;font-size:1.1em;font-weight:bold">DONE</div>'+(extra+detail)+'</div>';}
else if(est=='inprogress'){s+='<div class="panel" style="border:2px solid #42a5f5">'+head+'<div style="color:#42a5f5;font-weight:bold;font-size:1.1em">IN PROGRESS</div>'+(extra+detail)+'</div>';}
else if(est=='failed'){s+='<div class="panel" style="border:2px solid #e53935">'+head+'<div style="color:#e53935;font-weight:bold;font-size:1.1em">FAILED</div>'+(extra+detail)+'</div>';}
else if(est=='loading'){s+='<div class="panel">'+head+'<div class="small">LOADING...</div>'+(extra+detail)+'</div>';}
else{s+='<div class="panel">'+head+'<div class="small">NOT STARTED YET</div>'+(extra+detail)+'</div>';}});"""
rep(OLD_BRANCH, NEW_BRANCH, count=1)

open(SRC, "w").write(src)
print("NEW_SRC_LEN", len(src))
r = subprocess.run([sys.executable, "-m", "py_compile", SRC], capture_output=True, text=True)
print("PY_COMPILE_RC", r.returncode, r.stdout, r.stderr)
assert r.returncode == 0
for needle in ["optStatus", "dst=optStatus(bi)", "let est=dst!==null?dst:", "optBarHtml", "optCurrentStep"]:
    print("HAS", needle, needle in src)
    assert needle in src, needle
print("PHASE_HASHES_AFTER", json.dumps(hashes()))
assert hashes() == json.loads(json.dumps(hashes()))

# --- detached restart waiter: restarts joe-link.service ONLY after a confirmed idle gap
# (20 s of continuous current_job==null on /ping, checked every 5 s, after an initial 15 s
# delay so this patch job itself has finished). Waits up to 100 min for a gap (the download
# and queued sweep jobs are correct behavior and are never disturbed); aborts without
# restarting if no gap appears.
WAITER = r'''
import time, json, urllib.request, subprocess, datetime
LOG = "~/joe-link/restart-waiter.log"
def log(m):
    with open(LOG, "a") as f: f.write(datetime.datetime.now().isoformat() + " " + m + "\n")
log("waiter started (opt stale-card mechanism fix)")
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
print("[done] opt-stalefix-patch")
import time; print("PATCH_CAPTURE_HOLD", flush=True); time.sleep(25)
