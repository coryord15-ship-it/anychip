import shutil, subprocess, sys, os, hashlib, datetime, json

SRC = "~/joe-link/joe-link-linux.py"
ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
BAK = SRC + ".bak-" + ts + "-opt-progress-bars"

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
    assert n == count, f"anchor count {n} != {count} for: {old[:80]!r}"
    src = src.replace(old, new)

# --- C first: branch note expressions -> (extra+detail), 4 occurrences in renderOpt item branches
NOTE_EXPR = "(it.note?'<div>'+esc(it.note)+'</div>':'')"
rep(NOTE_EXPR, "(extra+detail)", count=4)

# --- A: helpers after OPTLABELS / before let OD={};
HELPERS = r"""let OD={};
// OPT progress bars (Dec 14 fix): counting rule -- a step counts as FINISHED when its state is
// 'done' OR 'failed' (a failed step is finished work: the build moved past it; it is not a success,
// so the bar text also breaks out the done/failed counts separately). Bars are computed live,
// client-side, from the same /opt/<key> phase data each build's own tab uses -- no hand-written counts.
function optCounts(items){let d=0,f=0;(items||[]).forEach(i=>{if(i.state=='done')d++;else if(i.state=='failed')f++;});return{done:d,failed:f,finished:d+f,total:(items||[]).length};}
function optBarHtml(items){let c=optCounts(items);let txt=c.finished+' of '+c.total+' steps finished ('+c.done+' done'+(c.failed?', '+c.failed+' failed':'')+')';return '<div class="optbar"><div style="font-size:1.1em;font-weight:bold">'+txt+'</div>'+bar(100*c.finished/Math.max(1,c.total))+'</div>';}
function optCurrentStep(items){let r=(items||[]).find(i=>i.state=='running');if(r)return r.name;let n=(items||[]).find(i=>i.state!='done'&&i.state!='failed');if(n)return n.name;return 'complete';}
function optRollupKey(it){let m=String((it&&it.name)||'').match(/^Build ([1-6])\b/);if(!m)return null;return ['','llama','hollow','trunkmix','lib9070','sweep','power'][parseInt(m[1],10)];}
"""
rep("let OD={};\n", HELPERS, count=1)

# --- B: own-tab STEPS panel -> same live bar helper (finished = done + failed)
OLD_STEPS = """let ndone=items.filter(i=>i.state=='done').length;
s+='<div class="panel"><div style="font-size:1.2em;font-weight:bold">STEPS: '+ndone+' / '+items.length+' DONE</div>'+bar(100*ndone/Math.max(1,items.length))+'</div>';"""
NEW_STEPS = """s+='<div class="panel"><div style="font-size:1.2em;font-weight:bold">PROGRESS</div>'+optBarHtml(items)+'</div>';"""
rep(OLD_STEPS, NEW_STEPS, count=1)

# --- C2: per-item detail/extra computation right after the head line in items.forEach
OLD_HEAD = "items.forEach((it,ix)=>{let st=it.state||'pending'; let head='<div style=\"font-size:1.25em;font-weight:bold\">Step '+(ix+1)+' - '+esc(it.name)+'</div>';"
NEW_HEAD = OLD_HEAD + """
let detail=(it.note?'<div>'+esc(it.note)+'</div>':''); let extra='';
if(k=='plan'){let bk=optRollupKey(it); if(bk){let bd=OD[bk]; if(bd&&bd.phases){let bi=bd.phases.items||[]; extra=optBarHtml(bi); detail='<div>Current step: '+esc(optCurrentStep(bi))+'</div>';} else {detail='<div class="small">Current step: loading...</div>';}}}"""
rep(OLD_HEAD, NEW_HEAD, count=1)

# --- D: rollup stays live: refresh every opt key while on the plan tab; re-render rollup when build data lands
OLD_TICK = """async function tickOpt(k){try{OD[k]=await (await fetch('/opt/'+k)).json(); if(TAB=='opt'+k) renderOpt(k);}catch(e){}}
setInterval(()=>{if(TAB.indexOf('opt')==0) tickOpt(TAB.slice(3));}, 3000);"""
NEW_TICK = """async function tickOpt(k){try{OD[k]=await (await fetch('/opt/'+k)).json(); if(TAB=='opt'+k) renderOpt(k); if(TAB=='optplan'&&k!='plan') renderOpt('plan');}catch(e){}}
setInterval(()=>{if(TAB=='optplan'){OPTKEYS.forEach(k=>tickOpt(k));}else if(TAB.indexOf('opt')==0) tickOpt(TAB.slice(3));}, 3000);"""
rep(OLD_TICK, NEW_TICK, count=1)

open(SRC, "w").write(src)
print("NEW_SRC_LEN", len(src))
r = subprocess.run([sys.executable, "-m", "py_compile", SRC], capture_output=True, text=True)
print("PY_COMPILE_RC", r.returncode, r.stdout, r.stderr)
assert r.returncode == 0
for needle in ["optBarHtml", "optCounts", "optCurrentStep", "optRollupKey", "Current step: ", "of '+c.total+' steps finished"]:
    print("HAS", needle, needle in src)
print("PHASE_HASHES_AFTER", json.dumps(hashes()))

# --- detached restart waiter: restarts joe-link.service ONLY after a confirmed idle gap
# (20 s of continuous current_job==null on /ping, checked every 5 s, after an initial 15 s delay
# so this patch job itself has finished). Aborts without restarting if no gap within 30 min.
WAITER = r'''
import time, json, urllib.request, subprocess, datetime
LOG = "~/joe-link/restart-waiter.log"
def log(m):
    with open(LOG, "a") as f: f.write(datetime.datetime.now().isoformat() + " " + m + "\n")
log("waiter started (opt progress bars fix)")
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
print("[done] opt-watchfix-patch")
