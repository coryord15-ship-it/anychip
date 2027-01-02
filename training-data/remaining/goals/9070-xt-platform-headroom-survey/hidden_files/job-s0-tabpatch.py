#!/usr/bin/env python3
"""Survey STEP 0: add SURVEY tab to the watch page, following the HIP tab pattern.
Backs up source, applies exact-match patches, py_compile-checks, writes
survey-phases.json, then launches an idle-waiter that restarts joe-link.service
only after 3 consecutive idle pings (never while any job runs)."""
import json, os, subprocess, time
os.nice(10)
HOME = "~"
F = f"{HOME}/joe-link/joe-link-linux.py"
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")

src = open(F).read()
orig_len = len(src)

ELL = "\u2026"
REPS = []
REPS.append((
 '<div><button class="tab on" id="tabHip">HIP KERNEL</button><button class="tab" id="tabJobs">JOBS</button><button class="tab" id="tabMon">MONITOR</button></div>',
 '<div><button class="tab on" id="tabHip">HIP KERNEL</button><button class="tab" id="tabSurvey">SURVEY</button><button class="tab" id="tabJobs">JOBS</button><button class="tab" id="tabMon">MONITOR</button></div>'))
REPS.append((
 f'<div id="pageHip"><div id="hip">loading{ELL}</div></div>',
 f'<div id="pageHip"><div id="hip">loading{ELL}</div></div>\n<div id="pageSurvey" style="display:none"><div id="survey">loading{ELL}</div></div>'))
REPS.append((
 "document.getElementById('pageHip').style.display=t=='hip'?'block':'none';",
 "document.getElementById('pageHip').style.display=t=='hip'?'block':'none';\ndocument.getElementById('pageSurvey').style.display=t=='survey'?'block':'none';"))
REPS.append((
 "document.getElementById('tabHip').className='tab'+(t=='hip'?' on':'');",
 "document.getElementById('tabHip').className='tab'+(t=='hip'?' on':'');\ndocument.getElementById('tabSurvey').className='tab'+(t=='survey'?' on':'');"))
REPS.append((
 "if(t=='hip') tickHip(); if(D) render();}",
 "if(t=='hip') tickHip(); if(t=='survey') tickSurvey(); if(D) render();}"))
REPS.append((
 "document.getElementById('tabHip').onclick=()=>show('hip');",
 "document.getElementById('tabHip').onclick=()=>show('hip');\ndocument.getElementById('tabSurvey').onclick=()=>show('survey');"))

SURVEY_JS = """
let SV=null;
function renderSurvey(){let el=document.getElementById('survey'); if(!el) return;
if(!SV){el.innerHTML='<div>loading""" + ELL + """</div>'; return;}
let s='';
let P=SV.phases||{};
s+='<div class="panel" style="border:2px solid #ffb300"><div style="font-size:1.3em;font-weight:bold">SURVEY \\u2014 9070 XT platform headroom</div>'
 +(P.headline?'<div style="font-size:1.1em">'+esc(P.headline)+'</div>':'')
 +(P.updated?'<div class="small">phase notes updated '+fmtT(P.updated)+'</div>':'')+'</div>';
if(SV.current_job){s+='<div class="panel" style="border:2px solid #42a5f5"><div style="font-size:1.25em;font-weight:bold">RUNNING NOW: '+esc(SV.current_job)+'</div></div>';}
else{s+='<div class="panel"><div style="font-size:1.25em;font-weight:bold">IDLE \\u2014 between survey jobs</div></div>';}
(SV.bars||[]).forEach(b=>{s+='<div>'+esc(b.label)+' \\u2014 '+esc(b.value)+bar(100*b.done/Math.max(1,b.total))+'</div>';});
(P.items||[]).forEach(it=>{
if(it.state=='done'){s+='<div class="panel"><div style="font-size:1.3em;font-weight:bold">'+esc(it.name)+'</div><div style="color:#4caf50;font-size:1.1em;font-weight:bold">DONE</div>'+(it.note?'<div>'+esc(it.note)+'</div>':'')+'</div>';}
else if(it.state=='running'){s+='<div class="panel" style="border:2px solid #42a5f5"><div style="font-size:1.3em;font-weight:bold">'+esc(it.name)+'</div><div style="color:#42a5f5;font-weight:bold;font-size:1.1em">IN PROGRESS</div>'+(it.note?'<div>'+esc(it.note)+'</div>':'')+'</div>';}
else{s+='<div class="panel"><div style="font-size:1.3em;font-weight:bold">'+esc(it.name)+'</div><div class="small">NOT STARTED YET</div>'+(it.note?'<div>'+esc(it.note)+'</div>':'')+'</div>';}});
s+='<h3>RECENT SURVEY RUNS</h3>';
let runs=SV.runs||[];
s+= runs.length ? runs.map(r=>'<div>'+esc(r.job_id)+' \\u2014 '+esc(r.state)+(r.finished?' \\u2014 finished '+fmtT(r.finished):'')+'</div>').join('') : '<div class="small">none yet</div>';
s+='<h3>LIVE LOG</h3><pre>'+esc(SV.log_tail||'(no job running)')+'</pre>';
el.innerHTML=s;}
async function tickSurvey(){try{SV=await (await fetch('/survey')).json(); if(TAB=='survey') renderSurvey();}catch(e){}}
setInterval(()=>{if(TAB=='survey') tickSurvey();}, 3000);
"""
REPS.append((
 "async function tickHip(){try{HP=await (await fetch('/hip')).json(); if(TAB=='hip') renderHip();}catch(e){}}\nsetInterval(()=>{if(TAB=='hip') tickHip();}, 3000);\ntickHip();",
 "async function tickHip(){try{HP=await (await fetch('/hip')).json(); if(TAB=='hip') renderHip();}catch(e){}}\nsetInterval(()=>{if(TAB=='hip') tickHip();}, 3000);\ntickHip();\n" + SURVEY_JS))

SURVEY_FN = '''

def _survey_data():
    """Survey series readout for /survey: live job state (same machinery
    as /watch-data) + phase checklist from ~/joe-link/survey-phases.json."""
    bars = []
    log_tail = ""
    if _current["job_id"]:
        try:
            with open(os.path.join(JOBS_DIR, _current["job_id"], "output.txt")) as f:
                txt = f.read()
            bars = _progress_bars(txt)
            log_tail = txt[-4000:]
        except Exception:
            bars = []
    phases = {}
    try:
        with open(os.path.expanduser("~/joe-link/survey-phases.json")) as f:
            phases = json.load(f)
    except Exception:
        phases = {}
    runs = [h for h in _history if "survey" in str(h.get("job_id", ""))]
    return {"current_job": _current["job_id"], "bars": bars,
            "log_tail": log_tail, "phases": phases, "runs": runs,
            "server_time": datetime.now().isoformat()}

'''
REPS.append(("class H(BaseHTTPRequestHandler):", SURVEY_FN + "\nclass H(BaseHTTPRequestHandler):"))
REPS.append((
 '        if path == "/hip":\n            return self._json(_hip_data())',
 '        if path == "/hip":\n            return self._json(_hip_data())\n        if path == "/survey":\n            return self._json(_survey_data())'))

for i, (old, new) in enumerate(REPS):
    n = src.count(old)
    if n != 1:
        out(f"PATCH FAIL rep {i}: found {n} occurrences (need exactly 1). ABORT, no write.")
        raise SystemExit(3)
    src = src.replace(old, new)
hb(f"all {len(REPS)} patches matched exactly once; len {orig_len} -> {len(src)}")

bak = F + ".bak-20261213-survey-tab"
with open(bak, "w") as f:
    f.write(open(F).read())
with open(F, "w") as f:
    f.write(src)
r = subprocess.run(["python3", "-m", "py_compile", F], capture_output=True, text=True)
out("py_compile rc=" + str(r.returncode) + " " + (r.stderr or "")[-300:])
if r.returncode != 0:
    subprocess.run(["cp", bak, F])
    out("COMPILE FAILED - restored backup. ABORT.")
    raise SystemExit(4)
out("backup at " + bak)

phases = {
 "headline": "Headroom survey for the equipment people actually use: the RX 9070 XT, the 9900X3D, system RAM, and the iGPU. Same discipline as the HIP series: same-session interleaved A/B, FP64 anchor grades, honest verdicts either way. Verified improvements get installed as the running default.",
 "updated": time.strftime("%Y-%m-%dT%H:%M:%S"),
 "items": [
  {"name": "A \u2014 9070 packed-kernel headroom probe", "state": "running",
   "note": "B8-X2-style packed decode kernel on gfx1201 vs ggml Q8_0 and the hipBLASLt FP16 carrier, decode shapes, real Qwen2.5-3B layer-17 tensors."},
  {"name": "B \u2014 PyTorch transposed pick-table audit", "state": "pending",
   "note": "The Dec 11 bypass fixed hipBLASLt's NN table; torch GEMMs arrive transposed and hit a table nobody has audited. A provably bad pick gets an installed override, proven inside torch."},
  {"name": "C+D \u2014 system-RAM spill tuning", "state": "pending",
   "note": "Deliberately spilled llama.cpp on the 9070: offload counts, pinned vs pageable staging, the marshaling-yard staging-buffer prototype, and 9900X3D thread/NUMA settings in the spill path."},
  {"name": "E \u2014 iGPU bounded role survey", "state": "pending",
   "note": "Roles outside the per-token path only, using zero-copy shared memory: staging, embedding lookup, grading help. Never in the token path, never the 35B."}
 ]}
with open(f"{HOME}/joe-link/survey-phases.json", "w") as f:
    json.dump(phases, f, indent=1)
out("survey-phases.json written")

WAITER = f"{HOME}/joe-link/survey_restart_waiter.py"
waiter_src = '''import json, subprocess, time, urllib.request
LOG = "~/joe-link/survey_restart.log"
def log(m):
    try:
        with open(LOG, "a") as f: f.write(m + "\\n")
    except Exception: pass
def cur_job():
    try:
        with urllib.request.urlopen("http://127.0.0.1:8799/ping", timeout=5) as r:
            return json.loads(r.read().decode()).get("current_job")
    except Exception:
        return "unknown"
log("waiter start")
time.sleep(15)
nulls = 0
deadline = time.time() + 7200
fired = False
while time.time() < deadline:
    cj = cur_job()
    if cj is None:
        nulls += 1
        if nulls >= 3:
            fired = True
            break
    else:
        nulls = 0
    time.sleep(4)
if not fired:
    log("waiter gave up: agent never idle")
else:
    log("agent idle; handing restart to systemd-run")
    p = subprocess.run(["systemd-run", "--user", "--on-active=3",
                        "/usr/bin/systemctl", "--user", "restart",
                        "joe-link.service"], capture_output=True, text=True)
    log("systemd-run rc=%s out=%s err=%s" % (p.returncode, p.stdout.strip()[-200:], p.stderr.strip()[-200:]))
    if p.returncode != 0:
        p2 = subprocess.run(["systemctl", "--user", "restart", "joe-link.service"],
                            capture_output=True, text=True)
        log("direct restart rc=%s err=%s" % (p2.returncode, p2.stderr.strip()[-200:]))
log("waiter done")
'''
with open(WAITER, "w") as f:
    f.write(waiter_src)
p = subprocess.Popen(["python3", WAITER], start_new_session=True,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
out(f"waiter launched pid={p.pid} (restarts service only at a confirmed idle gap)")
out("TABPATCH DONE")
