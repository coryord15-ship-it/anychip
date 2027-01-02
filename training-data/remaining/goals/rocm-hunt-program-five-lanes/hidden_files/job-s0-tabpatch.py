#!/usr/bin/env python3
"""Hunt Step 0: add six tabs (HUNT PLAN, FUZZ, LIBRARIES, ROCBLAS PICKS,
TRUNK FORMAT, UPSTREAM DIFF) to the watch page, following the HIP/SURVEY
pattern: one generic _hunt_data(key) + /hunt/<key> route + one generic JS
renderer + one phases JSON per tab under ~/joe-link/hunt-<key>-phases.json.
Backs up source, exact-match patches only, py_compile check with restore on
failure, then an idle-waiter restarts the service only at a confirmed idle gap."""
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

# 1. tab buttons
REPS.append((
 '<button class="tab" id="tabSurvey">SURVEY</button>',
 '<button class="tab" id="tabSurvey">SURVEY</button>'
 '<button class="tab" id="tabHuntPlan">HUNT PLAN</button>'
 '<button class="tab" id="tabHuntFuzz">FUZZ</button>'
 '<button class="tab" id="tabHuntLibs">LIBRARIES</button>'
 '<button class="tab" id="tabHuntPicks">ROCBLAS PICKS</button>'
 '<button class="tab" id="tabHuntTrunk">TRUNK FORMAT</button>'
 '<button class="tab" id="tabHuntDiff">UPSTREAM DIFF</button>'))
# 2. page divs
REPS.append((
 f'<div id="pageSurvey" style="display:none"><div id="survey">loading{ELL}</div></div>',
 f'<div id="pageSurvey" style="display:none"><div id="survey">loading{ELL}</div></div>\n'
 f'<div id="pageHuntPlan" style="display:none"><div id="hunt-plan">loading{ELL}</div></div>\n'
 f'<div id="pageHuntFuzz" style="display:none"><div id="hunt-fuzz">loading{ELL}</div></div>\n'
 f'<div id="pageHuntLibs" style="display:none"><div id="hunt-libs">loading{ELL}</div></div>\n'
 f'<div id="pageHuntPicks" style="display:none"><div id="hunt-picks">loading{ELL}</div></div>\n'
 f'<div id="pageHuntTrunk" style="display:none"><div id="hunt-trunk">loading{ELL}</div></div>\n'
 f'<div id="pageHuntDiff" style="display:none"><div id="hunt-diff">loading{ELL}</div></div>'))
# 3. show() display lines
_disp = ""
for cap in ["Plan", "Fuzz", "Libs", "Picks", "Trunk", "Diff"]:
    _disp += f"\ndocument.getElementById('pageHunt{cap}').style.display=t=='hunt{cap.lower()}'?'block':'none';"
REPS.append((
 "document.getElementById('pageSurvey').style.display=t=='survey'?'block':'none';",
 "document.getElementById('pageSurvey').style.display=t=='survey'?'block':'none';" + _disp))
# 4. show() className lines
_cls = ""
for cap in ["Plan", "Fuzz", "Libs", "Picks", "Trunk", "Diff"]:
    _cls += f"\ndocument.getElementById('tabHunt{cap}').className='tab'+(t=='hunt{cap.lower()}'?' on':'');"
REPS.append((
 "document.getElementById('tabSurvey').className='tab'+(t=='survey'?' on':'');",
 "document.getElementById('tabSurvey').className='tab'+(t=='survey'?' on':'');" + _cls))
# 5. show() tick call
REPS.append((
 "if(t=='hip') tickHip(); if(t=='survey') tickSurvey(); if(D) render();}",
 "if(t=='hip') tickHip(); if(t=='survey') tickSurvey(); if(t.indexOf('hunt')==0) tickHunt(t.slice(4)); if(D) render();}"))
# 6. onclick lines
_oc = ""
for cap in ["Plan", "Fuzz", "Libs", "Picks", "Trunk", "Diff"]:
    _oc += f"\ndocument.getElementById('tabHunt{cap}').onclick=()=>show('hunt{cap.lower()}');"
REPS.append((
 "document.getElementById('tabSurvey').onclick=()=>show('survey');",
 "document.getElementById('tabSurvey').onclick=()=>show('survey');" + _oc))

HUNT_JS = """
const HUNTKEYS=['plan','fuzz','libs','picks','trunk','diff'];
const HUNTLABELS={plan:'HUNT PLAN',fuzz:'FUZZ',libs:'LIBRARIES',picks:'ROCBLAS PICKS',trunk:'TRUNK FORMAT',diff:'UPSTREAM DIFF'};
let HD={};
function renderHunt(k){let el=document.getElementById('hunt-'+k); if(!el) return;
let D=HD[k];
if(!D){el.innerHTML='<div>loading...</div>'; return;}
let P=D.phases||{};
let s='';
s+='<div class="panel" style="border:2px solid #ffb300"><div style="font-size:1.3em;font-weight:bold">'+HUNTLABELS[k]+'</div>'
 +(P.headline?'<div style="font-size:1.1em">'+esc(P.headline)+'</div>':'')
 +(P.updated?'<div class="small">step list updated '+fmtT(P.updated)+'</div>':'')+'</div>';
if(D.current_job){s+='<div class="panel" style="border:2px solid #42a5f5"><div style="font-size:1.25em;font-weight:bold">RUNNING NOW: '+esc(D.current_job)+'</div></div>';}
else{s+='<div class="panel"><div style="font-size:1.25em;font-weight:bold">IDLE - between hunt jobs</div></div>';}
(D.bars||[]).forEach(b=>{s+='<div>'+esc(b.label)+' - '+esc(b.value)+bar(100*b.done/Math.max(1,b.total))+'</div>';});
let items=P.items||[];
let ndone=items.filter(i=>i.state=='done').length;
s+='<div class="panel"><div style="font-size:1.2em;font-weight:bold">STEPS: '+ndone+' / '+items.length+' DONE</div>'+bar(100*ndone/Math.max(1,items.length))+'</div>';
items.forEach((it,ix)=>{let st=it.state||'pending'; let head='<div style="font-size:1.25em;font-weight:bold">Step '+(ix+1)+' - '+esc(it.name)+'</div>';
if(st=='done'){s+='<div class="panel">'+head+'<div style="color:#4caf50;font-size:1.1em;font-weight:bold">DONE</div>'+(it.note?'<div>'+esc(it.note)+'</div>':'')+'</div>';}
else if(st=='running'){s+='<div class="panel" style="border:2px solid #42a5f5">'+head+'<div style="color:#42a5f5;font-weight:bold;font-size:1.1em">IN PROGRESS</div>'+(it.note?'<div>'+esc(it.note)+'</div>':'')+'</div>';}
else if(st=='failed'){s+='<div class="panel" style="border:2px solid #e53935">'+head+'<div style="color:#e53935;font-weight:bold;font-size:1.1em">FAILED</div>'+(it.note?'<div>'+esc(it.note)+'</div>':'')+'</div>';}
else{s+='<div class="panel">'+head+'<div class="small">NOT STARTED YET</div>'+(it.note?'<div>'+esc(it.note)+'</div>':'')+'</div>';}});
s+='<h3>RECENT HUNT RUNS</h3>';
let runs=D.runs||[];
s+= runs.length ? runs.map(r=>'<div>'+esc(r.job_id)+' - '+esc(r.state)+(r.finished?' - finished '+fmtT(r.finished):'')+'</div>').join('') : '<div class="small">none yet</div>';
s+='<h3>LIVE LOG</h3><pre>'+esc(D.log_tail||'(no job running)')+'</pre>';
el.innerHTML=s;}
async function tickHunt(k){try{HD[k]=await (await fetch('/hunt/'+k)).json(); if(TAB=='hunt'+k) renderHunt(k);}catch(e){}}
setInterval(()=>{if(TAB.indexOf('hunt')==0) tickHunt(TAB.slice(4));}, 3000);
HUNTKEYS.forEach(k=>tickHunt(k));
"""
# 7. JS block appended after the survey tick block
REPS.append((
 "setInterval(()=>{if(TAB=='survey') tickSurvey();}, 3000);",
 "setInterval(()=>{if(TAB=='survey') tickSurvey();}, 3000);\n" + HUNT_JS))

HUNT_FN = '''

def _hunt_data(key):
    """Hunt-program tab readout for /hunt/<key>: live job state (same
    machinery as /watch-data) + the lane step checklist from
    ~/joe-link/hunt-<key>-phases.json."""
    if key not in ("plan", "fuzz", "libs", "picks", "trunk", "diff"):
        return {"error": "unknown hunt tab"}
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
        with open(os.path.expanduser("~/joe-link/hunt-" + key + "-phases.json")) as f:
            phases = json.load(f)
    except Exception:
        phases = {}
    tag = "hunt-" if key == "plan" else "hunt-" + key
    runs = [h for h in _history if tag in str(h.get("job_id", ""))]
    return {"current_job": _current["job_id"], "bars": bars,
            "log_tail": log_tail, "phases": phases, "runs": runs,
            "server_time": datetime.now().isoformat()}

'''
# 8. python data function
REPS.append(("class H(BaseHTTPRequestHandler):", HUNT_FN + "\nclass H(BaseHTTPRequestHandler):"))
# 9. route
REPS.append((
 '        if path == "/survey":\n            return self._json(_survey_data())',
 '        if path == "/survey":\n            return self._json(_survey_data())\n        if path.startswith("/hunt/"):\n            return self._json(_hunt_data(path[6:]))'))

for i, (old, new) in enumerate(REPS):
    n = src.count(old)
    if n != 1:
        out(f"PATCH FAIL rep {i}: found {n} occurrences (need exactly 1). ABORT, no write.")
        raise SystemExit(3)
    src = src.replace(old, new)
hb(f"all {len(REPS)} patches matched exactly once; len {orig_len} -> {len(src)}")

bak = F + ".bak-20261214-hunt-tabs"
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

NOW = time.strftime("%Y-%m-%dT%H:%M:%S")
def items(*pairs):
    return [{"name": n, "state": s, "note": t} for (n, s, t) in pairs]

PHASES = {
"plan": {
 "headline": "The ROCm hunt: five lanes across the whole stack - instruction fuzzing, unaudited libraries, rocBLAS pick tables, a trunk-vs-expert format, and the upstream bug map. Serial, one job at a time, interleaved A/B discipline, verified wins installed as the running default.",
 "updated": NOW,
 "items": items(
  ("Step 0 - plan written, all six tabs live", "running", "Plan file hunt-plan.md written; tabs HUNT PLAN / FUZZ / LIBRARIES / ROCBLAS PICKS / TRUNK FORMAT / UPSTREAM DIFF built from the HIP/SURVEY pattern."),
  ("Lane 3 - ROCBLAS PICKS: sweep rocBLAS's own Tensile tables on the 9070 XT", "pending", "Runs first - closest to the finished survey work."),
  ("Lane 1 - FUZZ: instruction-set fuzzing on all three cards", "pending", "Hunting silent wrong-math in the vector / dot / conversion families."),
  ("Lane 2 - LIBRARIES: audit hipFFT, hipSOLVER, rocSPARSE, MIOpen, rocRAND", "pending", "Presence, a real call, and a CPU-reference grade - per library, per card."),
  ("Lane 5 - UPSTREAM DIFF: ROCm 7.2.4 vs newer upstream, known-live bug map", "pending", "Desk work; interleaves between box jobs, box stays serial."),
  ("Lane 4 - TRUNK FORMAT: trunk-vs-expert mixed format for Qwen4-35B-A3B", "pending", "Heaviest lane, runs last. Perplexity + agreement + a long-task check."),
  ("Program closeout - all five records final, every verdict reported", "pending", ""))},
"picks": {
 "headline": "Sweeping rocBLAS's own Tensile pick tables on the 9070 XT (gfx1201) the way the survey swept hipBLASLt's: trace the picks, force-measure the alternatives, interleaved A/B for any challenger, FP64 grades. Verified winners get installed as the running default (side override, stock untouched).",
 "updated": NOW,
 "items": items(
  ("Recon: rocBLAS Tensile inventory for gfx1201 + steering mechanism", "pending", "Paths, sizes, format, rocBLAS version - and what pick-steering / override mechanism exists, recorded verbatim."),
  ("Trace: default solution index at each target shape", "pending", "Torch rocBLAS-path shapes + llama.cpp shapes, via rocBLAS logging / bench caller."),
  ("Baseline: default picks timed (interleaved) + FP64 grade", "pending", "The numbers every challenger has to beat, same-session."),
  ("Sweep: force-measure alternative solutions per shape", "pending", "Sequential sweep = candidate generation only, never a verdict (the drift lesson)."),
  ("A/B confirmation: challengers vs default, interleaved", "pending", "A sequential-sweep win is not a win until same-session A/B says so."),
  ("Grade: FP64-anchor correctness of every A/B winner", "pending", ""),
  ("Install: verified winners as the running default", "pending", "Side override, stock untouched and recoverable; verified in place that a default caller lands on the winner."),
  ("Record + verdict", "pending", "record-lane3-rocblas-picks.md stands alone."))},
"fuzz": {
 "headline": "Fuzzing the vector, dot, and conversion instruction families on all three cards against a scalar CPU reference - hunting silent wrong-math like dot4-zeros (5700 XT) and the unsigned dot (9070 XT). A card never grades its own homework. Every hit needs a minimal repro + a second confirming run.",
 "updated": NOW,
 "items": items(
  ("Harness: generator + scalar reference + name-assert, smoke-proven", "pending", "No fuzz number counts until the harness proves itself on a known-good op."),
  ("gfx1010: v_dot family - i8/u8 mixed-sign matrix", "pending", "Seed: dot4 returned all zeros on this card in the HIP goal."),
  ("gfx1010: SDWA variants + packed math", "pending", ""),
  ("gfx1010: conversion ops (FP8/FP16/BF16, rounding modes)", "pending", ""),
  ("gfx1201: v_dot family - full sign matrix", "pending", "Seed: v_dot4 runs unsigned x unsigned on this card (survey Workstream A)."),
  ("gfx1201: SDWA variants + packed math", "pending", ""),
  ("gfx1201: conversion ops (FP8/FP16/BF16, rounding modes)", "pending", ""),
  ("gfx1036 (iGPU): dot + conversion subset", "pending", "HSA_OVERRIDE_GFX_VERSION=10.3.6 in its own process only. Never the 35B, never a per-token path."),
  ("Edge corpus on all three cards", "pending", "Zeros, denormals, NaN/Inf patterns, sign extremes, scale boundaries."),
  ("Confirmation: minimal repro + second run for every anomaly", "pending", "Each hit classified: bug / documented behavior / harness error."),
  ("Record + verdict", "pending", "record-lane1-fuzz.md stands alone."))},
"libs": {
 "headline": "Auditing the ROCm libraries nobody has audited on these cards. Per library per arch: does it ship any data/code for the arch, does a representative call run, does it grade correct against a CPU reference. Absence is only claimed from quoted failure evidence - never absent-by-argument.",
 "updated": NOW,
 "items": items(
  ("Recon: versions + arch data/code inventory, all five libraries", "pending", "The hipBLASLt lesson: the absence underneath is the catch."),
  ("hipFFT on gfx1010 (5700 XT)", "pending", "Presence + representative FFT + CPU-reference grade."),
  ("hipFFT on gfx1201 (9070 XT)", "pending", "Presence + representative FFT + CPU-reference grade."),
  ("hipSOLVER on gfx1010", "pending", "Presence + representative solve + CPU-reference grade."),
  ("hipSOLVER on gfx1201", "pending", "Presence + representative solve + CPU-reference grade."),
  ("rocSPARSE on gfx1010", "pending", "Presence + representative SpMV + CPU-reference grade."),
  ("rocSPARSE on gfx1201", "pending", "Presence + representative SpMV + CPU-reference grade."),
  ("MIOpen on gfx1010", "pending", "Presence + representative convolution + CPU-reference grade."),
  ("MIOpen on gfx1201", "pending", "Presence + representative convolution + CPU-reference grade."),
  ("rocRAND on gfx1010", "pending", "Presence + representative generation + statistical sanity grade."),
  ("rocRAND on gfx1201", "pending", "Presence + representative generation + statistical sanity grade."),
  ("Record + verdict", "pending", "record-lane2-libraries.md stands alone."))},
"diff": {
 "headline": "Diffing ROCm 7.2.4 against newer upstream (hipBLASLt 1.5.0 / ROCm 10.2 + rocm-libraries staging) to map bugs already fixed upstream that are still LIVE on Cory's cards. Zinc's GSU corruption is entry #1 - this lane finds its siblings. Every claimed fix cites a source.",
 "updated": NOW,
 "items": items(
  ("Source inventory: versions/tags to diff + where the changelogs live", "pending", "7.2.4 -> hipBLASLt 1.5.0 / ROCm 10.2 + staging line."),
  ("hipBLASLt diff: known-fixed bug list", "pending", "GSU corruption entry verified against sources."),
  ("rocBLAS + hipBLAS diff: known-fixed bug list", "pending", "GEMM paths Cory actually runs."),
  ("Compiler / runtime diff: LLVM AMDGPU + HIP runtime", "pending", "Fixes touching the dot family, SDWA, conversions - the Lane 1 families."),
  ("Triage: fixes mapped to his cards, severity-ranked live list", "pending", "gfx1010 / gfx1201 / gfx1036 x the libraries he runs."),
  ("Probe 1: top suspect on his 7.2.4 stack", "pending", "Reproduced or not - either way, recorded."),
  ("Probe 2: next suspects", "pending", ""),
  ("Record + verdict: the live-bug map", "pending", "record-lane5-upstream-diff.md stands alone."))},
"trunk": {
 "headline": "Building a trunk-vs-expert mixed format for Qwen4-35B-A3B: trunk tensors (attention q/k/v/o, delta-net projections, shared expert) at high grade, hyper-connection mixers at FP16, routed experts cheap. Graded by perplexity + agreement AND a long-task check - perplexity does not catch trunk damage (the article's central warning).",
 "updated": NOW,
 "items": items(
  ("Artifact inventory + tensor-class map of the 35B", "pending", "Do the campaign Q8_0 / F16 artifacts + authkit survive (sizes verified)? Attention, delta-net, shared expert, hyper-connection mixers, routed experts."),
  ("Baselines: champion config re-confirmed + campaign C1-C4 pulled in", "pending", "Stock UD-Q4_K_M on the same scale as the campaign numbers."),
  ("Build: mixed file v1 via the authkit pipeline", "pending", "Trunk in f16_e4m11 (B8-X2 if the pipeline fits it better), mixers FP16, experts in the cheap authenticated format."),
  ("Grade: perplexity + agreement in the spill configs", "pending", "Vs baselines, same protocol as the campaign."),
  ("Long-task check vs the champion config", "pending", "Token efficiency (output tokens for the same work) + coherence over a long horizon."),
  ("Compare: vs pure formats + vs split-personality", "pending", "Different split axis - trunk/expert, not resident/traveling. Stated plainly either way."),
  ("Record + verdict", "pending", "record-lane4-trunk-format.md stands alone."))},
}
for key, ph in PHASES.items():
    with open(f"{HOME}/joe-link/hunt-{key}-phases.json", "w") as f:
        json.dump(ph, f, indent=1)
    out(f"hunt-{key}-phases.json written ({len(ph['items'])} items)")

WAITER = f"{HOME}/joe-link/hunt_restart_waiter.py"
waiter_src = '''import json, subprocess, time, urllib.request
LOG = "~/joe-link/hunt_restart.log"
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
out("HUNT TABPATCH DONE")
