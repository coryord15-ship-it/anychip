import hashlib, os, shutil, subprocess, sys

P = "~/joe-link/joe-link-linux.py"
BAK = P + ".bak-livetest"
EXPECTED_SHA = "d2e3955553f781546f26253cbc1e8322da20b39ad857cf5872aa61f0f9644dd7"

src = open(P).read()
sha = hashlib.sha256(src.encode()).hexdigest()
print("FOUND_SHA", sha, "SIZE", len(src))
if sha != EXPECTED_SHA:
    print("ABORT: file changed since it was read; not editing")
    sys.exit(0)
if os.path.exists(BAK):
    print("ABORT: backup .bak-livetest already exists; not editing")
    sys.exit(0)

SERVER_FN = r'''_LIVE_DEVICES = ("gfx1201", "gfx1010", "cpu")
_LIVE_CAND_KEY = {"gfx1201": "gfx1201", "gfx1010": "gfx1010",
                  "cpu": "9900X3D"}
_LIVE_EXEMPT = ("gfx1036", "cpu+igpu9900")


def _live_numbers(lt):
    # Tolerant scalar harvest from a live_test object: every scalar
    # field besides phase/verdict/note becomes a {"k", "v"} pair, so
    # whatever numbers the campaign records (ppl, deltas, tok/s, ...)
    # show on the page without this code needing to know their names.
    out = []
    if not isinstance(lt, dict):
        return out
    for k, v in lt.items():
        if k in ("phase", "verdict", "note"):
            continue
        if isinstance(v, bool):
            out.append({"k": str(k), "v": "yes" if v else "no"})
        elif isinstance(v, (int, float)):
            out.append({"k": str(k), "v": v})
        elif isinstance(v, str) and len(v) <= 60:
            out.append({"k": str(k), "v": v})
    return out


def _livetest_data():
    # LIVE TEST tab payload: per-candidate authentication verdicts,
    # read from the live_test objects the auth campaign adds to
    # profiles/candidates.json as blocks land. Read-only consumer of
    # campaign files; anything missing/corrupt degrades to NOT RUN
    # YET rows -- never an error. Devices gfx1036 and cpu+igpu9900
    # are EXEMPT by Cory's ruling (Dec 12) and render as one line
    # each; live_test entries with phase "spillover" (any device)
    # collect into the Phase 2 list.
    cands = _grid_candidates()
    act = _activity() or {}
    astate = str(act.get("state") or "")
    active_id = None
    raw_dev = str(act.get("device") or "")
    for did in ("gfx1201", "gfx1010", "gfx1036", "cpu+igpu9900", "cpu"):
        if did in raw_dev:
            active_id = did
            break
    run_tokens = []
    run_prog = None
    if astate == "running":
        wo = str(act.get("working_on") or "")
        run_tokens = [t.strip().lower()
                      for t in re.split(r"[\s\u2014\u2013()]+", wo) if t.strip()]
        pv = act.get("progress")
        if isinstance(pv, str) and pv.strip():
            run_prog = pv.strip()
        else:
            run_prog = _grid_elapsed(act.get("started"))
    devices = []
    spill = []
    for did in _LIVE_DEVICES:
        rows = cands.get(_LIVE_CAND_KEY[did]) or []
        out_rows = []
        for r in rows:
            lt = r.get("live_test")
            if not isinstance(lt, dict):
                lt = {}
            if str(lt.get("phase") or "") == "spillover":
                spill.append({"device": did, "label": _GRID_LABELS[did],
                              "name": r.get("name"), "spec": r.get("spec"),
                              "verdict": lt.get("verdict"),
                              "note": lt.get("note"),
                              "numbers": _live_numbers(lt)})
                continue
            verdict = lt.get("verdict")
            if verdict:
                state = ("authenticated" if verdict == "AUTHENTICATED"
                         else "failed" if verdict == "FAILED" else "other")
            elif (active_id == did and run_tokens and
                  (str(r.get("name") or "").lower() in run_tokens or
                   str(r.get("spec") or "").lower() in run_tokens)):
                state = "running"
            else:
                state = "not_run"
            out_rows.append({"name": r.get("name"), "spec": r.get("spec"),
                             "tf": r.get("tf"), "err": r.get("err"),
                             "route": r.get("route"), "state": state,
                             "verdict": verdict, "note": lt.get("note"),
                             "numbers": _live_numbers(lt),
                             "progress": run_prog if state == "running" else None})
        devices.append({"device": did, "label": _GRID_LABELS[did],
                        "short": _GRID_SHORT[did], "exempt": False,
                        "candidates": out_rows})
    for did in _LIVE_EXEMPT:
        rows = cands.get(did) or []
        note = None
        for r in rows:
            lt = r.get("live_test")
            if isinstance(lt, dict):
                if str(lt.get("phase") or "") == "spillover":
                    spill.append({"device": did, "label": _GRID_LABELS[did],
                                  "name": r.get("name"), "spec": r.get("spec"),
                                  "verdict": lt.get("verdict"),
                                  "note": lt.get("note"),
                                  "numbers": _live_numbers(lt)})
                elif note is None and lt.get("note"):
                    note = lt.get("note")
        devices.append({"device": did, "label": _GRID_LABELS[did],
                        "short": _GRID_SHORT[did], "exempt": True,
                        "note": note, "candidates": []})
    strip_act = None
    if astate in ("running", "done") and active_id:
        strip_act = {"state": astate, "device": active_id,
                     "device_label": _GRID_LABELS[active_id],
                     "working_on": str(act.get("working_on") or ""),
                     "progress": None, "elapsed": None}
        if astate == "running":
            pv = act.get("progress")
            if isinstance(pv, str) and pv.strip():
                strip_act["progress"] = pv.strip()
            else:
                strip_act["elapsed"] = _grid_elapsed(act.get("started"))
    live_active = active_id if active_id in _LIVE_DEVICES else "gfx1201"
    return {"active": live_active, "devices": devices,
            "spillover": spill, "activity": strip_act,
            "updated": datetime.now().isoformat()}'''

ROUTE_OLD = """        if path == \"/grid\":
            return self._json(_grid_types())
"""
ROUTE_NEW = """        if path == \"/grid\":
            return self._json(_grid_types())
        if path == \"/livetest\":
            return self._json(_livetest_data())
"""

JS_LIVE = '''let L=null; let LSEL=null; let LACT=null;
function liveSel(id){LSEL=id; renderLive();}
function liveNums(nums){ if(!nums||!nums.length) return '';
 return '<div style="font-size:1.1em">'+nums.map(n=>n.k+': '+(typeof n.v=='number'?(Math.round(n.v*10000)/10000):n.v)).join(' · ')+'</div>'; }
function renderLive(){let el=document.getElementById('live'); if(!el) return;
if(!L||!L.devices){el.innerHTML='<div>loading…</div>'; return;}
let s='';
let A=L.activity||null;
if(A&&A.state=='running'){let sub=A.progress?A.progress:(A.elapsed||'');
s+='<div class="panel" style="border:2px solid #ffb300"><div style="font-size:1.3em;font-weight:bold">WORKING ON: '+(A.device_label||'')+' — '+(A.working_on||'')+'</div>'+(sub?'<div style="font-size:1.15em">'+sub+'</div>':'')+'</div>';}
else if(A&&A.state=='done'){s+='<div class="panel" style="border:2px solid #ffb300"><div style="font-size:1.3em;font-weight:bold">LAST: '+(A.device_label||'')+' — '+(A.working_on||'')+' · finished</div></div>';}
else{s+='<div class="panel" style="border:2px solid #ffb300"><div style="font-size:1.3em;font-weight:bold">CURRENTLY: idle — between sessions</div></div>';}
let devs=L.devices||[];
let live=devs.filter(d=>!d.exempt);
let dev=null; live.forEach(d=>{if(d.device==LSEL) dev=d;});
if(!dev) dev=live[0];
s+='<div>';
live.forEach(d=>{let isLive=A&&A.state=='running'&&A.device==d.device;
s+='<button class="chip'+(dev&&d.device==dev.device?' on':'')+'" data-d="'+d.device+'" onclick="liveSel(this.dataset.d)">'+d.short+(isLive?' <span class="live">&#9679; LIVE</span>':'')+'</button>';});
s+='</div>';
if(dev){
let dn=dev.candidates.filter(c=>c.state=='authenticated'||c.state=='failed'||c.state=='other').length;
s+='<div class="panel"><h2>'+dev.label+' — '+dn+' / '+dev.candidates.length+' tested</h2>'+bar(dev.candidates.length?100*dn/dev.candidates.length:0,'#42a5f5')+'</div>';
dev.candidates.forEach(c=>{
let head='<div style="font-size:1.35em;font-weight:bold">'+(c.name||'')+'</div>';
if(c.state=='authenticated'){s+='<div class="panel">'+head+'<div style="color:#4caf50;font-size:1.1em;font-weight:bold">AUTHENTICATED</div>'+liveNums(c.numbers)+(c.note?'<div class="small">'+c.note+'</div>':'')+'</div>';}
else if(c.state=='failed'){s+='<div class="panel">'+head+'<div style="color:#ef5350;font-size:1.1em;font-weight:bold">FAILED</div>'+liveNums(c.numbers)+(c.note?'<div class="small">'+c.note+'</div>':'')+'</div>';}
else if(c.state=='running'){s+='<div class="panel" style="border:2px solid #42a5f5">'+head+'<div style="color:#42a5f5;font-weight:bold;font-size:1.1em">RUNNING</div>'+(c.progress?'<div>'+c.progress+'</div>':'')+'</div>';}
else if(c.state=='other'){s+='<div class="panel">'+head+'<div style="font-size:1.1em">'+(c.verdict||'')+'</div>'+liveNums(c.numbers)+(c.note?'<div class="small">'+c.note+'</div>':'')+'</div>';}
else{s+='<div class="panel">'+head+'<div class="small">NOT RUN YET</div></div>';}});
}
devs.filter(d=>d.exempt).forEach(d=>{
s+='<div class="panel"><div style="font-size:1.35em;font-weight:bold">'+d.label+'</div><div style="font-size:1.1em">EXEMPT BY RULING</div>'+(d.note?'<div class="small">'+d.note+'</div>':'')+'</div>';});
s+='<div class="panel" style="margin-top:16px"><h2>SPILLOVER — Qwen4 (configs C1–C4)</h2></div>';
let sp=L.spillover||[];
if(!sp.length){s+='<div class="panel"><div class="small">not started</div></div>';}
else{sp.forEach(e=>{
let col=e.verdict=='AUTHENTICATED'?'#4caf50':(e.verdict=='FAILED'?'#ef5350':'#eee');
s+='<div class="panel"><div style="font-size:1.35em;font-weight:bold">'+(e.name||'')+'</div><div style="font-size:1.1em">'+(e.label||'')+(e.verdict?' — <span style="color:'+col+';font-weight:bold">'+e.verdict+'</span>':'')+'</div>'+liveNums(e.numbers)+(e.note?'<div class="small">'+e.note+'</div>':'')+'</div>';});}
if(L.updated) s+='<div class="small">updated '+fmtT(L.updated)+'</div>';
el.innerHTML=s;}
async function tickLive(){try{let nl=await (await fetch('/livetest')).json();
if(nl&&nl.active!==LACT){LSEL=nl.active; LACT=nl.active;}
L=nl; if(LSEL==null&&L) LSEL=L.active;
if(TAB=='live') renderLive();}catch(e){}}
setInterval(()=>{if(TAB=='live') tickLive();}, 30000);
'''

PAIRS = [
    # server: new payload builder, inserted just before _now_id
    ("def _now_id(name):", SERVER_FN + "\n\n\ndef _now_id(name):"),
    # server: /livetest route after /grid
    (ROUTE_OLD, ROUTE_NEW),
    # page: LIVE TEST tab button after GRID
    ('<button class="tab" id="tabGrid">GRID</button></div>',
     '<button class="tab" id="tabGrid">GRID</button><button class="tab" id="tabLive">LIVE TEST</button></div>'),
    # page: LIVE panel after GRID panel
    ('<div id="pageGrid" style="display:none"><div id="grid">loading…</div></div>',
     '<div id="pageGrid" style="display:none"><div id="grid">loading…</div></div>\n<div id="pageLive" style="display:none"><div id="live">loading…</div></div>'),
    # page: show() gains the live panel + tab class + tick
    ("document.getElementById('pageGrid').style.display=t=='grid'?'block':'none';",
     "document.getElementById('pageGrid').style.display=t=='grid'?'block':'none';\ndocument.getElementById('pageLive').style.display=t=='live'?'block':'none';"),
    ("document.getElementById('tabGrid').className='tab'+(t=='grid'?' on':'');",
     "document.getElementById('tabGrid').className='tab'+(t=='grid'?' on':'');\ndocument.getElementById('tabLive').className='tab'+(t=='live'?' on':'');"),
    ("if(t=='grid') tickGrid(); if(D) render();}",
     "if(t=='grid') tickGrid(); if(t=='live') tickLive(); if(D) render();}"),
    ("document.getElementById('tabGrid').onclick=()=>show('grid');",
     "document.getElementById('tabGrid').onclick=()=>show('grid');\ndocument.getElementById('tabLive').onclick=()=>show('live');"),
    # page: live-test JS before tickGrid
    ("async function tickGrid(){", JS_LIVE + "async function tickGrid(){"),
]

for old, new in PAIRS:
    n = src.count(old)
    if n != 1:
        print("ABORT: anchor count", n, "for", repr(old[:70]))
        sys.exit(0)
    src = src.replace(old, new)

shutil.copy2(P, BAK)
print("BACKUP", BAK, os.path.getsize(BAK))
open(P, "w").write(src)
newsha = hashlib.sha256(src.encode()).hexdigest()
print("WROTE", len(src), "SHA", newsha)
r = subprocess.run(["python3", "-m", "py_compile", P],
                   capture_output=True, text=True)
print("PY_COMPILE rc", r.returncode, (r.stderr or "")[-400:])
if r.returncode != 0:
    shutil.copy2(BAK, P)
    print("RESTORED from backup after compile failure")
    sys.exit(0)

WAITER_SH = """#!/bin/bash
idle=0
for i in $(seq 1 90); do
  cur=$(curl -s --max-time 5 http://127.0.0.1:8799/ping | python3 -c 'import sys,json;print(json.load(sys.stdin).get("current_job"))' 2>/dev/null)
  if [ "$cur" = "None" ]; then idle=$((idle+1)); else idle=0; fi
  if [ "$idle" -ge 2 ]; then
    systemctl --user restart joe-link.service
    echo "restarted $(date)" >> ~/joe-link/livetest-restart-waiter.log
    exit 0
  fi
  sleep 5
done
echo "gave up $(date)" >> ~/joe-link/livetest-restart-waiter.log
exit 1
"""
waiter = "~/joe-link/livetest-restart-waiter.sh"
open(waiter, "w").write(WAITER_SH)
os.chmod(waiter, 0o755)
r = subprocess.run(["systemd-run", "--user", "--unit=livetest-restart-waiter",
                    "--collect", "/bin/bash", waiter],
                   capture_output=True, text=True)
print("SYSTEMD_RUN rc", r.returncode, ((r.stdout or "") + (r.stderr or ""))[-300:])
r2 = subprocess.run(["systemctl", "--user", "is-active",
                     "livetest-restart-waiter.service"],
                    capture_output=True, text=True)
print("WAITER_ACTIVE:", (r2.stdout or "").strip())
print("EDIT_DONE")
