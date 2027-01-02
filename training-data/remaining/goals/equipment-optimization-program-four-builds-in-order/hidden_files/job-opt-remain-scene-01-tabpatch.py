import shutil, subprocess, sys, os, hashlib, datetime, json, glob
SRC="~/joe-link/joe-link-linux.py"; JL="~/joe-link"
ts=datetime.datetime.now().strftime("%Y%m%d-%H%M%S"); BAK=SRC+".bak-"+ts+"-opt-scene-tab"
def hashes():
    out={}
    for p in sorted(glob.glob(JL+"/opt-*-phases.json")): out[os.path.basename(p)]=hashlib.sha256(open(p,"rb").read()).hexdigest()[:16]
    return out
BEFORE=hashes(); print("PHASE_HASHES_BEFORE", json.dumps(BEFORE))
NEWPH=json.load(open("/dev/stdin")) if False else None
PH={
"headline": "SCENE PILOT \u2014 Front-of-queue scene series (Cory, Dec 14, 9:52 PM: 'Lets do this scenes stuff'). Blender install/verify on the box, then the Robin Hood / SYOPHYTE generator PILOT (archer draws his bow, 96 frames / 4 s) end-to-end on the box: scripted build -> render -> assembly to mp4, screen-recorded, fully timed. Q-tip unloads for the render (flagged first, Cory aware) and reloads after. The 4-cell grade follows ONLY after Cory sees the pilot. Record: record-render-grade-9070.md.",
"items":[
 {"name":"Tab live (SCENE PILOT added; Q-TIP 2026 TESTS tab NOT removed \u2014 its series is still closing)","note":"Tab gate first, before any box job in this series.","state":"running"},
 {"name":"Confirm AIME series closed (record-qtip-2026-tests.md closed under skip ruling) + Q-tip reloaded and answering","note":"Pilot render must not start until AIME record is closed and Q-tip is back up.","state":"pending"},
 {"name":"Blender install/verify on the box (apt route, Ubuntu package; blender --version headless)","note":"Not started.","state":"pending"},
 {"name":"Generator package recon: self-contained Robin Hood / SYOPHYTE generator (generate.sh pilot = one-command entry)","note":"Found in workspace: ~/workspace/robin-hood-generator (clean package) \u2014 verify on box / transfer.","state":"pending"},
 {"name":"Fluid probe (probe_fluid.py) on the box Blender build \u2014 does it abort on fluid sims like the VM build?","note":"Not started.","state":"pending"},
 {"name":"PILOT RUN: flag Q-tip unload in the open, unload, run generate.sh pilot with desktop screen recording + timing log, deliver pilot.mp4 + recording + timing log","note":"Not started.","state":"pending"},
 {"name":"Reload Q-tip after pilot (stock UD Q4_K_M, 9070 alone, -ngl 99, --n-cpu-moe 20, -c 131072, KV q8_0, TENSILE_AUTO_GSU_ALGO=1, override picks) and verify it answers; LEAVE IT UP","note":"Not started.","state":"pending"},
 {"name":"Record record-render-grade-9070.md first sections + proof clip copy to goal files/","note":"Not started.","state":"pending"}],
"updated":"2026-12-14T21:52:00"}
TEXT=json.dumps(PH)
p=os.path.join(JL,"opt-scene-phases.json")
if os.path.exists(p):
    prev=json.load(open(p)); print("EXISTS_OK",p,len(prev.get("items",[])))
else:
    open(p,"w",encoding="utf-8").write(TEXT+"\n"); print("WROTE",p,os.path.getsize(p))
src=open(SRC).read(); print("SRC_LEN",len(src)); shutil.copy2(SRC,BAK); print("BACKUP",BAK)
def rep(old,new,count=1):
    global src
    n=src.count(old); assert n==count, f"anchor count {n}!={count} for: {old[:90]!r}"; src=src.replace(old,new)
rep('    if key not in ("plan", "llama", "hollow", "trunkmix", "lib9070", "sweep", "power", "grab", "hiptensor", "rocjpeg", "qtip"):',
    '    if key not in ("plan", "llama", "hollow", "trunkmix", "lib9070", "sweep", "power", "grab", "hiptensor", "rocjpeg", "qtip", "scene"):')
rep('<button class="tab" id="tabOptQtip">Q-TIP 2026 TESTS</button>',
    '<button class="tab" id="tabOptQtip">Q-TIP 2026 TESTS</button><button class="tab" id="tabOptScene">SCENE PILOT</button>')
rep('<div id="pageOptQtip" style="display:none"><div id="opt-qtip">loading\u2026</div></div>',
    '<div id="pageOptQtip" style="display:none"><div id="opt-qtip">loading\u2026</div></div>'+chr(10)+'<div id="pageOptScene" style="display:none"><div id="opt-scene">loading\u2026</div></div>')
rep("document.getElementById('pageOptQtip').style.display=t=='optqtip'?'block':'none';",
    "document.getElementById('pageOptQtip').style.display=t=='optqtip'?'block':'none';\ndocument.getElementById('pageOptScene').style.display=t=='optscene'?'block':'none';")
rep("document.getElementById('tabOptQtip').className='tab'+(t=='optqtip'?' on':'');",
    "document.getElementById('tabOptQtip').className='tab'+(t=='optqtip'?' on':'');\ndocument.getElementById('tabOptScene').className='tab'+(t=='optscene'?' on':'');")
rep("document.getElementById('tabOptQtip').onclick=()=>show('optqtip');",
    "document.getElementById('tabOptQtip').onclick=()=>show('optqtip');\ndocument.getElementById('tabOptScene').onclick=()=>show('optscene');")
rep("const OPTKEYS=['plan','power','hiptensor','rocjpeg','qtip'];","const OPTKEYS=['plan','power','hiptensor','rocjpeg','qtip','scene'];")
rep("qtip:'Q-TIP 2026 TESTS'};","qtip:'Q-TIP 2026 TESTS',scene:'SCENE PILOT'};")
open(SRC,"w").write(src); print("NEW_SRC_LEN",len(src))
r=subprocess.run([sys.executable,"-m","py_compile",SRC],capture_output=True,text=True); print("PY_COMPILE_RC",r.returncode,r.stdout,r.stderr); assert r.returncode==0
for needle in ["tabOptScene","pageOptScene","opt-scene","optscene","'scene'",'"scene"',"SCENE PILOT","tabOptQtip","Q-TIP 2026 TESTS","tabJobs","tabMon"]:
    print("HAS",needle,src.count(needle)); assert src.count(needle)>=1, needle
AFTER=hashes()
for name,h in BEFORE.items(): assert AFTER.get(name)==h, "pre-existing phases changed: "+name
print("PREEXISTING_PHASES_UNCHANGED",len(BEFORE)); print("PHASE_HASHES_AFTER",json.dumps(AFTER))
WAITER=r'''
import time, json, urllib.request, subprocess, datetime
LOG="~/joe-link/restart-waiter.log"
def log(m):
    with open(LOG,"a") as f: f.write(datetime.datetime.now().isoformat()+" "+m+"\n")
log("waiter started (SCENE PILOT tab, QTIP tab kept)")
time.sleep(15); deadline=time.time()+6000; quiet=0
while time.time()<deadline:
    try:
        d=json.load(urllib.request.urlopen("http://127.0.0.1:8799/ping",timeout=10)); busy=d.get("current_job")
    except Exception as e: busy="unknown:"+str(e)
    if busy is None:
        quiet+=1; log(f"idle check {quiet}/4")
        if quiet>=4:
            log("confirmed idle gap -> restarting joe-link.service")
            r=subprocess.run(["systemctl","--user","restart","joe-link.service"],capture_output=True,text=True); log(f"restart rc={r.returncode} out={r.stdout} err={r.stderr}")
            time.sleep(3)
            try: log(f"post-restart ping: {json.load(urllib.request.urlopen('http://127.0.0.1:8799/ping',timeout=10))}")
            except Exception as e: log(f"post-restart ping FAILED: {e}")
            break
    else:
        if quiet: log(f"busy again ({busy}); quiet reset")
        quiet=0
    time.sleep(5)
else: log("ABORT: no idle gap in 100 min; NOT restarted")
log("waiter done")
'''
wp="~/joe-link/restart-waiter.py"; open(wp,"w").write(WAITER)
subprocess.Popen(["/usr/bin/nohup",sys.executable,wp],stdout=open("~/joe-link/restart-waiter.out","ab"),stderr=subprocess.STDOUT,start_new_session=True,cwd="~/joe-link")
print("WAITER_LAUNCHED",wp); print("[done] scene-tabpatch")
import time; print("PATCH_CAPTURE_HOLD",flush=True); time.sleep(25)
