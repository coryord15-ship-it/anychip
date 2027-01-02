
import shutil, subprocess, sys, os, hashlib, datetime, json, glob
SRC="~/joe-link/joe-link-linux.py"; JL="~/joe-link"
ts=datetime.datetime.now().strftime("%Y%m%d-%H%M%S"); BAK=SRC+".bak-"+ts+"-opt-hipdnn-tab"
def hashes():
    out={}
    for p in sorted(glob.glob(JL+"/opt-*-phases.json")): out[os.path.basename(p)]=hashlib.sha256(open(p,"rb").read()).hexdigest()[:16]
    return out
BEFORE=hashes(); print("PHASE_HASHES_BEFORE", json.dumps(BEFORE))
HD_TEXT = '{"headline": "hipDNN — Series 1 of the Remaining Libraries Program. Build 5 sweep: NOT INSTALLED on any chip (no headers, no .so in /opt/rocm), but a hipdnn source project exists in the pinned rocm-libraries monorepo @ a834f960. This series: recon, from-source build for gfx1201 + gfx1010 to a side prefix (stock untouched), load probe + functional grade per chip vs CPU FP64. Record: record-hipdnn.md.", "items": [{"name": "Recon: hipdnn source path in pinned tree, what it builds (backend/frontend/plugins), dependencies, GPU_TARGETS handling, in-tree tests/samples", "note": "Not started — tab went live first, per Cory\'s rule.", "state": "pending"}, {"name": "Configure + build out-of-tree for gfx1201 + gfx1010, Release, install to side prefix under ~ (stock /opt/rocm untouched)", "note": "Not started.", "state": "pending"}, {"name": "Load probe per chip: dlopen/link trivial caller against side install, card name-asserted (gfx1201 / gfx1010)", "note": "Not started.", "state": "pending"}, {"name": "Grade gfx1201 (RX 9070 XT): small convolution (or closest public-API equivalent) vs CPU FP64 reference, max relative error reported", "note": "Not started.", "state": "pending"}, {"name": "Grade gfx1010 (RX 5700 XT): same grade, power/control=on set first, card name-asserted", "note": "Not started.", "state": "pending"}, {"name": "Verdict record: per-chip verdicts + numbers + install prefix + stock-untouched verification in record-hipdnn.md", "note": "Not started.", "state": "pending"}], "updated": "2026-12-14T14:20:00"}'
p=os.path.join(JL,"opt-hipdnn-phases.json"); parsed=json.loads(HD_TEXT); assert len(parsed.get("items",[]))==6
if os.path.exists(p):
    prev=json.load(open(p)); assert len(prev.get("items",[]))==6; print("EXISTS_OK",p)
else:
    open(p,"w",encoding="utf-8").write(HD_TEXT+"\n"); print("WROTE",p,os.path.getsize(p))
src=open(SRC).read(); print("SRC_LEN",len(src)); shutil.copy2(SRC,BAK); print("BACKUP",BAK)
def rep(old,new,count=1):
    global src
    n=src.count(old); assert n==count, f"anchor count {n}!={count} for: {old[:90]!r}"; src=src.replace(old,new)
rep('    if key not in ("plan", "llama", "hollow", "trunkmix", "lib9070", "sweep", "power", "grab", "hiptensor", "rocjpeg"):',
    '    if key not in ("plan", "llama", "hollow", "trunkmix", "lib9070", "sweep", "power", "grab", "hiptensor", "rocjpeg", "hipdnn"):')
rep('<button class="tab" id="tabOptRocjpeg">ROCJPEG/DECODE</button><button class="tab" id="tabJobs">JOBS</button>',
    '<button class="tab" id="tabOptRocjpeg">ROCJPEG/DECODE</button><button class="tab" id="tabOptHipdnn">HIPDNN</button><button class="tab" id="tabJobs">JOBS</button>')
rep('<div id="pageOptRocjpeg" style="display:none"><div id="opt-rocjpeg">loading\u2026</div></div>',
    '<div id="pageOptRocjpeg" style="display:none"><div id="opt-rocjpeg">loading\u2026</div></div>'+chr(10)+'<div id="pageOptHipdnn" style="display:none"><div id="opt-hipdnn">loading\u2026</div></div>')
rep("document.getElementById('pageOptRocjpeg').style.display=t=='optrocjpeg'?'block':'none';",
    "document.getElementById('pageOptRocjpeg').style.display=t=='optrocjpeg'?'block':'none';\ndocument.getElementById('pageOptHipdnn').style.display=t=='opthipdnn'?'block':'none';")
rep("document.getElementById('tabOptRocjpeg').className='tab'+(t=='optrocjpeg'?' on':'');",
    "document.getElementById('tabOptRocjpeg').className='tab'+(t=='optrocjpeg'?' on':'');\ndocument.getElementById('tabOptHipdnn').className='tab'+(t=='opthipdnn'?' on':'');")
rep("document.getElementById('tabOptRocjpeg').onclick=()=>show('optrocjpeg');",
    "document.getElementById('tabOptRocjpeg').onclick=()=>show('optrocjpeg');\ndocument.getElementById('tabOptHipdnn').onclick=()=>show('opthipdnn');")
rep("const OPTKEYS=['plan','power','hiptensor','rocjpeg'];","const OPTKEYS=['plan','power','hiptensor','rocjpeg','hipdnn'];")
rep("const OPTLABELS={plan:'OPT PROGRAM',power:'POWER PROFILE',hiptensor:'HIPTENSOR',rocjpeg:'ROCJPEG/DECODE'};",
    "const OPTLABELS={plan:'OPT PROGRAM',power:'POWER PROFILE',hiptensor:'HIPTENSOR',rocjpeg:'ROCJPEG/DECODE',hipdnn:'HIPDNN'};")
open(SRC,"w").write(src); print("NEW_SRC_LEN",len(src))
r=subprocess.run([sys.executable,"-m","py_compile",SRC],capture_output=True,text=True); print("PY_COMPILE_RC",r.returncode,r.stdout,r.stderr); assert r.returncode==0
for needle in ["tabOptHipdnn","pageOptHipdnn","opt-hipdnn","opthipdnn","'hipdnn'",'"hipdnn"',"HIPDNN","tabOptPlan","tabOptPower","tabOptHiptensor","tabOptRocjpeg","tabJobs","tabMon"]:
    print("HAS",needle,src.count(needle)); assert src.count(needle)>=1, needle
AFTER=hashes()
for name,h in BEFORE.items(): assert AFTER.get(name)==h, "pre-existing phases changed: "+name
print("PREEXISTING_PHASES_UNCHANGED",len(BEFORE)); print("PHASE_HASHES_AFTER",json.dumps(AFTER))
WAITER=r"""
import time, json, urllib.request, subprocess, datetime
LOG="~/joe-link/restart-waiter.log"
def log(m):
    with open(LOG,"a") as f: f.write(datetime.datetime.now().isoformat()+" "+m+"\n")
log("waiter started (HIPDNN tab)")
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
"""
wp="~/joe-link/restart-waiter.py"; open(wp,"w").write(WAITER)
subprocess.Popen(["/usr/bin/nohup",sys.executable,wp],stdout=open("~/joe-link/restart-waiter.out","ab"),stderr=subprocess.STDOUT,start_new_session=True,cwd="~/joe-link")
print("WAITER_LAUNCHED",wp); print("[done] hipdnntab-patch")
import time; print("PATCH_CAPTURE_HOLD",flush=True); time.sleep(25)
