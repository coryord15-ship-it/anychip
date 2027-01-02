import shutil, subprocess, sys, os, hashlib, datetime, json, glob
SRC="~/joe-link/joe-link-linux.py"; JL="~/joe-link"
ts=datetime.datetime.now().strftime("%Y%m%d-%H%M%S"); BAK=SRC+".bak-"+ts+"-opt-migraphx-tab"
def hashes():
    out={}
    for p in sorted(glob.glob(JL+"/opt-*-phases.json")): out[os.path.basename(p)]=hashlib.sha256(open(p,"rb").read()).hexdigest()[:16]
    return out
BEFORE=hashes(); print("PHASE_HASHES_BEFORE", json.dumps(BEFORE))
PH=json.load(open("~/joe-link/opt-shmemlat-phases.json")); print("SHMEMLAT_PHASES_ITEMS", len(PH.get("items",[])))
NEWPH={
"headline": "MIGRAPHX \u2014 Series 4 of the Remaining Libraries Program. The Build 5 sweep graded stock MIGraphX 3.0.70204 as PASS on the RX 9070 XT (gfx1201, Relu err 0.0) but SEGFAULT on the RX 5700 XT (gfx1010) during GPU compile via its python path. No MIGraphX source tree exists on the box. This series fetches upstream ROCm/AMDMIGraphX (ref matching the ROCm 7.2 lineage), builds it from source for gfx1010 ONLY, side-installs it at ~/migraphx-gfx1010-install (stock /opt/rocm untouched), and grades compile+run of a small ONNX graph on the name-asserted 5700 XT against a CPU FP64 reference. Record: record-migraphx-gfx1010.md.",
"items":[
 {"name":"Tab live (MIGRAPHX; finished SHMEM LATENCY tab removed in the same patch) + source fetch: clone upstream AMDMIGraphX detached, verify size + HEAD","note":"Tab live first, per the gate. Clone launching next.","state":"running"},
 {"name":"Recon from source: build deps (present vs to-install), AMDGPU_TARGETS mechanism (gfx1010 ONLY), grade vehicle (migraphx-driver / C++ API preferred over the python path that segfaulted stock)","note":"Not started.","state":"pending"},
 {"name":"Build in slices for gfx1010, install to ~/migraphx-gfx1010-install; on a block, verbatim first error + next configuration the source offers (at least two configurations before blocked-with-reason)","note":"Not started.","state":"pending"},
 {"name":"Grade on the 5700 XT (name-asserted, power/control=on): compile + run a small ONNX graph (Relu as in the sweep, plus a stronger two-op/conv case if feasible) vs CPU FP64 reference; record whether the stock python-path segfault reproduces under the side build","note":"Not started.","state":"pending"},
 {"name":"Verdict + record record-migraphx-gfx1010.md: ref, deps/installs, configurations + verbatim errors, per-item grade numbers, install prefix, stock-untouched verification, honest scope line","note":"Not started.","state":"pending"}],
"updated":"2026-12-14T15:50:00"}
TEXT=json.dumps(NEWPH)
p=os.path.join(JL,"opt-migraphx-phases.json")
if os.path.exists(p):
    prev=json.load(open(p)); print("EXISTS_OK",p,len(prev.get("items",[])))
else:
    open(p,"w",encoding="utf-8").write(TEXT+"\n"); print("WROTE",p,os.path.getsize(p))
src=open(SRC).read(); print("SRC_LEN",len(src)); shutil.copy2(SRC,BAK); print("BACKUP",BAK)
def rep(old,new,count=1):
    global src
    n=src.count(old); assert n==count, f"anchor count {n}!={count} for: {old[:90]!r}"; src=src.replace(old,new)
rep('    if key not in ("plan", "llama", "hollow", "trunkmix", "lib9070", "sweep", "power", "grab", "hiptensor", "rocjpeg", "shmemlat"):',
    '    if key not in ("plan", "llama", "hollow", "trunkmix", "lib9070", "sweep", "power", "grab", "hiptensor", "rocjpeg", "migraphx"):')
rep('<button class="tab" id="tabOptShmemlat">SHMEM LATENCY</button>','<button class="tab" id="tabOptMigraphx">MIGRAPHX</button>')
rep('<div id="pageOptShmemlat" style="display:none"><div id="opt-shmemlat">loading\u2026</div></div>',
    '<div id="pageOptMigraphx" style="display:none"><div id="opt-migraphx">loading\u2026</div></div>')
rep("document.getElementById('pageOptShmemlat').style.display=t=='optshmemlat'?'block':'none';",
    "document.getElementById('pageOptMigraphx').style.display=t=='optmigraphx'?'block':'none';")
rep("document.getElementById('tabOptShmemlat').className='tab'+(t=='optshmemlat'?' on':'');",
    "document.getElementById('tabOptMigraphx').className='tab'+(t=='optmigraphx'?' on':'');")
rep("document.getElementById('tabOptShmemlat').onclick=()=>show('optshmemlat');",
    "document.getElementById('tabOptMigraphx').onclick=()=>show('optmigraphx');")
rep("const OPTKEYS=['plan','power','hiptensor','rocjpeg','shmemlat'];","const OPTKEYS=['plan','power','hiptensor','rocjpeg','migraphx'];")
rep("rocjpeg:'ROCJPEG/DECODE',shmemlat:'SHMEM LATENCY'};","rocjpeg:'ROCJPEG/DECODE',migraphx:'MIGRAPHX'};")
open(SRC,"w").write(src); print("NEW_SRC_LEN",len(src))
r=subprocess.run([sys.executable,"-m","py_compile",SRC],capture_output=True,text=True); print("PY_COMPILE_RC",r.returncode,r.stdout,r.stderr); assert r.returncode==0
for needle in ["tabOptMigraphx","pageOptMigraphx","opt-migraphx","optmigraphx","'migraphx'",'"migraphx"',"MIGRAPHX","tabOptPlan","tabOptPower","tabOptHiptensor","tabOptRocjpeg","tabJobs","tabMon"]:
    print("HAS",needle,src.count(needle)); assert src.count(needle)>=1, needle
for gone in ["tabOptShmemlat","pageOptShmemlat","optshmemlat","opt-shmemlat","SHMEM LATENCY"]:
    print("GONE",gone,src.count(gone)); assert src.count(gone)==0, gone
AFTER=hashes()
for name,h in BEFORE.items(): assert AFTER.get(name)==h, "pre-existing phases changed: "+name
print("PREEXISTING_PHASES_UNCHANGED",len(BEFORE)); print("PHASE_HASHES_AFTER",json.dumps(AFTER))
WAITER=r'''
import time, json, urllib.request, subprocess, datetime
LOG="~/joe-link/restart-waiter.log"
def log(m):
    with open(LOG,"a") as f: f.write(datetime.datetime.now().isoformat()+" "+m+"\n")
log("waiter started (MIGRAPHX tab, SHMEM LATENCY removed)")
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
print("WAITER_LAUNCHED",wp); print("[done] migraphx-tabpatch")
import time; print("PATCH_CAPTURE_HOLD",flush=True); time.sleep(25)
