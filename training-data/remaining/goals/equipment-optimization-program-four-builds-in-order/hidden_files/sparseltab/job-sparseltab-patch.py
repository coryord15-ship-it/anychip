import shutil, subprocess, sys, os, hashlib, datetime, json, glob
SRC="~/joe-link/joe-link-linux.py"; JL="~/joe-link"
ts=datetime.datetime.now().strftime("%Y%m%d-%H%M%S"); BAK=SRC+".bak-"+ts+"-opt-sparselt-tab"
def hashes():
    out={}
    for p in sorted(glob.glob(JL+"/opt-*-phases.json")): out[os.path.basename(p)]=hashlib.sha256(open(p,"rb").read()).hexdigest()[:16]
    return out
BEFORE=hashes(); print("PHASE_HASHES_BEFORE", json.dumps(BEFORE))
PH={"headline":"hipSPARSELT DIAGNOSIS - Series 3 of the Remaining Libraries Program. Build 5 sweep ran the upstream example_spmm_strided_batched (128x128x128) and got the same clean error on every chip: hipSPARSELt error(Err=10) : There are no solutions for this problem size. Question: was that test non-conforming (wrong shape/dtype/sparsity pattern for this library), or does hipSPARSELT genuinely offer no solutions on consumer RDNA (gfx1201 RX 9070 XT / gfx1010 RX 5700 XT)? Verdict earned by experiment: read the installed headers for the real constraints (dtypes, 2:4 structured sparsity, prune/prune-check API), then run fully-conforming inputs - sparse matrix produced by the library's own prune function and verified by prune-check - across dtypes/layouts/sizes on BOTH chips, grading any solution found against a CPU FP64 reference. Stock /opt/rocm only; no builds. Record: record-sparselt-diag.md.",
"items":[
 {"name":"Tab live (SPARSELT DIAG) + requirements recon from installed headers/docs: supported dtypes, structured-sparsity requirement, layout/alignment, prune + prune-check API, how plan creation searches solutions; audit the sweep example for conformance gaps","note":"Tab live first, per the gate. Recon running.","state":"running"},
 {"name":"Conforming-input experiments gfx1201 (RX 9070 XT, name-asserted): prune-produced sparse matrix + prune-check, matrix of dtypes x layouts x sizes incl. sweep's 128x128x128; per case: solution found or verbatim error; execute + grade vs CPU FP64 where found","note":"Not started.","state":"pending"},
 {"name":"Conforming-input experiments gfx1010 (RX 5700 XT, name-asserted, power/control=on first): same matrix","note":"Not started.","state":"pending"},
 {"name":"Verdict + record record-sparselt-diag.md: constraints with header citations, sweep-test conformance gaps, per-case matrix per chip, per-chip verdict (sweep-test-non-conforming vs genuinely-no-solutions) with deciding evidence incl. .so kernel-database evidence if no solutions","note":"Not started.","state":"pending"}],
"updated":"2026-12-14T15:22:00"}
TEXT=json.dumps(PH)
p=os.path.join(JL,"opt-sparselt-phases.json")
if os.path.exists(p):
    prev=json.load(open(p)); print("EXISTS_OK",p,len(prev.get("items",[])))
else:
    open(p,"w",encoding="utf-8").write(TEXT+"\n"); print("WROTE",p,os.path.getsize(p))
src=open(SRC).read(); print("SRC_LEN",len(src)); shutil.copy2(SRC,BAK); print("BACKUP",BAK)
def rep(old,new,count=1):
    global src
    n=src.count(old); assert n==count, f"anchor count {n}!={count} for: {old[:90]!r}"; src=src.replace(old,new)
rep('    if key not in ("plan", "llama", "hollow", "trunkmix", "lib9070", "sweep", "power", "grab", "hiptensor", "rocjpeg", "rocshmem"):',
    '    if key not in ("plan", "llama", "hollow", "trunkmix", "lib9070", "sweep", "power", "grab", "hiptensor", "rocjpeg", "sparselt"):')
rep('<button class="tab" id="tabOptRocshmem">ROCSHMEM</button>','<button class="tab" id="tabOptSparselt">SPARSELT DIAG</button>')
rep('<div id="pageOptRocshmem" style="display:none"><div id="opt-rocshmem">loading\u2026</div></div>',
    '<div id="pageOptSparselt" style="display:none"><div id="opt-sparselt">loading\u2026</div></div>')
rep("document.getElementById('pageOptRocshmem').style.display=t=='optrocshmem'?'block':'none';",
    "document.getElementById('pageOptSparselt').style.display=t=='optsparselt'?'block':'none';")
rep("document.getElementById('tabOptRocshmem').className='tab'+(t=='optrocshmem'?' on':'');",
    "document.getElementById('tabOptSparselt').className='tab'+(t=='optsparselt'?' on':'');")
rep("document.getElementById('tabOptRocshmem').onclick=()=>show('optrocshmem');",
    "document.getElementById('tabOptSparselt').onclick=()=>show('optsparselt');")
rep("const OPTKEYS=['plan','power','hiptensor','rocjpeg','rocshmem'];","const OPTKEYS=['plan','power','hiptensor','rocjpeg','sparselt'];")
rep("rocjpeg:'ROCJPEG/DECODE',rocshmem:'ROCSHMEM'};","rocjpeg:'ROCJPEG/DECODE',sparselt:'SPARSELT DIAG'};")
open(SRC,"w").write(src); print("NEW_SRC_LEN",len(src))
r=subprocess.run([sys.executable,"-m","py_compile",SRC],capture_output=True,text=True); print("PY_COMPILE_RC",r.returncode,r.stdout,r.stderr); assert r.returncode==0
for needle in ["tabOptSparselt","pageOptSparselt","opt-sparselt","optsparselt","'sparselt'",'"sparselt"',"SPARSELT DIAG","tabOptPlan","tabOptPower","tabOptHiptensor","tabOptRocjpeg","tabJobs","tabMon"]:
    print("HAS",needle,src.count(needle)); assert src.count(needle)>=1, needle
for gone in ["tabOptRocshmem","pageOptRocshmem","optrocshmem","opt-rocshmem"]:
    print("GONE",gone,src.count(gone)); assert src.count(gone)==0, gone
AFTER=hashes()
for name,h in BEFORE.items(): assert AFTER.get(name)==h, "pre-existing phases changed: "+name
print("PREEXISTING_PHASES_UNCHANGED",len(BEFORE)); print("PHASE_HASHES_AFTER",json.dumps(AFTER))
WAITER=r'''
import time, json, urllib.request, subprocess, datetime
LOG="~/joe-link/restart-waiter.log"
def log(m):
    with open(LOG,"a") as f: f.write(datetime.datetime.now().isoformat()+" "+m+"\n")
log("waiter started (SPARSELT DIAG tab, ROCSHMEM removed)")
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
print("WAITER_LAUNCHED",wp); print("[done] sparseltab-patch")
import time; print("PATCH_CAPTURE_HOLD",flush=True); time.sleep(25)
