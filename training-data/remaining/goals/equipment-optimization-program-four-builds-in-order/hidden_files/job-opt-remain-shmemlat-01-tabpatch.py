import shutil, subprocess, sys, os, hashlib, datetime, json, glob
SRC="~/joe-link/joe-link-linux.py"; JL="~/joe-link"
ts=datetime.datetime.now().strftime("%Y%m%d-%H%M%S"); BAK=SRC+".bak-"+ts+"-opt-shmemlat-tab"
def hashes():
    out={}
    for p in sorted(glob.glob(JL+"/opt-*-phases.json")): out[os.path.basename(p)]=hashlib.sha256(open(p,"rb").read()).hexdigest()[:16]
    return out
BEFORE=hashes(); print("PHASE_HASHES_BEFORE", json.dumps(BEFORE))
PH=json.load(open("~/joe-link/opt-sparselt-phases.json"))  # sanity: sparselt phases exist, will stay untouched
print("SPARSELT_PHASES_ITEMS", len(PH.get("items",[])))
NEWPH={
"headline": "SHMEM LATENCY \u2014 Series 3.5 of the Remaining Libraries Program. Series 2 built rocSHMEM and proved cross-device put/get works (asymmetrically) between the RX 9070 XT (gfx1201) and RX 5700 XT (gfx1010). This series measures HOW FAST each working path is \u2014 latency + effective bandwidth, 64 B to 16 MB log-spaced \u2014 against hipMemcpy peer-to-peer and host-staged baselines at identical sizes, interleaved in the same session. Bottom line it must answer: is a SHMEM-path split-inference retest worth building? Record: record-rocshmem-latency.md.",
"items":[
 {"name":"Tab live (SHMEM LATENCY; finished SPARSELT DIAG tab removed in the same patch) + harness build: reuse the proven Series 2 rocSHMEM harnesses (Config A install), add timing loops + per-size correctness verification","note":"Tab live first, per the gate. Harness build running.","state":"running"},
 {"name":"SHMEM paths measured: 9070->5700 put (device + host API), 9070 gets from 5700 (device + host API), 5700->9070 host-API put \u2014 median latency (us) + bandwidth (GB/s) per size, movement verified at each size class","note":"Not started.","state":"pending"},
 {"name":"Baselines at identical sizes, same session, interleaved: hipMemcpy peer-to-peer (both directions) + host-staged copy (device->host->device)","note":"Not started.","state":"pending"},
 {"name":"Verdict + record record-rocshmem-latency.md: full size x path table, clock snapshots, MoE-range latency (few KB to few hundred KB), direct-vs-host-staged crossover (or that it never crosses), bottom-line verdict on a SHMEM-path split-inference retest","note":"Not started.","state":"pending"}],
"updated":"2026-12-14T15:35:00"}
TEXT=json.dumps(NEWPH)
p=os.path.join(JL,"opt-shmemlat-phases.json")
if os.path.exists(p):
    prev=json.load(open(p)); print("EXISTS_OK",p,len(prev.get("items",[])))
else:
    open(p,"w",encoding="utf-8").write(TEXT+"\n"); print("WROTE",p,os.path.getsize(p))
src=open(SRC).read(); print("SRC_LEN",len(src)); shutil.copy2(SRC,BAK); print("BACKUP",BAK)
def rep(old,new,count=1):
    global src
    n=src.count(old); assert n==count, f"anchor count {n}!={count} for: {old[:90]!r}"; src=src.replace(old,new)
rep('    if key not in ("plan", "llama", "hollow", "trunkmix", "lib9070", "sweep", "power", "grab", "hiptensor", "rocjpeg", "sparselt"):',
    '    if key not in ("plan", "llama", "hollow", "trunkmix", "lib9070", "sweep", "power", "grab", "hiptensor", "rocjpeg", "shmemlat"):')
rep('<button class="tab" id="tabOptSparselt">SPARSELT DIAG</button>','<button class="tab" id="tabOptShmemlat">SHMEM LATENCY</button>')
rep('<div id="pageOptSparselt" style="display:none"><div id="opt-sparselt">loading\u2026</div></div>',
    '<div id="pageOptShmemlat" style="display:none"><div id="opt-shmemlat">loading\u2026</div></div>')
rep("document.getElementById('pageOptSparselt').style.display=t=='optsparselt'?'block':'none';",
    "document.getElementById('pageOptShmemlat').style.display=t=='optshmemlat'?'block':'none';")
rep("document.getElementById('tabOptSparselt').className='tab'+(t=='optsparselt'?' on':'');",
    "document.getElementById('tabOptShmemlat').className='tab'+(t=='optshmemlat'?' on':'');")
rep("document.getElementById('tabOptSparselt').onclick=()=>show('optsparselt');",
    "document.getElementById('tabOptShmemlat').onclick=()=>show('optshmemlat');")
rep("const OPTKEYS=['plan','power','hiptensor','rocjpeg','sparselt'];","const OPTKEYS=['plan','power','hiptensor','rocjpeg','shmemlat'];")
rep("rocjpeg:'ROCJPEG/DECODE',sparselt:'SPARSELT DIAG'};","rocjpeg:'ROCJPEG/DECODE',shmemlat:'SHMEM LATENCY'};")
open(SRC,"w").write(src); print("NEW_SRC_LEN",len(src))
r=subprocess.run([sys.executable,"-m","py_compile",SRC],capture_output=True,text=True); print("PY_COMPILE_RC",r.returncode,r.stdout,r.stderr); assert r.returncode==0
for needle in ["tabOptShmemlat","pageOptShmemlat","opt-shmemlat","optshmemlat","'shmemlat'",'"shmemlat"',"SHMEM LATENCY","tabOptPlan","tabOptPower","tabOptHiptensor","tabOptRocjpeg","tabJobs","tabMon"]:
    print("HAS",needle,src.count(needle)); assert src.count(needle)>=1, needle
for gone in ["tabOptSparselt","pageOptSparselt","optsparselt","opt-sparselt","SPARSELT DIAG"]:
    print("GONE",gone,src.count(gone)); assert src.count(gone)==0, gone
AFTER=hashes()
for name,h in BEFORE.items(): assert AFTER.get(name)==h, "pre-existing phases changed: "+name
print("PREEXISTING_PHASES_UNCHANGED",len(BEFORE)); print("PHASE_HASHES_AFTER",json.dumps(AFTER))
WAITER=r'''
import time, json, urllib.request, subprocess, datetime
LOG="~/joe-link/restart-waiter.log"
def log(m):
    with open(LOG,"a") as f: f.write(datetime.datetime.now().isoformat()+" "+m+"\n")
log("waiter started (SHMEM LATENCY tab, SPARSELT DIAG removed)")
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
print("WAITER_LAUNCHED",wp); print("[done] shmemlat-tabpatch")
import time; print("PATCH_CAPTURE_HOLD",flush=True); time.sleep(25)
