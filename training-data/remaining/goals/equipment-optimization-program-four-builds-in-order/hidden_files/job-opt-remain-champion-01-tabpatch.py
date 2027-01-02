import shutil, subprocess, sys, os, hashlib, datetime, json, glob
SRC="~/joe-link/joe-link-linux.py"; JL="~/joe-link"
ts=datetime.datetime.now().strftime("%Y%m%d-%H%M%S"); BAK=SRC+".bak-"+ts+"-opt-champion-tab"
def hashes():
    out={}
    for p in sorted(glob.glob(JL+"/opt-*-phases.json")): out[os.path.basename(p)]=hashlib.sha256(open(p,"rb").read()).hexdigest()[:16]
    return out
BEFORE=hashes(); print("PHASE_HASHES_BEFORE", json.dumps(BEFORE))
PH=json.load(open("~/joe-link/opt-migraphx-phases.json")); print("MIGRAPHX_PHASES_ITEMS", len(PH.get("items",[])))
NEWPH={
"headline": "CHAMPION PROFILE \u2014 Series 4.5 of the Remaining Libraries Program. Profile the champion Q-tip configuration (stock Qwen4-35B-A3B UD Q4_K_M split GGUF, RX 9070 XT alone, -ngl 99, --n-cpu-moe 20, -c 131072, KV cache q8_0, TENSILE_AUTO_GSU_ALGO=1) under a tg128-class decode run and measure where each token's time goes: (a) CPU MoE expert compute, (b) GPU compute, (c) transfer/sync/other. Headline: the % of each token that is CPU expert compute = the maximum theoretical prize for moving experts into the 5700 XT's VRAM, before pull costs. One-shot bench/cli runs only; Q-tip stays down. Record: record-champion-profile.md.",
"items":[
 {"name":"Tab live (CHAMPION PROFILE; finished MIGRAPHX tab removed in the same patch) + recon: champion binary (build-hip-mgr), model shards, profiling tools","note":"Tab live first, per the gate. Recon running.","state":"running"},
 {"name":"Baseline: tg128 decode bench of the exact champion config (expect ~44-48 tok/s from the campaign record); stop and diagnose if far outside the band","note":"Not started.","state":"pending"},
 {"name":"Split: attribute per-token time to CPU MoE expert compute / GPU compute / transfer+sync+other via at least TWO methods (llama.cpp timings + perf attribution and/or controlled --n-cpu-moe variation probes, labeled as probes)","note":"Not started.","state":"pending"},
 {"name":"Verdict + record record-champion-profile.md: exact config/binary/flags, baseline tok/s, method, raw timings, split in ms/token and %, network-watch result, plain headline %","note":"Not started.","state":"pending"}],
"updated":"2026-12-14T16:50:00"}
TEXT=json.dumps(NEWPH)
p=os.path.join(JL,"opt-champion-phases.json")
if os.path.exists(p):
    prev=json.load(open(p)); print("EXISTS_OK",p,len(prev.get("items",[])))
else:
    open(p,"w",encoding="utf-8").write(TEXT+"\n"); print("WROTE",p,os.path.getsize(p))
src=open(SRC).read(); print("SRC_LEN",len(src)); shutil.copy2(SRC,BAK); print("BACKUP",BAK)
def rep(old,new,count=1):
    global src
    n=src.count(old); assert n==count, f"anchor count {n}!={count} for: {old[:90]!r}"; src=src.replace(old,new)
rep('    if key not in ("plan", "llama", "hollow", "trunkmix", "lib9070", "sweep", "power", "grab", "hiptensor", "rocjpeg", "migraphx"):',
    '    if key not in ("plan", "llama", "hollow", "trunkmix", "lib9070", "sweep", "power", "grab", "hiptensor", "rocjpeg", "champion"):')
rep('<button class="tab" id="tabOptMigraphx">MIGRAPHX</button>','<button class="tab" id="tabOptChampion">CHAMPION PROFILE</button>')
rep('<div id="pageOptMigraphx" style="display:none"><div id="opt-migraphx">loading\u2026</div></div>',
    '<div id="pageOptChampion" style="display:none"><div id="opt-champion">loading\u2026</div></div>')
rep("document.getElementById('pageOptMigraphx').style.display=t=='optmigraphx'?'block':'none';",
    "document.getElementById('pageOptChampion').style.display=t=='optchampion'?'block':'none';")
rep("document.getElementById('tabOptMigraphx').className='tab'+(t=='optmigraphx'?' on':'');",
    "document.getElementById('tabOptChampion').className='tab'+(t=='optchampion'?' on':'');")
rep("document.getElementById('tabOptMigraphx').onclick=()=>show('optmigraphx');",
    "document.getElementById('tabOptChampion').onclick=()=>show('optchampion');")
rep("const OPTKEYS=['plan','power','hiptensor','rocjpeg','migraphx'];","const OPTKEYS=['plan','power','hiptensor','rocjpeg','champion'];")
rep("rocjpeg:'ROCJPEG/DECODE',migraphx:'MIGRAPHX'};","rocjpeg:'ROCJPEG/DECODE',champion:'CHAMPION PROFILE'};")
open(SRC,"w").write(src); print("NEW_SRC_LEN",len(src))
r=subprocess.run([sys.executable,"-m","py_compile",SRC],capture_output=True,text=True); print("PY_COMPILE_RC",r.returncode,r.stdout,r.stderr); assert r.returncode==0
for needle in ["tabOptChampion","pageOptChampion","opt-champion","optchampion","'champion'",'"champion"',"CHAMPION PROFILE","tabOptPlan","tabOptPower","tabOptHiptensor","tabOptRocjpeg","tabJobs","tabMon"]:
    print("HAS",needle,src.count(needle)); assert src.count(needle)>=1, needle
for gone in ["tabOptMigraphx","pageOptMigraphx","optmigraphx","opt-migraphx","MIGRAPHX"]:
    print("GONE",gone,src.count(gone)); assert src.count(gone)==0, gone
AFTER=hashes()
for name,h in BEFORE.items(): assert AFTER.get(name)==h, "pre-existing phases changed: "+name
print("PREEXISTING_PHASES_UNCHANGED",len(BEFORE)); print("PHASE_HASHES_AFTER",json.dumps(AFTER))
WAITER=r'''
import time, json, urllib.request, subprocess, datetime
LOG="~/joe-link/restart-waiter.log"
def log(m):
    with open(LOG,"a") as f: f.write(datetime.datetime.now().isoformat()+" "+m+"\n")
log("waiter started (CHAMPION PROFILE tab, MIGRAPHX removed)")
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
print("WAITER_LAUNCHED",wp); print("[done] champion-tabpatch")
import time; print("PATCH_CAPTURE_HOLD",flush=True); time.sleep(25)
