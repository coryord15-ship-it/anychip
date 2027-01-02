import shutil, subprocess, sys, os, hashlib, datetime, json, glob
SRC="~/joe-link/joe-link-linux.py"; JL="~/joe-link"
ts=datetime.datetime.now().strftime("%Y%m%d-%H%M%S"); BAK=SRC+".bak-"+ts+"-opt-qtip-tab"
def hashes():
    out={}
    for p in sorted(glob.glob(JL+"/opt-*-phases.json")): out[os.path.basename(p)]=hashlib.sha256(open(p,"rb").read()).hexdigest()[:16]
    return out
BEFORE=hashes(); print("PHASE_HASHES_BEFORE", json.dumps(BEFORE))
NEWPH={
"headline": "Q-TIP 2026 TESTS \u2014 Series 4.8 of the Remaining Libraries Program (Cory's direct order Dec 14, 5:29 PM). Load Q-tip (stock Qwen4-35B-A3B UD Q4_K_M) on the RX 9070 XT alone WITH our live improvements (hipBLASLt override picks + TENSILE_AUTO_GSU_ALGO=1; NOT the parked Build 4 side library), serve on loopback, LEAVE IT UP. Then run AIME 2026 (30 problems, verified key) against the live server. Record: record-qtip-2026-tests.md.",
"items":[
 {"name":"Tab live (Q-TIP 2026 TESTS; finished VULKAN COMPARISON tab removed in the same patch, its phases/record byte-untouched) + recon: champion binary, model, override mechanism, port","note":"Tab live first, per the gate.","state":"running"},
 {"name":"Launch llama-server DETACHED (survives job teardown): build-hip-mgr llama.cpp @ f7c9e79, stock Q4_K_M split GGUF, HIP_VISIBLE_DEVICES=0 (9070 XT name-asserted), -ngl 99, --n-cpu-moe 20, -c 131072, KV q8_0, TENSILE_AUTO_GSU_ALGO=1, HIPBLASLT_TENSILE_LIBPATH=~/hipblaslt-override/library, loopback port 8080","note":"Not started.","state":"pending"},
 {"name":"Verify from a separate job: server alive, /health + /v1/models answering, one-line smoke generation; network watch (ss snapshots) during load and tests \u2014 flag any non-loopback destination by name","note":"Not started.","state":"pending"},
 {"name":"AIME 2026: all 30 problems (AIME I + II, Feb 2026) against the live server, fixed prompt format, exact integer grading vs the verified key (29/30 answers confirmed by >=2 independent sources; AIME II P10 disputed 340 vs 850 \u2014 set uses 340, flagged)","note":"Not started.","state":"pending"},
 {"name":"Record record-qtip-2026-tests.md: exact load config + override mechanism verbatim, server verification, network-watch result, per-problem pass/fail, total score, plain-words read (DIFFERENT set from the 29/30 stock score's AIME set \u2014 not head-to-head). FINAL: Q-tip confirmed still up and answering.","note":"Not started.","state":"pending"}],
"updated":"2026-12-14T17:50:00"}
TEXT=json.dumps(NEWPH)
p=os.path.join(JL,"opt-qtip-phases.json")
if os.path.exists(p):
    prev=json.load(open(p)); print("EXISTS_OK",p,len(prev.get("items",[])))
else:
    open(p,"w",encoding="utf-8").write(TEXT+"\n"); print("WROTE",p,os.path.getsize(p))
src=open(SRC).read(); print("SRC_LEN",len(src)); shutil.copy2(SRC,BAK); print("BACKUP",BAK)
def rep(old,new,count=1):
    global src
    n=src.count(old); assert n==count, f"anchor count {n}!={count} for: {old[:90]!r}"; src=src.replace(old,new)
rep('    if key not in ("plan", "llama", "hollow", "trunkmix", "lib9070", "sweep", "power", "grab", "hiptensor", "rocjpeg", "vulkan"):',
    '    if key not in ("plan", "llama", "hollow", "trunkmix", "lib9070", "sweep", "power", "grab", "hiptensor", "rocjpeg", "qtip"):')
rep('<button class="tab" id="tabOptVulkan">VULKAN COMPARISON</button>','<button class="tab" id="tabOptQtip">Q-TIP 2026 TESTS</button>')
rep('<div id="pageOptVulkan" style="display:none"><div id="opt-vulkan">loading\u2026</div></div>',
    '<div id="pageOptQtip" style="display:none"><div id="opt-qtip">loading\u2026</div></div>')
rep("document.getElementById('pageOptVulkan').style.display=t=='optvulkan'?'block':'none';",
    "document.getElementById('pageOptQtip').style.display=t=='optqtip'?'block':'none';")
rep("document.getElementById('tabOptVulkan').className='tab'+(t=='optvulkan'?' on':'');",
    "document.getElementById('tabOptQtip').className='tab'+(t=='optqtip'?' on':'');")
rep("document.getElementById('tabOptVulkan').onclick=()=>show('optvulkan');",
    "document.getElementById('tabOptQtip').onclick=()=>show('optqtip');")
rep("const OPTKEYS=['plan','power','hiptensor','rocjpeg','vulkan'];","const OPTKEYS=['plan','power','hiptensor','rocjpeg','qtip'];")
rep("rocjpeg:'ROCJPEG/DECODE',vulkan:'VULKAN COMPARISON'};","rocjpeg:'ROCJPEG/DECODE',qtip:'Q-TIP 2026 TESTS'};")
open(SRC,"w").write(src); print("NEW_SRC_LEN",len(src))
r=subprocess.run([sys.executable,"-m","py_compile",SRC],capture_output=True,text=True); print("PY_COMPILE_RC",r.returncode,r.stdout,r.stderr); assert r.returncode==0
for needle in ["tabOptQtip","pageOptQtip","opt-qtip","optqtip","'qtip'",'"qtip"',"Q-TIP 2026 TESTS","tabOptPlan","tabOptPower","tabOptHiptensor","tabOptRocjpeg","tabJobs","tabMon"]:
    print("HAS",needle,src.count(needle)); assert src.count(needle)>=1, needle
for gone in ["tabOptVulkan","pageOptVulkan","optvulkan","opt-vulkan","VULKAN COMPARISON"]:
    print("GONE",gone,src.count(gone)); assert src.count(gone)==0, gone
AFTER=hashes()
for name,h in BEFORE.items(): assert AFTER.get(name)==h, "pre-existing phases changed: "+name
print("PREEXISTING_PHASES_UNCHANGED",len(BEFORE)); print("PHASE_HASHES_AFTER",json.dumps(AFTER))
WAITER=r'''
import time, json, urllib.request, subprocess, datetime
LOG="~/joe-link/restart-waiter.log"
def log(m):
    with open(LOG,"a") as f: f.write(datetime.datetime.now().isoformat()+" "+m+"\n")
log("waiter started (Q-TIP 2026 TESTS tab, VULKAN COMPARISON removed)")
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
print("WAITER_LAUNCHED",wp); print("[done] qtip-tabpatch")
import time; print("PATCH_CAPTURE_HOLD",flush=True); time.sleep(25)
