import shutil, subprocess, sys, os, hashlib, datetime, json, glob, re
SRC="~/joe-link/joe-link-linux.py"; JL="~/joe-link"
ts=datetime.datetime.now().strftime("%Y%m%d-%H%M%S"); BAK=SRC+".bak-"+ts+"-opt-fsr-tab"
def hashes():
    out={}
    for p in sorted(glob.glob(JL+"/opt-*-phases.json")): out[os.path.basename(p)]=hashlib.sha256(open(p,"rb").read()).hexdigest()[:16]
    return out
BEFORE=hashes(); print("PHASE_HASHES_BEFORE", json.dumps(BEFORE), flush=True)
def must(cond,msg):
    if not cond: print("ABORT:",msg, flush=True); sys.exit(2)
PH={
"headline": "FSR ON 5700 XT \u2014 Series 4.9 of the Remaining Libraries Program, ACTIVATED Dec 15, 2026 (Cory's final go). LINUX HALF: the wall proof \u2014 FSR 4's INT8 path demonstrably running on gfx1010 (RX 5700 XT) in the FidelityFX SDK samples under Vulkan, the clean-room testbed. FSR 1/2/3 already officially support RDNA1 \u2014 NOT the target; the target is the RDNA4-gated ML upscaler via INT8. THE TRAP: silent fallback to FSR3 on unsupported cards \u2014 only the watermark (FSR4-i8 / FSR4-i8-2 / FSR4L-i8) counts as proof of which model ran. Split approved by Cory: start in Linux, finish in Windows (First Descendant game stage, separate go, NOT this phase; measurements do not carry across the OS switch). Q-tip stays down. Record: record-fsr-5700xt.md.",
"items":[
 {"name":"Tab live (FSR ON 5700 XT; finished Q-TIP 2026 TESTS tab removed in the same patch) + recon: FidelityFX SDK presence/version, OptiScaler presence, Proton/VKD3D versions, Vulkan ICD state, 5700 power state","note":"Tab live first, per the gate. Recon running.","state":"running"},
 {"name":"Acquire what is missing: FidelityFX SDK + OptiScaler 0.9.5 (detached transfers \u2014 downloads never hold the job slot)","note":"Not started.","state":"pending"},
 {"name":"SDK-sample route: build/configure the FidelityFX FSR4 INT8 path under Vulkan; run on gfx1010 (card name-asserted, 5700 power/control=on first, no iGPU); sample output + frames captured as evidence","note":"Not started.","state":"pending"},
 {"name":"OptiScaler force-enable route (whichever route lands the proof first wins; serial, not parallel): Fsr4ForceEnableInt8=3 (INT8 Lite) + Fsr4EnableWatermark=true under Proton/VKD3D on gfx1010 \u2014 the watermark text is the verdict","note":"Not started.","state":"pending"},
 {"name":"Verdict + record record-fsr-5700xt.md: which model provably ran (watermark evidence), card name-asserts, timings if measurable, network-watch result, verbatim walls where blocked, and what the Windows finish needs","note":"Not started.","state":"pending"}],
"updated":datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")}
p=os.path.join(JL,"opt-fsr-phases.json")
if os.path.exists(p):
    prev=json.load(open(p)); print("EXISTS_OK",p,len(prev.get("items",[])), flush=True)
else:
    open(p,"w",encoding="utf-8").write(json.dumps(PH, ensure_ascii=False)+"\n"); print("WROTE",p,os.path.getsize(p), flush=True)
src=open(SRC).read(); print("SRC_LEN",len(src), flush=True)
shutil.copy2(SRC,BAK); print("BACKUP",BAK, flush=True)
# --- anchor-flexible swap qtip -> fsr, all in memory; write only at the end ---
lines=src.split("\n")
hit=[i for i,l in enumerate(lines) if "if key not in" in l and '"qtip"' in l]
must(len(hit)==1, f"whitelist anchor count {len(hit)}")
i=hit[0]
must('"scene"' in lines[i] and '"pullback"' in lines[i], "whitelist missing scene/pullback (unexpected source state)")
must('"fsr"' not in lines[i], "fsr already in whitelist")
lines[i]=lines[i].replace('"qtip"','"fsr"',1)
must('"fsr"' in lines[i] and '"qtip"' not in lines[i], "whitelist edit failed")
print("WHITELIST_LINE:", lines[i].strip()[:170], flush=True)
src="\n".join(lines)
def rep(old,new,count=1):
    global src
    n=src.count(old); must(n==count, f"anchor count {n}!={count} for: {old[:90]!r}")
    src=src.replace(old,new)
rep('<button class="tab" id="tabOptQtip">Q-TIP 2026 TESTS</button>','<button class="tab" id="tabOptFsr">FSR ON 5700 XT</button>')
rep('<div id="pageOptQtip" style="display:none"><div id="opt-qtip">loading\u2026</div></div>',
    '<div id="pageOptFsr" style="display:none"><div id="opt-fsr">loading\u2026</div></div>')
rep("document.getElementById('pageOptQtip').style.display=t=='optqtip'?'block':'none';",
    "document.getElementById('pageOptFsr').style.display=t=='optfsr'?'block':'none';")
rep("document.getElementById('tabOptQtip').className='tab'+(t=='optqtip'?' on':'');",
    "document.getElementById('tabOptFsr').className='tab'+(t=='optfsr'?' on':'');")
rep("document.getElementById('tabOptQtip').onclick=()=>show('optqtip');",
    "document.getElementById('tabOptFsr').onclick=()=>show('optfsr');")
m2=re.search(r"const OPTKEYS=\[[^\]]*\];", src)
must(m2 is not None, "OPTKEYS not found")
must("'qtip'" in m2.group(0) and "'scene'" in m2.group(0) and "'pullback'" in m2.group(0), "OPTKEYS unexpected contents: "+m2.group(0))
must("'fsr'" not in m2.group(0), "fsr already in OPTKEYS")
src=src[:m2.start()]+m2.group(0).replace("'qtip'","'fsr'",1)+src[m2.end():]
print("OPTKEYS:", re.search(r"const OPTKEYS=\[[^\]]*\];", src).group(0), flush=True)
rep("qtip:'Q-TIP 2026 TESTS'","fsr:'FSR ON 5700 XT'")
open(SRC,"w").write(src); print("NEW_SRC_LEN",len(src), flush=True)
r=subprocess.run([sys.executable,"-m","py_compile",SRC],capture_output=True,text=True); print("PY_COMPILE_RC",r.returncode,r.stdout,r.stderr, flush=True)
must(r.returncode==0, "py_compile failed")
for needle in ["tabOptFsr","pageOptFsr","opt-fsr","optfsr","'fsr'","FSR ON 5700 XT","tabOptScene","SCENE PILOT","tabOptPullback","PULLBACK","tabOptPlan","tabOptPower","tabOptHiptensor","tabOptRocjpeg","tabJobs","tabMon"]:
    print("HAS",needle,src.count(needle), flush=True); must(src.count(needle)>=1, "missing "+needle)
for gone in ["tabOptQtip","pageOptQtip","optqtip","opt-qtip","Q-TIP 2026 TESTS"]:
    print("GONE",gone,src.count(gone), flush=True); must(src.count(gone)==0, "still present: "+gone)
AFTER=hashes()
for name,h in BEFORE.items(): must(AFTER.get(name)==h, "pre-existing phases changed: "+name)
print("PREEXISTING_PHASES_UNCHANGED",len(BEFORE), flush=True); print("PHASE_HASHES_AFTER",json.dumps(AFTER), flush=True)
WAITER=r'''
import time, json, urllib.request, subprocess, datetime
LOG="~/joe-link/restart-waiter.log"
def log(m):
    with open(LOG,"a") as f: f.write(datetime.datetime.now().isoformat()+" "+m+"\n")
log("waiter started (FSR ON 5700 XT tab, Q-TIP 2026 TESTS removed)")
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
print("WAITER_LAUNCHED",wp, flush=True); print("[done] fsr-tabpatch")
import time; print("PATCH_CAPTURE_HOLD",flush=True); time.sleep(25)
