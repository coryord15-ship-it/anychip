import shutil, subprocess, sys, os, hashlib, datetime, json, glob
SRC="~/joe-link/joe-link-linux.py"; JL="~/joe-link"
ts=datetime.datetime.now().strftime("%Y%m%d-%H%M%S"); BAK=SRC+".bak-"+ts+"-opt-vulkan-tab"
def hashes():
    out={}
    for p in sorted(glob.glob(JL+"/opt-*-phases.json")): out[os.path.basename(p)]=hashlib.sha256(open(p,"rb").read()).hexdigest()[:16]
    return out
BEFORE=hashes(); print("PHASE_HASHES_BEFORE", json.dumps(BEFORE))
NEWPH={
"headline": "VULKAN COMPARISON \u2014 Series 4.75 of the Remaining Libraries Program. Step outside ROCm: measure llama.cpp's Vulkan backend (ggml-vulkan) on the Mesa RADV stack on BOTH discrete cards (RX 9070 XT gfx1201 + RX 5700 XT gfx1010; iGPU excluded, devices name-asserted) and compare against the ROCm/HIP record, same-session interleaved where a comparison is claimed. Bottom line wanted: is Vulkan a real second lane for AnyChip, or a curiosity? One-shot benches only; Q-tip stays down. Record: record-vulkan-comparison.md.",
"items":[
 {"name":"Tab live (VULKAN COMPARISON; finished CHAMPION PROFILE tab removed in the same patch) + recon: Mesa/RADV + Vulkan versions, device enumeration, llama.cpp Vulkan build","note":"Tab live first, per the gate. Recon running.","state":"running"},
 {"name":"Qwen2.5-0.5B pp128/tg32 bench under Vulkan on BOTH cards vs HIP baselines on record (5700 XT: pp128 2,368 t/s, tg32 342 t/s) \u2014 HIP side re-run same-session interleaved where compared","note":"Not started.","state":"pending"},
 {"name":"9070 XT only: Qwen2.5-3B Q8_0 tg128 under Vulkan vs survey HIP figure 115.22 \u00b1 0.09 t/s \u2014 interleaved HIP re-run if a ratio is claimed","note":"Not started.","state":"pending"},
 {"name":"Correctness: same-prompt generation spot-check, Vulkan vs HIP, per card (greedy/temp-0, matched) \u2014 agreement or verbatim diff summary","note":"Not started.","state":"pending"},
 {"name":"Verdict + record record-vulkan-comparison.md: versions, device enumeration with name-asserts, per-card numbers, correctness, network-watch result, per-card verdicts + bottom line (real second lane or curiosity)","note":"Not started.","state":"pending"}],
"updated":"2026-12-14T17:25:00"}
TEXT=json.dumps(NEWPH)
p=os.path.join(JL,"opt-vulkan-phases.json")
if os.path.exists(p):
    prev=json.load(open(p)); print("EXISTS_OK",p,len(prev.get("items",[])))
else:
    open(p,"w",encoding="utf-8").write(TEXT+"\n"); print("WROTE",p,os.path.getsize(p))
src=open(SRC).read(); print("SRC_LEN",len(src)); shutil.copy2(SRC,BAK); print("BACKUP",BAK)
def rep(old,new,count=1):
    global src
    n=src.count(old); assert n==count, f"anchor count {n}!={count} for: {old[:90]!r}"; src=src.replace(old,new)
rep('    if key not in ("plan", "llama", "hollow", "trunkmix", "lib9070", "sweep", "power", "grab", "hiptensor", "rocjpeg", "champion"):',
    '    if key not in ("plan", "llama", "hollow", "trunkmix", "lib9070", "sweep", "power", "grab", "hiptensor", "rocjpeg", "vulkan"):')
rep('<button class="tab" id="tabOptChampion">CHAMPION PROFILE</button>','<button class="tab" id="tabOptVulkan">VULKAN COMPARISON</button>')
rep('<div id="pageOptChampion" style="display:none"><div id="opt-champion">loading\u2026</div></div>',
    '<div id="pageOptVulkan" style="display:none"><div id="opt-vulkan">loading\u2026</div></div>')
rep("document.getElementById('pageOptChampion').style.display=t=='optchampion'?'block':'none';",
    "document.getElementById('pageOptVulkan').style.display=t=='optvulkan'?'block':'none';")
rep("document.getElementById('tabOptChampion').className='tab'+(t=='optchampion'?' on':'');",
    "document.getElementById('tabOptVulkan').className='tab'+(t=='optvulkan'?' on':'');")
rep("document.getElementById('tabOptChampion').onclick=()=>show('optchampion');",
    "document.getElementById('tabOptVulkan').onclick=()=>show('optvulkan');")
rep("const OPTKEYS=['plan','power','hiptensor','rocjpeg','champion'];","const OPTKEYS=['plan','power','hiptensor','rocjpeg','vulkan'];")
rep("rocjpeg:'ROCJPEG/DECODE',champion:'CHAMPION PROFILE'};","rocjpeg:'ROCJPEG/DECODE',vulkan:'VULKAN COMPARISON'};")
open(SRC,"w").write(src); print("NEW_SRC_LEN",len(src))
r=subprocess.run([sys.executable,"-m","py_compile",SRC],capture_output=True,text=True); print("PY_COMPILE_RC",r.returncode,r.stdout,r.stderr); assert r.returncode==0
for needle in ["tabOptVulkan","pageOptVulkan","opt-vulkan","optvulkan","'vulkan'",'"vulkan"',"VULKAN COMPARISON","tabOptPlan","tabOptPower","tabOptHiptensor","tabOptRocjpeg","tabJobs","tabMon"]:
    print("HAS",needle,src.count(needle)); assert src.count(needle)>=1, needle
for gone in ["tabOptChampion","pageOptChampion","optchampion","opt-champion","CHAMPION PROFILE"]:
    print("GONE",gone,src.count(gone)); assert src.count(gone)==0, gone
AFTER=hashes()
for name,h in BEFORE.items(): assert AFTER.get(name)==h, "pre-existing phases changed: "+name
print("PREEXISTING_PHASES_UNCHANGED",len(BEFORE)); print("PHASE_HASHES_AFTER",json.dumps(AFTER))
WAITER=r'''
import time, json, urllib.request, subprocess, datetime
LOG="~/joe-link/restart-waiter.log"
def log(m):
    with open(LOG,"a") as f: f.write(datetime.datetime.now().isoformat()+" "+m+"\n")
log("waiter started (VULKAN COMPARISON tab, CHAMPION PROFILE removed)")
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
print("WAITER_LAUNCHED",wp); print("[done] vulkan-tabpatch")
import time; print("PATCH_CAPTURE_HOLD",flush=True); time.sleep(25)
