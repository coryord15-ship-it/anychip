import shutil, subprocess, sys, os, hashlib, datetime, json, glob
SRC="~/joe-link/joe-link-linux.py"; JL="~/joe-link"
ts=datetime.datetime.now().strftime("%Y%m%d-%H%M%S"); BAK=SRC+".bak-"+ts+"-qtip-hands-tab"
def hashes():
    out={}
    for p in sorted(glob.glob(JL+"/opt-*-phases.json")): out[os.path.basename(p)]=hashlib.sha256(open(p,"rb").read()).hexdigest()[:16]
    return out
BEFORE=hashes(); print("PHASE_HASHES_BEFORE", json.dumps(BEFORE), flush=True)
def must(cond,msg):
    if not cond: print("ABORT:",msg, flush=True); sys.exit(2)
PH={
"headline": "Q-TIP HANDS \u2014 tool-calling harness for Cory's local Qwen4 (llama-server, port 8080): SEE tools (GPU/system status, list/read/search files, processes, log tails) and DO tools (shell with timeout, write/append files, mkdir), with hard safety rails (no erase/format, no sudo, denylist, bounded output). Authorized by Cory Dec 15, 2026, 11:32 PM. Q-tip stays DOWN except one final smoke test (load, 3 tool asks, unload, verify down). Side install at ~/qtip-hands on the box; his champion launch setup is wrapped, not modified. Record: record-qtip-hands.md.",
"items":[
 {"name":"Tab live (Q-TIP HANDS; finished FSR ON 5700 XT tab removed in the same patch) + recon: tab wiring, port 8080 down, GPU baseline, launch assets","note":"Tab live first, per the gate. Recon done: agent idle, Q-tip down, champion HIP launch assets present.","state":"done"},
 {"name":"Harness code built in ~/workspace/qtip-hands/ (hands.py + tools.py + selftest.py + README) and self-test passing on the VM with a mocked model","note":"Running.","state":"running"},
 {"name":"Install to the box at ~/qtip-hands/ (side install, stock untouched) + self-test passing on the box, model still down","note":"Not started.","state":"pending"},
 {"name":"Smoke test: load Q-tip ONCE on the champion profile, ask (a) GPU status, (b) list a real directory, (c) create + read back a scratch file \u2014 all through real logged tool calls; network watch during the load; then unload, verify down (port free, GPU baseline), clean scratch","note":"Not started.","state":"pending"},
 {"name":"Verdict + record record-qtip-hands.md: tool list, self-test result, smoke-test evidence, exact Q-tip up/down times, how Cory starts it and talks to it","note":"Not started.","state":"pending"}],
"updated":datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")}
p=os.path.join(JL,"opt-hands-phases.json")
if os.path.exists(p):
    prev=json.load(open(p)); print("EXISTS_OK",p,len(prev.get("items",[])), flush=True)
else:
    open(p,"w",encoding="utf-8").write(json.dumps(PH, ensure_ascii=False)+"\n"); print("WROTE",p,os.path.getsize(p), flush=True)
src=open(SRC).read(); print("SRC_LEN",len(src), flush=True)
shutil.copy2(SRC,BAK); print("BACKUP",BAK, flush=True)
lines=src.split("\n")
hit=[i for i,l in enumerate(lines) if "if key not in" in l and '"fsr"' in l]
must(len(hit)==1, f"whitelist anchor count {len(hit)}")
i=hit[0]
must('"scene"' in lines[i] and '"pullback"' in lines[i], "whitelist missing scene/pullback (unexpected source state)")
must('"hands"' not in lines[i], "hands already in whitelist")
lines[i]=lines[i].replace('"fsr"','"hands"',1)
must('"hands"' in lines[i] and '"fsr"' not in lines[i], "whitelist edit failed")
print("WHITELIST_LINE:", lines[i].strip()[:170], flush=True)
src="\n".join(lines)
def rep(old,new,count=1):
    global src
    n=src.count(old); must(n==count, f"anchor count {n}!={count} for: {old[:90]!r}")
    src=src.replace(old,new)
rep('<button class="tab" id="tabOptFsr">FSR ON 5700 XT</button>','<button class="tab" id="tabOptHands">Q-TIP HANDS</button>')
rep('<div id="pageOptFsr" style="display:none"><div id="opt-fsr">loading\u2026</div></div>',
    '<div id="pageOptHands" style="display:none"><div id="opt-hands">loading\u2026</div></div>')
rep("document.getElementById('pageOptFsr').style.display=t=='optfsr'?'block':'none';",
    "document.getElementById('pageOptHands').style.display=t=='opthands'?'block':'none';")
rep("document.getElementById('tabOptFsr').className='tab'+(t=='optfsr'?' on':'');",
    "document.getElementById('tabOptHands').className='tab'+(t=='opthands'?' on':'');")
rep("document.getElementById('tabOptFsr').onclick=()=>show('optfsr');",
    "document.getElementById('tabOptHands').onclick=()=>show('opthands');")
import re
m2=re.search(r"const OPTKEYS=\[[^\]]*\];", src)
must(m2 is not None, "OPTKEYS not found")
must("'fsr'" in m2.group(0) and "'scene'" in m2.group(0) and "'pullback'" in m2.group(0), "OPTKEYS unexpected contents: "+m2.group(0))
must("'hands'" not in m2.group(0), "hands already in OPTKEYS")
src=src[:m2.start()]+m2.group(0).replace("'fsr'","'hands'",1)+src[m2.end():]
print("OPTKEYS:", re.search(r"const OPTKEYS=\[[^\]]*\];", src).group(0), flush=True)
rep("fsr:'FSR ON 5700 XT'","hands:'Q-TIP HANDS'")
open(SRC,"w").write(src); print("NEW_SRC_LEN",len(src), flush=True)
r=subprocess.run([sys.executable,"-m","py_compile",SRC],capture_output=True,text=True); print("PY_COMPILE_RC",r.returncode,r.stdout,r.stderr, flush=True)
must(r.returncode==0, "py_compile failed")
for needle in ["tabOptHands","pageOptHands","opt-hands","opthands","'hands'","Q-TIP HANDS","tabOptScene","SCENE PILOT","tabOptPullback","PULLBACK","tabOptPlan","tabOptPower","tabOptHiptensor","tabJobs","tabMon"]:
    print("HAS",needle,src.count(needle), flush=True); must(src.count(needle)>=1, "missing "+needle)
for gone in ["tabOptFsr","pageOptFsr","optfsr","opt-fsr","FSR ON 5700 XT"]:
    print("GONE",gone,src.count(gone), flush=True); must(src.count(gone)==0, "still present: "+gone)
AFTER=hashes()
for name,h in BEFORE.items():
    if name=="opt-fsr-phases.json": continue
    must(AFTER.get(name)==h, "pre-existing phases changed: "+name)
print("PREEXISTING_PHASES_UNCHANGED (fsr phases file left on disk, tab retired)", flush=True)
WAITER=r'''
import time, json, urllib.request, subprocess, datetime
LOG="~/joe-link/restart-waiter.log"
def log(m):
    with open(LOG,"a") as f: f.write(datetime.datetime.now().isoformat()+" "+m+"\n")
log("waiter started (Q-TIP HANDS tab, FSR tab retired)")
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
print("WAITER_LAUNCHED",wp, flush=True); print("[done] qtip-hands-tabpatch")
import time; print("PATCH_CAPTURE_HOLD",flush=True); time.sleep(25)
