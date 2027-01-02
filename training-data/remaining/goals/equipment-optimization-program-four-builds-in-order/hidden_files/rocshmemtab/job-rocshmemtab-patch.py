import shutil, subprocess, sys, os, hashlib, datetime, json, glob
SRC="~/joe-link/joe-link-linux.py"; JL="~/joe-link"
ts=datetime.datetime.now().strftime("%Y%m%d-%H%M%S"); BAK=SRC+".bak-"+ts+"-opt-rocshmem-tab"
def hashes():
    out={}
    for p in sorted(glob.glob(JL+"/opt-*-phases.json")): out[os.path.basename(p)]=hashlib.sha256(open(p,"rb").read()).hexdigest()[:16]
    return out
BEFORE=hashes(); print("PHASE_HASHES_BEFORE", json.dumps(BEFORE))
RS_TEXT = '{"headline": "rocSHMEM — Series 2 of the Remaining Libraries Program, FULL BUILD-OUT (Cory, Dec 14: \'we\'re gonna build it out because multi PC is coming via USB ports\'). Build 5 sweep: NOT INSTALLED on any chip and no source tree on the box. This series: fetch upstream ROCm/rocSHMEM source (detached transfer), recon its backends/deps, build for gfx1201 + gfx1010 to a side prefix (stock untouched) working through alternate configurations before any blocked verdict, then grade: init/teardown per card + a cross-device put/get round-trip BETWEEN the two cards, verified on the far side, both directions. Record: record-rocshmem.md, incl. what rocSHMEM expects from its interconnect and what a USB4/Thunderbolt multi-PC setup would have to provide.", "items": [{"name": "Fetch upstream rocSHMEM source (detached background transfer to ~/src/rocshmem; ref matching ROCm 7.2.4 if one exists) + recon: MPI/IB-verbs/GDA vs reverse-proxy backends, CMake backend options, GPU target handling", "note": "Not started — tab went live first, per Cory\'s rule.", "state": "pending"}, {"name": "Configure attempts for gfx1201 + gfx1010 (at least two distinct configurations — backend/transport/MPI choices — before blocked-with-reason is accepted); build deps via apt documented", "note": "Not started.", "state": "pending"}, {"name": "Build + install to side prefix under ~ (stock /opt/rocm untouched, hash-verified)", "note": "Not started.", "state": "pending"}, {"name": "Init/teardown per card: rocshmem_init/finalize with the card as PE, name-asserted (gfx1201 RX 9070 XT / gfx1010 RX 5700 XT, power/control=on first)", "note": "Not started.", "state": "pending"}, {"name": "Cross-device put/get: PE on one card puts a known pattern into the symmetric heap; far card reads back and verifies every value; then reverse direction. Bytes + verification per direction", "note": "Not started.", "state": "pending"}, {"name": "Verdict record record-rocshmem.md: per-card + cross-device verdicts, configs attempted with verbatim errors, packages installed, stock-untouched check, + the forward section: what rocSHMEM expects from its interconnect and what USB-class multi-PC links must provide", "note": "Not started.", "state": "pending"}], "updated": "2026-12-14T14:52:00"}'
p=os.path.join(JL,"opt-rocshmem-phases.json"); parsed=json.loads(RS_TEXT); assert len(parsed.get("items",[]))==6
if os.path.exists(p):
    prev=json.load(open(p)); assert len(prev.get("items",[]))==6; print("EXISTS_OK",p)
else:
    open(p,"w",encoding="utf-8").write(RS_TEXT+"\n"); print("WROTE",p,os.path.getsize(p))
src=open(SRC).read(); print("SRC_LEN",len(src)); shutil.copy2(SRC,BAK); print("BACKUP",BAK)
def rep(old,new,count=1):
    global src
    n=src.count(old); assert n==count, f"anchor count {n}!={count} for: {old[:90]!r}"; src=src.replace(old,new)
# whitelist: hipdnn -> rocshmem
rep('    if key not in ("plan", "llama", "hollow", "trunkmix", "lib9070", "sweep", "power", "grab", "hiptensor", "rocjpeg", "hipdnn"):',
    '    if key not in ("plan", "llama", "hollow", "trunkmix", "lib9070", "sweep", "power", "grab", "hiptensor", "rocjpeg", "rocshmem"):')
# tab button: remove HIPDNN, add ROCSHMEM
rep('<button class="tab" id="tabOptRocjpeg">ROCJPEG/DECODE</button><button class="tab" id="tabOptHipdnn">HIPDNN</button><button class="tab" id="tabJobs">JOBS</button>',
    '<button class="tab" id="tabOptRocjpeg">ROCJPEG/DECODE</button><button class="tab" id="tabOptRocshmem">ROCSHMEM</button><button class="tab" id="tabJobs">JOBS</button>')
# page div: remove hipdnn div, add rocshmem div after rocjpeg div
rep('<div id="pageOptRocjpeg" style="display:none"><div id="opt-rocjpeg">loading\u2026</div></div>' + chr(10) + '<div id="pageOptHipdnn" style="display:none"><div id="opt-hipdnn">loading\u2026</div></div>',
    '<div id="pageOptRocjpeg" style="display:none"><div id="opt-rocjpeg">loading\u2026</div></div>' + chr(10) + '<div id="pageOptRocshmem" style="display:none"><div id="opt-rocshmem">loading\u2026</div></div>')
# show() toggles
rep("document.getElementById('pageOptHipdnn').style.display=t=='opthipdnn'?'block':'none';",
    "document.getElementById('pageOptRocshmem').style.display=t=='optrocshmem'?'block':'none';")
rep("document.getElementById('tabOptHipdnn').className='tab'+(t=='opthipdnn'?' on':'');",
    "document.getElementById('tabOptRocshmem').className='tab'+(t=='optrocshmem'?' on':'');")
rep("document.getElementById('tabOptHipdnn').onclick=()=>show('opthipdnn');",
    "document.getElementById('tabOptRocshmem').onclick=()=>show('optrocshmem');")
# OPTKEYS / OPTLABELS
rep("const OPTKEYS=['plan','power','hiptensor','rocjpeg','hipdnn'];","const OPTKEYS=['plan','power','hiptensor','rocjpeg','rocshmem'];")
rep("const OPTLABELS={plan:'OPT PROGRAM',power:'POWER PROFILE',hiptensor:'HIPTENSOR',rocjpeg:'ROCJPEG/DECODE',hipdnn:'HIPDNN'};",
    "const OPTLABELS={plan:'OPT PROGRAM',power:'POWER PROFILE',hiptensor:'HIPTENSOR',rocjpeg:'ROCJPEG/DECODE',rocshmem:'ROCSHMEM'};")
open(SRC,"w").write(src); print("NEW_SRC_LEN",len(src))
r=subprocess.run([sys.executable,"-m","py_compile",SRC],capture_output=True,text=True); print("PY_COMPILE_RC",r.returncode,r.stdout,r.stderr); assert r.returncode==0
for needle in ["tabOptRocshmem","pageOptRocshmem","opt-rocshmem","optrocshmem","'rocshmem'",'"rocshmem"',"ROCSHMEM","tabOptPlan","tabOptPower","tabOptHiptensor","tabOptRocjpeg","tabJobs","tabMon"]:
    print("HAS",needle,src.count(needle)); assert src.count(needle)>=1, needle
for gone in ["tabOptHipdnn","pageOptHipdnn","opthipdnn","opt-hipdnn"]:
    print("GONE",gone,src.count(gone)); assert src.count(gone)==0, gone
AFTER=hashes()
for name,h in BEFORE.items(): assert AFTER.get(name)==h, "pre-existing phases changed: "+name
print("PREEXISTING_PHASES_UNCHANGED",len(BEFORE)); print("PHASE_HASHES_AFTER",json.dumps(AFTER))
WAITER=r"""
import time, json, urllib.request, subprocess, datetime
LOG="~/joe-link/restart-waiter.log"
def log(m):
    with open(LOG,"a") as f: f.write(datetime.datetime.now().isoformat()+" "+m+"\n")
log("waiter started (ROCSHMEM tab, HIPDNN removed)")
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
print("WAITER_LAUNCHED",wp); print("[done] rocshmemtab-patch")
import time; print("PATCH_CAPTURE_HOLD",flush=True); time.sleep(25)
