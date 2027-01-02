import shutil, subprocess, sys, os, hashlib, datetime, json, glob
SRC="~/joe-link/joe-link-linux.py"; JL="~/joe-link"
ts=datetime.datetime.now().strftime("%Y%m%d-%H%M%S"); BAK=SRC+".bak-"+ts+"-opt-pullback-tab"
def hashes():
    out={}
    for p in sorted(glob.glob(JL+"/opt-*-phases.json")): out[os.path.basename(p)]=hashlib.sha256(open(p,"rb").read()).hexdigest()[:16]
    return out
BEFORE=hashes(); print("PHASE_HASHES_BEFORE", json.dumps(BEFORE), flush=True)
PH={
"headline": "THE PULLBACK \u2014 epic-scale scene test (Cory, Dec 14, 11:13 PM): one continuous pullback, ground jets -> descending swarm -> mothership -> fleet -> the six-hull swirling mega-ship. EVERYTHING on Cory's PC: build, sim, render on the RX 9070 XT (tarball Blender 4.0.2, Eevee). Live tracker overlay in the screen recording; timing.json per stage. Pilot gate first (swarm beat, reduced res, identical path, recording must verify VALID). Full run renders TWICE for the grade: stock env vs our-profile env, side-by-side + pixel-diff + timing table. Q-tip unloads only with the flag planted here first, reloads + verifies after each render block. Record: record-pullback-scene.md.",
"items":[
 {"name":"Tab live (PULLBACK added; all pre-existing tabs/phases untouched)","note":"Tab gate first, before any box job in this series.","state":"running"},
 {"name":"Generator package authored + transferred to the box; tarball Blender 4.0.2 verified","note":"Not started.","state":"pending"},
 {"name":"PILOT GATE: swarm beat at reduced res through the identical path (build -> tracker -> recording -> render -> assemble); recording verified VALID (duration + extractable non-black frames)","note":"Not started.","state":"pending"},
 {"name":"Pilot delivered: pullback-pilot.mp4 + timing json in the goal files/","note":"Not started.","state":"pending"},
 {"name":"Q-TIP UNLOAD FLAG for pilot render block (planted in the open before any unload)","note":"Not started.","state":"pending"},
 {"name":"FULL RUN pass A \u2014 STOCK env (1920x1080 Eevee, identical scene/frames)","note":"Not started.","state":"pending"},
 {"name":"FULL RUN pass B \u2014 OUR-PROFILE env (identical scene/frames; only config changes) + comparison: side-by-side frames, pixel-diff, timing table","note":"Not started. Honesty note: Eevee on Blender 4.0 renders via OpenGL/Mesa \u2014 hipBLASLt picks, the GSU guard and the Vulkan profile cannot engage in this render; the only optimization surface is GL driver threading (mesa_glthread). A wash is a reportable finding.","state":"pending"},
 {"name":"Q-tip reloaded + verified after each render block; left UP","note":"Not started.","state":"pending"},
 {"name":"Record record-pullback-scene.md complete with verdicts (build / pilot / recording / full render / grade)","note":"Not started.","state":"pending"}],
"updated":datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")}
p=os.path.join(JL,"opt-pullback-phases.json")
if os.path.exists(p):
    prev=json.load(open(p)); print("EXISTS_OK",p,len(prev.get("items",[])), flush=True)
else:
    open(p,"w",encoding="utf-8").write(json.dumps(PH)+"\n"); print("WROTE",p,os.path.getsize(p), flush=True)
src=open(SRC).read(); print("SRC_LEN",len(src), flush=True)
shutil.copy2(SRC,BAK); print("BACKUP",BAK, flush=True)
def must(cond,msg):
    if not cond: print("ABORT:",msg, flush=True); sys.exit(2)
# --- programmatic, anchor-flexible edits (all in memory; write only at the end) ---
lines=src.split("\n")
# 1) key whitelist line: add "pullback"
hit=[i for i,l in enumerate(lines) if "if key not in" in l and '"qtip"' in l]
must(len(hit)==1, f"key-whitelist anchor count {len(hit)}")
i=hit[0]; must('"pullback"' not in lines[i], "pullback already in whitelist")
lines[i]=lines[i].replace(':', ':', 1)
lines[i]=lines[i].replace('):', ', "pullback"):', 1) if '"):' in lines[i] else lines[i]
if '"pullback"' not in lines[i]:
    # fallback: insert before the closing paren of the tuple
    j=lines[i].rfind(")")
    lines[i]=lines[i][:j]+', "pullback"'+lines[i][j:]
must('"pullback"' in lines[i], "whitelist edit failed")
print("WHITELIST_LINE:", lines[i].strip()[:160], flush=True)
src="\n".join(lines)
# 2) tab button after the SCENE PILOT button
anchor='<button class="tab" id="tabOptScene">SCENE PILOT</button>'
must(src.count(anchor)==1, f"scene button anchor count {src.count(anchor)}")
must('id="tabOptPullback"' not in src, "pullback button already present")
src=src.replace(anchor, anchor+'<button class="tab" id="tabOptPullback">PULLBACK</button>',1)
# 3) page div after the scene page div
import re
m=re.search(r'<div id="pageOptScene".*?</div></div>', src)
must(m is not None, "scene page div not found")
must('id="pageOptPullback"' not in src, "pullback page already present")
src=src[:m.end()]+"\n"+'<div id="pageOptPullback" style="display:none"><div id="opt-pullback">loading\u2026</div></div>'+src[m.end():]
# 4) show() display line for scene -> add pullback line after it
anchor2="document.getElementById('pageOptScene').style.display=t=='optscene'?'block':'none';"
must(src.count(anchor2)==1, f"show-display anchor count {src.count(anchor2)}")
src=src.replace(anchor2, anchor2+"\ndocument.getElementById('pageOptPullback').style.display=t=='optpullback'?'block':'none';",1)
# 5) tab class line
anchor3="document.getElementById('tabOptScene').className='tab'+(t=='optscene'?' on':'');"
must(src.count(anchor3)==1, f"tab-class anchor count {src.count(anchor3)}")
src=src.replace(anchor3, anchor3+"\ndocument.getElementById('tabOptPullback').className='tab'+(t=='optpullback'?' on':'');",1)
# 6) onclick line
anchor4="document.getElementById('tabOptScene').onclick=()=>show('optscene');"
must(src.count(anchor4)==1, f"onclick anchor count {src.count(anchor4)}")
src=src.replace(anchor4, anchor4+"\ndocument.getElementById('tabOptPullback').onclick=()=>show('optpullback');",1)
# 7) OPTKEYS list
m2=re.search(r"const OPTKEYS=\[[^\]]*\];", src)
must(m2 is not None, "OPTKEYS not found")
must("'pullback'" not in m2.group(0), "pullback already in OPTKEYS")
src=src[:m2.start()]+m2.group(0)[:-2]+",'pullback'];"+src[m2.end():]
# 8) label map: after scene:'SCENE PILOT'
anchor5="scene:'SCENE PILOT'"
must(src.count(anchor5)==1, f"label anchor count {src.count(anchor5)}")
src=src.replace(anchor5, anchor5+",pullback:'PULLBACK'",1)
open(SRC,"w").write(src); print("NEW_SRC_LEN",len(src), flush=True)
r=subprocess.run([sys.executable,"-m","py_compile",SRC],capture_output=True,text=True); print("PY_COMPILE_RC",r.returncode,r.stdout,r.stderr, flush=True)
must(r.returncode==0, "py_compile failed")
for needle in ["tabOptPullback","pageOptPullback","opt-pullback","optpullback","'pullback'","PULLBACK","tabOptScene","SCENE PILOT","tabOptQtip","Q-TIP 2026 TESTS","tabJobs","tabMon"]:
    print("HAS",needle,src.count(needle), flush=True); must(src.count(needle)>=1, "missing "+needle)
AFTER=hashes()
for name,h in BEFORE.items(): must(AFTER.get(name)==h, "pre-existing phases changed: "+name)
print("PREEXISTING_PHASES_UNCHANGED",len(BEFORE), flush=True); print("PHASE_HASHES_AFTER",json.dumps(AFTER), flush=True)
# --- detached idle-gap restart waiter (same pattern as the SCENE tab job) ---
WAITER=r'''
import time, json, urllib.request, subprocess, datetime
LOG="~/joe-link/restart-waiter.log"
def log(m):
    with open(LOG,"a") as f: f.write(datetime.datetime.now().isoformat()+" "+m+"\n")
log("waiter started (PULLBACK tab)")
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
            except Exception as e: log(f"post-restart ping err {e}")
            break
    else:
        quiet=0
    time.sleep(20)
log("waiter done")
'''
open("~/joe-link/restart-waiter-pullback.py","w").write(WAITER)
subprocess.Popen(["/usr/bin/nohup",sys.executable,"~/joe-link/restart-waiter-pullback.py"], stdout=open("~/joe-link/restart-waiter-pullback.out","ab"), stderr=subprocess.STDOUT, start_new_session=True)
print("RESTART_WAITER_LAUNCHED", flush=True)
print("[done] pullback-tabpatch")
