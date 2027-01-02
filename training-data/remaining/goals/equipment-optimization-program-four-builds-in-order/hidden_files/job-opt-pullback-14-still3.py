import subprocess, os, time
def run(c,t=120,env=None):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t,env=env); return (r.stdout+r.stderr).strip(), r.returncode
    except Exception as e: return "ERR "+str(e), -1
GEN="~/pullback-generator"
RUN="~/pullback-runs/fix3"
os.makedirs(RUN, exist_ok=True)
os.makedirs(GEN+"/renders/still", exist_ok=True)
# proven GUI-wrapper pattern: wrapper injects a quit script after pb_build.py
open(RUN+"/quit_blender.py","w").write("import bpy, time\ntime.sleep(2)\nbpy.ops.wm.quit_blender()\n")
wrap='''#!/usr/bin/env python3
import sys, os
args=[a for a in sys.argv[1:] if a!="-b"]
if "--" in args:
    i=args.index("--"); args=args[:i]+["--python","'''+RUN+'''/quit_blender.py"]+args[i:]
os.execv("~/blender-4.0.2-linux-x64/blender", ["blender","--enable-autoexec","--window-geometry","60","30","1560","940"]+args)
'''
open(RUN+"/blender-gui","w").write(wrap); os.chmod(RUN+"/blender-gui",0o755)
env={**os.environ,"DISPLAY":":0","XDG_RUNTIME_DIR":"/run/user/1000",
     "DBUS_SESSION_BUS_ADDRESS":"unix:path=/run/user/1000/bus",
     "PB_MODE":"pilot","PB_STILL_FRAME":"48","OUTDIR":"renders/still",
     "RESX":"960","RESY":"540","SAMPLES":"8","CONFIG":"stock",
     "STATUS":GEN+"/status.json"}
out,rc=run(f"cd {GEN} && rm -f renders/still/still_0048.png && {RUN}/blender-gui --python pb_build.py -- pb", t=1500, env=env)
print("BLENDER_EXIT", rc, flush=True)
for line in out.splitlines():
    if any(k in line for k in ("BUILD DONE","STILL DONE","Error","error","Traceback","Segmentation")):
        print("LOG>", line, flush=True)
print("STILL_LS", run(f"ls -l {GEN}/renders/still/; md5sum {GEN}/renders/still/still_0048.png 2>/dev/null")[0], flush=True)
print("FRAG", run(f"cat {GEN}/renders/still/build_render_timing.json 2>/dev/null")[0], flush=True)
# fetch server for the VM (killed by a later job)
run("pkill -f 'http.server 8899'; sleep 1")
subprocess.Popen(["python3","-m","http.server","8899","--bind","<tailscale-ip>","--directory",GEN],
                 stdout=open("/tmp/pb-http.log","ab"), stderr=subprocess.STDOUT, start_new_session=True)
time.sleep(2)
print("FETCH_SERVER", run("curl -s -m 5 -o /dev/null -w '%{http_code}' http://<tailscale-ip>:8899/renders/still/still_0048.png")[0], flush=True)
print("[done] pullback-still3")
