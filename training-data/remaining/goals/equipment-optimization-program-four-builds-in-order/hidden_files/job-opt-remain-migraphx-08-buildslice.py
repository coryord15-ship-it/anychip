import subprocess, time, os, sys
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
SLICE=sys.argv[0] if False else ""
def run(c,timeout=3300):
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=timeout); return r.returncode,(r.stdout+r.stderr).strip()
rc,o=run("cd ~/migraphx-build && timeout 3000 ninja -j8 >> ~/migraphx-build.log 2>&1; echo BUILD_SLICE_RC=$?; tail -c 1200 ~/migraphx-build.log; echo ---PROGRESS---; grep -oE '^\\[[0-9]+/[0-9]+\\]' ~/migraphx-build.log | tail -1; ls ~/migraphx-build/bin/ ~/migraphx-build/lib/ 2>/dev/null | head -20",timeout=3300)
print(o[-4000:])
print("[done] buildslice")
print("HOLD",flush=True); time.sleep(15)
