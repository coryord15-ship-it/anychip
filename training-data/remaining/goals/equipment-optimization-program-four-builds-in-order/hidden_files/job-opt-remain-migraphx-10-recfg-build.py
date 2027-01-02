import subprocess, time, os
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def run(c,timeout=3300):
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=timeout); return r.returncode,(r.stdout+r.stderr).strip()
rc,o=run("cmake -S ~/src/AMDMIGraphX -B ~/migraphx-build -DCMAKE_CXX_FLAGS=-I~/migraphx-deps/install/include -DCMAKE_C_FLAGS=-I~/migraphx-deps/install/include >> ~/migraphx-configure.log 2>&1; echo RECFG_RC=$?; tail -3 ~/migraphx-configure.log",timeout=600)
print(o[-1200:])
rc,o=run("cd ~/migraphx-build && timeout 2900 ninja -j8 >> ~/migraphx-build.log 2>&1; echo BUILD_SLICE_RC=$?; grep 'error:' ~/migraphx-build.log | sort -u | head -5; grep -oE '^\\[[0-9]+/[0-9]+\\]' ~/migraphx-build.log | tail -1; tail -c 600 ~/migraphx-build.log",timeout=3200)
print(o[-3000:])
print("[done] recfg-build")
print("HOLD",flush=True); time.sleep(15)
