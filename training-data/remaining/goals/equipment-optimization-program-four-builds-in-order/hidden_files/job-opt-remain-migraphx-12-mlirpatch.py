import subprocess, time, os
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def run(c,timeout=3300):
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=timeout); return r.returncode,(r.stdout+r.stderr).strip()
S="~/src/AMDMIGraphX"
rc,o=run(f"grep -n 'mlir-c\\|MIGRAPHX_MLIR\\|Mlir\\|MLIR' {S}/src/targets/gpu/mlir.cpp | head -30; echo ---FUSE---; grep -n 'mlir-c\\|MIGRAPHX_MLIR' {S}/src/targets/gpu/fuse_mlir.cpp | head -15; echo ---HPP---; grep -n 'mlir\\|MLIR' {S}/src/targets/gpu/include/migraphx/gpu/mlir.hpp | head")
print(o[-2500:])
PATCH=r'''
import re
for f in ["~/src/AMDMIGraphX/src/targets/gpu/mlir.cpp","~/src/AMDMIGraphX/src/targets/gpu/fuse_mlir.cpp"]:
    s=open(f).read(); orig=s
    s=s.replace("#include <mlir-c/Dialect/RockEnums.h>\n","#ifdef MIGRAPHX_MLIR\n#include <mlir-c/Dialect/RockEnums.h>\n#endif\n")
    if s!=orig: open(f,"w").write(s); print("PATCHED",f)
    else: print("NOCHANGE",f)
'''
open("/tmp/patch.py","w").write(PATCH); rc,o=run("python3 /tmp/patch.py"); print(o)
rc,o=run("cd ~/migraphx-build && timeout 2900 ninja -j8 >> ~/migraphx-build2.log 2>&1; echo BUILD2_RC=$?; grep 'error:' ~/migraphx-build2.log | sort -u | head -6; grep -oE '^\\[[0-9]+/[0-9]+\\]' ~/migraphx-build2.log | tail -1; tail -c 500 ~/migraphx-build2.log",timeout=3200)
print(o[-3000:])
print("[done] mlirpatch-build")
print("HOLD",flush=True); time.sleep(15)
