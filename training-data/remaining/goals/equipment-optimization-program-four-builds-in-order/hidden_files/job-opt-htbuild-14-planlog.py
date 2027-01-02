#!/usr/bin/env python3
import os, subprocess
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def out(s=""): print(s, flush=True)
def hb(s): print(f"[hb] {s}", flush=True)
def run(cmd, timeout=600, env=None):
    e=dict(os.environ); e.update(env or {})
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, executable="/bin/bash", env=e)
        return r.returncode, (r.stdout or "")+(r.stderr or "")
    except Exception as ex: return -9, f"ERR {ex}"
T="~/src/rocm-libraries/projects/hiptensor"
hb("ck_backend supportsArch (line ~195)")
rc,o=run(f"sed -n '185,240p' {T}/library/src/backends/ck/ck_backend.cpp")
out(o[-3500:])
hb("grade3: logger on (level all, file stderr), FP16 case only via env-free patch")
rc,o=run("""python3 - <<'PY'
src=open('~/htprobe/grade.cpp').read()
if 'hiptensorLoggerSetLevel' not in src:
    src=src.replace('  hiptensorHandle_t handle;','  hiptensorLoggerSetLevel((hiptensorLogLevel_t)0xFFFF);\\n  hiptensorLoggerSetFile(stderr);\\n  hiptensorHandle_t handle;')
open('~/htprobe/grade3.cpp','w').write(src)
print('patched')
PY""")
out(o[-300:])
SIDE="~/hiptensor-gfx1201-1036-install"
rc,o=run(f"/opt/rocm/bin/hipcc -O2 --offload-arch=gfx1201 -I{SIDE}/include -o ~/htprobe/grade3 ~/htprobe/grade3.cpp -L{SIDE}/lib -lhiptensor -Wl,-rpath,{SIDE}/lib 2>&1 | head -5; ls -la ~/htprobe/grade3 && echo OK", timeout=600)
out(o[-400:])
hb("run grade3 with library logging")
rc,o=run("~/htprobe/grade3 2>&1 | head -80", timeout=900, env={"HIP_VISIBLE_DEVICES":"0"})
out(f"RC={rc}\n"+o[-6000:])
out("[done] htbuild-planlog")
