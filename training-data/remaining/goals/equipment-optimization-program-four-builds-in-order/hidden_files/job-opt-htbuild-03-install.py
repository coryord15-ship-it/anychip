#!/usr/bin/env python3
import os, subprocess
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def out(s=""): print(s, flush=True)
def hb(s): print(f"[hb] {s}", flush=True)
def run(cmd, timeout=900):
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, executable="/bin/bash")
        return r.returncode, (r.stdout or "")+(r.stderr or "")
    except Exception as ex: return -9, f"ERR {ex}"
hb("install to side prefix")
rc,o=run("nice -n 10 cmake --install ~/htbuild > ~/htbuild-install.log 2>&1; echo INSTALL_RC=$?; tail -5 ~/htbuild-install.log", timeout=1200)
out(o[-1000:])
hb("installed tree")
rc,o=run("find ~/hiptensor-gfx1201-1036-install -maxdepth 3 | sort | head -40; echo ===; ls -la ~/hiptensor-gfx1201-1036-install/lib/libhiptensor* 2>/dev/null; du -sh ~/hiptensor-gfx1201-1036-install")
out(o[-2500:])
hb("arch strings inventory of the NEW lib (compare: stock was gfx90a=41, gfx1201=1, gfx1036=0)")
rc,o=run("L=$(ls ~/hiptensor-gfx1201-1036-install/lib/libhiptensor.so.*.* 2>/dev/null | head -1); echo LIB=$L; for a in gfx90a gfx942 gfx1010 gfx1036 gfx1201; do printf '%s=%s ' $a $(strings $L | grep -w -c $a); done; echo")
out(o[-800:])
hb("stock /opt/rocm untouched? hash compare vs baseline recorded at configure")
rc,o=run("sha256sum /opt/rocm/lib/libhiptensor.so.0.1.70204; cat ~/htbuild-stock-sha.txt; cd ~/src/rocm-libraries && git status --porcelain | head -3; echo TREE_CLEAN_IF_EMPTY")
out(o[-800:])
out("[done] htbuild-install")
