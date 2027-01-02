#!/usr/bin/env python3
import subprocess
def run(c,t=600):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t); return (r.stdout+r.stderr).strip()
    except Exception as e: return f"ERR {e}"
print(run(r"""/opt/rocm/bin/hipcc -O2 --offload-arch=gfx1010 --offload-arch=gfx1201 -o /tmp/st2m /tmp/st2.cpp 2>&1 | tail -1; echo "== multi-arch exe =="; timeout 60 /tmp/st2m; echo rc=$?
echo "== multi-arch rocrand lib bundles =="; /opt/rocm/bin/roc-obj-ls ~/rocrand-gfx1010multi-install/lib/librocrand.so.1.1 2>/dev/null | grep -o 'gfx[0-9]*' | sort | uniq -c
echo "== single rocrand lib bundles =="; /opt/rocm/bin/roc-obj-ls ~/rocrand-gfx1010-install/lib/librocrand.so.1.1 2>/dev/null | grep -o 'gfx[0-9]*' | sort | uniq -c
echo "== multi-arch rocrand rerun =="; timeout 60 ~/hollow-libs/grade-rocrand/randm 1 5700 /tmp; echo rc=$?
""", t=600))
print("[done] stubtest2")
