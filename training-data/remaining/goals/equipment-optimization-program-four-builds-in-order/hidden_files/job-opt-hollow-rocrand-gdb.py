#!/usr/bin/env python3
import subprocess
def run(c,t=600):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t); return (r.stdout+r.stderr).strip()
    except Exception as e: return f"ERR {e}"
print("GDB_AVAIL", run("which gdb; ulimit -c unlimited; ls /tmp/core* ~/core* 2>/dev/null | head"))
print("BT", run("cd /tmp && gdb -batch -ex run -ex bt -ex 'info registers rip' --args ~/hollow-libs/grade-rocrand/rand 1 5700 /tmp 2>&1 | tail -40", t=600))
print("ENV_TRY", run("ROCR_DEBUG=1 timeout 60 ~/hollow-libs/grade-rocrand/rand 1 5700 /tmp 2>&1 | tail -15; echo rc=$?; HSA_ENABLE_SDMA=0 timeout 60 ~/hollow-libs/grade-rocrand/rand 1 5700 /tmp 2>&1 | tail -5; echo rc2=$?", t=300))
print("[done] gdb")
