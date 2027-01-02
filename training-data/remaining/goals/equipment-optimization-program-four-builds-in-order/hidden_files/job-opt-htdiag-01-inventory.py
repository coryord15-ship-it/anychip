#!/usr/bin/env python3
import os, subprocess, time
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def out(s=""): print(s, flush=True)
def hb(s): print(f"[hb] {s}", flush=True)
def run(cmd, timeout=600):
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, executable="/bin/bash")
        return r.returncode, (r.stdout or "")+(r.stderr or "")
    except Exception as ex: return -9, f"ERR {ex}"

LIB="/opt/rocm/lib/libhiptensor.so"
hb("lib identity")
rc,o=run(f"ls -la /opt/rocm/lib/libhiptensor*; echo ---; readlink -f {LIB}; echo ---; ls -la $(readlink -f {LIB})")
out(o[-1500:])
hb("roc-obj-ls arch inventory libhiptensor")
rc,o=run(f"/opt/rocm/bin/roc-obj-ls {LIB} 2>&1 | head -80; echo ===COUNT===; /opt/rocm/bin/roc-obj-ls {LIB} 2>&1 | grep -o 'gfx[0-9]*' | sort | uniq -c")
out(o[-3500:])
hb("gfx string counts libhiptensor")
rc,o=run(f"for a in gfx900 gfx906 gfx908 gfx90a gfx940 gfx942 gfx950 gfx1010 gfx1030 gfx1036 gfx1100 gfx1101 gfx1200 gfx1201; do printf '%s=' $a; strings {LIB} | grep -w -c $a; done")
out(o[-1200:])
hb("which rocm libs carry the exit message string")
rc,o=run("grep -l 'unsupported host device' /opt/rocm/lib/*.so /opt/rocm/lib/*.so.* 2>/dev/null; echo ---done")
out(o[-1200:])
hb("ldd libhiptensor")
rc,o=run(f"ldd {LIB} 2>&1 | head -40")
out(o[-2000:])
hb("CK runtime libs in /opt/rocm/lib")
rc,o=run("ls /opt/rocm/lib/ | grep -i -E '^libck|composable|ck_tile|libdevice' ; echo ---; ls /opt/rocm/lib | grep -i tensor")
out(o[-1200:])
hb("message string context in libhiptensor")
rc,o=run(f"strings {LIB} | grep -n -B2 -A2 'unsupported host device' | head -20; echo ===; strings {LIB} | grep -i -E 'cannot proceed' | head -5")
out(o[-1500:])
out("[done] htdiag-inventory")
