#!/usr/bin/env python3
import os, subprocess
os.nice(10)
def out(s=""): print(s, flush=True)
def run(cmd, timeout=300):
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (r.stdout or "")+(r.stderr or "")
    except Exception as e: return str(e)
out("=== BRANCHES/TAGS")
out(run("cd ~/src/rocm-libraries && git branch -a | head -30; git tag | grep -i '7.2' | head; git log --oneline -3 -- projects/hipblaslt/CMakeLists.txt 2>/dev/null | head -3; grep -m2 -i 'version' ~/src/rocm-libraries-1201lt/projects/hipblaslt/CMakeLists.txt | head -4")[:2500])
out("=== STOCK VERSION STRINGS")
out(run("strings /opt/rocm/lib/libhipblaslt.so.1.2.70204 | grep -iE '^[0-9]+\\.[0-9]+\\.[0-9]+$|hipblaslt version|7\\.2' | head -8; grep -rn 'rocblaslt_version\\|HIPBLASLT_VERSION' ~/src/rocm-libraries-1201lt/projects/hipblaslt/library/include/hipblaslt-version.h.in 2>/dev/null | head; find ~/hipblaslt-1201-build -name 'hipblaslt-version.h' | head -2 | xargs grep -h 'VERSION' 2>/dev/null | head -6")[:1800])
out("=== OUR DAT.ZLIB INSPECT")
out(run("/usr/bin/python3 -c \"\nimport zlib, msgpack, sys\np='~/hipblaslt-gfx1201-install/lib/hipblaslt/library/gfx1201/TensileLibrary_HH_HH_HA_UA_Type_HH_HPA_Contraction_l_Ailk_Bljk_Cijk_Dijk_gfx1201.dat.zlib'\nraw=zlib.decompress(open(p,'rb').read())\nprint('decompressed bytes', len(raw))\nobj=msgpack.unpackb(raw, raw=False)\nprint('top type', type(obj), 'len', len(obj) if hasattr(obj,'__len__') else '-')\n\" 2>&1 | head -10")[:1200])
out("[done] opt-lib9070-18-branches")
