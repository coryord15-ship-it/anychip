#!/usr/bin/env python3
import os, subprocess
os.nice(10)
def out(s=""): print(s, flush=True)
def run(cmd, timeout=300):
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (r.stdout or "")+(r.stderr or "")
    except Exception as e: return str(e)
out("=== DAT_PROBE SCRIPTS")
out(run("cat ~/joe-link/gap-probe/dat_probe5.py ~/joe-link/gap-probe/dat_probe6.py 2>/dev/null")[:2800])
PROBE = '''
import zlib, msgpack
def load(p):
    raw=open(p,'rb').read()
    if p.endswith('.zlib'): raw=zlib.decompress(raw)
    return msgpack.unpackb(raw, raw=False)
S='/opt/rocm/lib/hipblaslt/library/TensileLibrary_HH_HH_HA_UA_Type_HH_HPA_Contraction_l_Ailk_Bljk_Cijk_Dijk_gfx1201.dat'
O='~/hipblaslt-gfx1201-install/lib/hipblaslt/library/gfx1201/TensileLibrary_HH_HH_HA_UA_Type_HH_HPA_Contraction_l_Ailk_Bljk_Cijk_Dijk_gfx1201.dat.zlib'
for name,p in [('STOCK',S),('OURS',O)]:
    try:
        o=load(p)
        print(name, 'top keys:', list(o.keys())[:10])
        for k,v in o.items():
            print('  ', k, type(v).__name__, (len(v) if hasattr(v,'__len__') else v))
    except Exception as e:
        print(name, 'ERR', repr(e))
'''
open("~/probe19.py","w").write(PROBE)
out("=== STRUCTURE PROBE")
out(run("/usr/bin/python3 ~/probe19.py 2>&1")[:2200])
out("[done] opt-lib9070-19-datprobe")
