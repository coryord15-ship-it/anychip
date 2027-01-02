#!/usr/bin/env python3
import os, subprocess, time
os.nice(10); os.environ.setdefault("OMP_NUM_THREADS","8")
def out(s=""): print(s, flush=True)
def run(cmd, timeout=1200, env=None):
    e=dict(os.environ); e.update(env or {})
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        return r.returncode, (r.stdout or "")+(r.stderr or "")
    except Exception as ex: return -1, str(ex)
BAKE = '''
import zlib, msgpack, os, shutil
LIB='~/hipblaslt-gfx1201-install/lib/hipblaslt/library/gfx1201/'
BAK='~/joe-link/opt-lib9070-progress/library-orig/'
f='TensileLibrary_HH_HH_HA_Bias_SAV_UA_Type_HH_HPA_Contraction_l_Ailk_Bjlk_Cijk_Dijk_gfx1201.dat.zlib'
p=LIB+f
d=msgpack.unpackb(zlib.decompress(open(p,'rb').read()), raw=False, strict_map_key=False)
shutil.copy2(p, BAK+f)
TN={(1024,2048,2048):46076,(512,4096,4096):46075}
for r in d['library']['rows']:
    lib=r.get('library',{})
    if isinstance(lib,dict) and 'table' in lib:
        tab=lib['table']; have={tuple(e['key']):e for e in tab}
        for (M,N,K),idx in TN.items():
            key=[M,N,1,K]
            if tuple(key) in have: have[tuple(key)]['index']=idx; print('SET existing', key, idx)
            else: tab.append({'key':key,'index':idx}); print('ADD', key, idx)
        break
open(p,'wb').write(zlib.compress(msgpack.packb(d, use_bin_type=True)))
print('TN BAKED into', f)
'''
open("~/bake27.py","w").write(BAKE)
out(run("/usr/bin/python3 ~/bake27.py 2>&1")[:1200])
OURS={"LD_LIBRARY_PATH":"~/hipblaslt-gfx1201-install/lib","TENSILE_AUTO_GSU_ALGO":"1"}
for args,exp in [("1024 2048 2048 T","46076"),("512 4096 4096 T","46075")]:
    rc,o=run(f"~/ltbench1201 bench {args} 5 2>/dev/null | grep -E 'PICK|BENCH|ERR'", env=OURS)
    out(f"{args} expect={exp} -> "+o.replace("\n"," | ")[:300])
out("[done] opt-lib9070-27-tnbake")
