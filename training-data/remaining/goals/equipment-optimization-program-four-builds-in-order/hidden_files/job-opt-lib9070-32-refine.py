#!/usr/bin/env python3
import json, os, re, statistics, subprocess, time
os.nice(10); os.environ.setdefault("OMP_NUM_THREADS","8")
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def run(cmd, timeout=900, env=None):
    e=dict(os.environ); e.update(env or {})
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        return r.returncode, (r.stdout or "")+(r.stderr or "")
    except Exception as ex: return -1, str(ex)
OURS={"LD_LIBRARY_PATH":"~/hipblaslt-gfx1201-install/lib","TENSILE_AUTO_GSU_ALGO":"1"}
JOBS=[("128 4096 4096", [46237,46193,46181,46264,46263], 46237),
      ("3712 2048 2048", [46239,46593,46257,46608,46594], 46239)]
BAKE='''
import zlib, msgpack, shutil, sys
LIB='~/hipblaslt-gfx1201-install/lib/hipblaslt/library/gfx1201/'
f='TensileLibrary_HH_HH_HA_Bias_SAV_UA_Type_HH_HPA_Contraction_l_Ailk_Bljk_Cijk_Dijk_gfx1201.dat.zlib'
p=LIB+f; M,N,K,idx=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4])
d=msgpack.unpackb(zlib.decompress(open(p,'rb').read()), raw=False, strict_map_key=False)
for r in d['library']['rows']:
    lib=r.get('library',{})
    if isinstance(lib,dict) and 'table' in lib:
        tab=lib['table']; have={tuple(e['key']):e for e in tab}
        key=(M,N,1,K)
        if key in have: have[key]['index']=idx; print('SET', list(key), idx)
        else: tab.append({'key':[M,N,1,K],'index':idx}); print('ADD', [M,N,1,K], idx)
        break
open(p,'wb').write(zlib.compress(msgpack.packb(d, use_bin_type=True)))
print('REBAKED', M, N, K, idx)
'''
open("~/bake32.py","w").write(BAKE)
for shape, cands, baked in JOBS:
    hb("forcebench "+shape)
    best=None
    for idx in cands:
        rc,o=run(f"~/ltbench2 forcebench {shape} N {idx} 30 2>/dev/null | grep FORCEBENCH", env=OURS)
        m=re.search(r"TF=([0-9.]+)", o)
        out(f"  idx {idx}: TF={m.group(1) if m else 'ERR'}")
        if m and (best is None or float(m.group(1))>best[1]): best=(idx, float(m.group(1)))
    out(f"  BEST={best} baked_was={baked}")
    if best and best[0]!=baked:
        M,N,K=shape.split()
        rc,o=run(f"/usr/bin/python3 ~/bake32.py {M} {N} {K} {best[0]} 2>&1"); out("  "+o.replace("\n"," | ")[:300])
        rc,o=run(f"~/ltbench1201 bench {shape} N 20 2>/dev/null | grep -E 'PICK|BENCH'", env=OURS); out("  verify: "+o.replace("\n"," | ")[:250])
hb("mini A/B refined shapes")
ARMS={"stock":{"TENSILE_AUTO_GSU_ALGO":"1"},
      "override":{"TENSILE_AUTO_GSU_ALGO":"1","HIPBLASLT_TENSILE_LIBPATH":"~/hipblaslt-override/library"},
      "ours":OURS}
def once(args, arm):
    rc,o=run(f"~/ltbench1201 bench {args} 20 2>/dev/null | grep -E 'PICK|BENCH'", env=ARMS[arm])
    mid=re.search(r"PICK id=([0-9a-f]+)", o); mtf=re.search(r"TF=([0-9.]+)", o)
    return (mid.group(1)[:8] if mid else None, float(mtf.group(1)) if mtf else None)
for shape in ["128 4096 4096 N","3712 2048 2048 N"]:
    data={a:{"ids":[],"tf":[]} for a in ARMS}
    for r in range(6):
        order=["stock","override","ours"] if r%2==0 else ["ours","override","stock"]
        for arm in order:
            i,t=once(shape, arm); data[arm]["ids"].append(i); data[arm]["tf"].append(t)
    for a in ARMS:
        out(f"AB2 {shape} {a}: median={statistics.median([x for x in data[a]['tf'] if x])} ids={sorted(set(x for x in data[a]['ids'] if x))}")
out("[done] opt-lib9070-32-refine")
