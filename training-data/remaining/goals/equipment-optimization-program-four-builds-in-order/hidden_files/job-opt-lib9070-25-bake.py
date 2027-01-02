#!/usr/bin/env python3
import json, os, subprocess, time
os.nice(10); os.environ.setdefault("OMP_NUM_THREADS","8")
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def run(cmd, timeout=1200, env=None):
    e=dict(os.environ); e.update(env or {})
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        return r.returncode, (r.stdout or "")+(r.stderr or "")
    except Exception as ex: return -1, str(ex)
def flip(idx, state, note):
    p="~/joe-link/opt-lib9070-phases.json"
    try:
        d=json.load(open(p)); d["items"][idx]["state"]=state; d["items"][idx]["note"]=note
        d["updated"]=time.strftime("%Y-%m-%dT%H:%M:%S"); json.dump(d, open(p,"w"), indent=1); out(f"FLIP OK [{idx}] {state}")
    except Exception as ex: out(f"FLIP FAIL {ex}")
flip(3,"done","Smoke PASS: our lib loads, GEMMs run on name-asserted 9070 XT; stock sanity harness reproduced Dec 11 A/B stock figure (34.27 vs 34.36 TF). NOTE: our develop-branch build (hipBLASLt 1.5.1) enumerates solutions differently from stock 1.2 - winners re-derived by sweep in our enumeration (536-candidate pools).")
OURS={"LD_LIBRARY_PATH":"~/hipblaslt-gfx1201-install/lib","TENSILE_AUTO_GSU_ALGO":"1"}
hb("sweep 256@2048")
rc,o=run("~/ltbench2 sweep 256 2048 2048 N 2>/dev/null | grep -E 'SWEEP|TOP' | head -4", env=OURS); out(o[:500])
BAKE = '''
import zlib, msgpack, json, os, shutil
LIB='~/hipblaslt-gfx1201-install/lib/hipblaslt/library/gfx1201/'
BAK='~/joe-link/opt-lib9070-progress/library-orig/'
os.makedirs(BAK, exist_ok=True)
def load(p):
    raw=open(p,'rb').read()
    return msgpack.unpackb(zlib.decompress(raw), raw=False, strict_map_key=False)
def save(p, d):
    open(p,'wb').write(zlib.compress(msgpack.packb(d, use_bin_type=True)))
NN={ (128,2048,2048):46646, (256,2048,2048):None, (512,2048,2048):46256, (640,2048,2048):46609,
     (768,2048,2048):46238, (896,2048,2048):46257, (1024,2048,2048):46257, (3712,2048,2048):46239,
     (128,4096,4096):46237, (256,4096,4096):46257, (640,4096,4096):46242, (768,4096,4096):46257,
     (896,4096,4096):46242, (1024,4096,4096):46169 }
TN={ (1024,2048,2048):46076, (512,4096,4096):46075 }
import sys
NN[(256,2048,2048)]=int(sys.argv[1])
def solidx(d): return {s['index'] for s in d['solutions']}
def add_entries(d, winners):
    n=0
    for r in d['library']['rows']:
        lib=r.get('library',{})
        if isinstance(lib,dict) and 'table' in lib:
            tab=lib['table']
            have={tuple(e['key']): e for e in tab}
            for (M,N,K),idx in winners.items():
                key=[M,N,1,K]
                if tuple(key) in have: have[tuple(key)]['index']=idx
                else: tab.append({'key':key,'index':idx})
                n+=1
            return n
    return 0
report={}
for f in sorted(os.listdir(LIB)):
    if not f.endswith('.dat.zlib'): continue
    if 'HH_HH_HA' not in f: continue
    if 'Ailk_Bljk' in f: winners=NN
    elif 'Alik_Bljk' in f: winners=TN
    else: continue
    p=LIB+f
    d=load(p); si=solidx(d)
    applicable={k:v for k,v in winners.items() if v in si}
    if not applicable:
        print(f"SKIP {f}: no winner idx in its {len(si)} solutions"); continue
    shutil.copy2(p, BAK+f)
    n=add_entries(d, applicable)
    save(p, d)
    report[f]=applicable
    print(f"BAKED {f}: {n} entries -> {applicable}")
json.dump({k:{str(a):b for a,b in v.items()} for k,v in report.items()}, open('~/opt-lib9070-baked.json','w'), indent=1)
print('BAKE REPORT SAVED')
'''
open("~/bake25.py","w").write(BAKE)
# extract 256 winner from sweep output
import re
m=re.search(r"TOP idx=(\d+)", o)
w256=m.group(1) if m else "0"
out("W256="+w256)
hb("bake")
rc,o=run(f"/usr/bin/python3 ~/bake25.py {w256} 2>&1"); out(o[:3500])
hb("verify picks post-bake")
TESTS=[("1024 2048 2048 N","46257"),("256 4096 4096 N","46257"),("1024 4096 4096 N","46169"),("128 2048 2048 N","46646"),
       ("3712 2048 2048 N","46239"),("1024 2048 2048 T","46076"),("512 4096 4096 T","46075"),("2048 4096 4096 N","CONTROL")]
for args,exp in TESTS:
    rc,o=run(f"~/ltbench1201 bench {args} 5 2>/dev/null | grep -E 'PICK|BENCH|ERR'", env=OURS)
    out(f"{args} expect={exp} -> "+o.replace("\n"," | ")[:300])
out("[done] opt-lib9070-25-bake")
