#!/usr/bin/env python3
import os, subprocess
os.nice(10)
def out(s=""): print(s, flush=True)
def run(cmd, timeout=600):
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (r.stdout or "")+(r.stderr or "")
    except Exception as e: return str(e)
out("=== EDIT SCRIPTS (proven pack method)")
out(run("cat ~/joe-link/gap-probe/edit_one.py ~/joe-link/gap-probe/digest_override.py 2>/dev/null")[:2600])
MATCH = '''
import zlib, msgpack, json
def load(p):
    raw=open(p,'rb').read()
    if p.endswith('.zlib'): raw=zlib.decompress(raw)
    return msgpack.unpackb(raw, raw=False, strict_map_key=False)
def table_of(d):
    rows=d['library']['rows']
    tabs={}
    for r in rows:
        lib=r.get('library',{})
        if isinstance(lib,dict) and 'table' in lib:
            for e in lib['table']:
                tabs[tuple(e['key'])]=e['value']
    return tabs
def solnames(d):
    m={}
    for s in d['solutions']:
        m[s['index']]=s['name']
    return m
FILES={
 'BIAS_NN': ('TensileLibrary_HH_HH_HA_Bias_SAV_UA_Type_HH_HPA_Contraction_l_Ailk_Bljk_Cijk_Dijk_gfx1201.dat', True),
 'NOBIAS_NN': ('TensileLibrary_HH_HH_HA_UA_Type_HH_HPA_Contraction_l_Ailk_Bljk_Cijk_Dijk_gfx1201.dat', True),
 'BIAS_TN': ('TensileLibrary_HH_HH_HA_Bias_SAV_UA_Type_HH_HPA_Contraction_l_Alik_Bljk_Cijk_Dijk_gfx1201.dat', True),
}
STOCK='/opt/rocm/lib/hipblaslt/library/'
OVR='~/hipblaslt-override/library/'
OURS='~/hipblaslt-gfx1201-install/lib/hipblaslt/library/gfx1201/'
result={}
for tag,(f,_) in FILES.items():
    st=load(STOCK+f); ov=load(OVR+f); ou=load(OURS+f+'.zlib')
    tst, tov, tou = table_of(st), table_of(ov), table_of(ou)
    nst, nou = solnames(st), solnames(ou)
    ourname2idx={v:k for k,v in nou.items()}
    diffs=[]
    for k,v in tov.items():
        if tst.get(k)!=v: diffs.append((k, tst.get(k), v))
    print(f"{tag}: stocktab={len(tst)} ovrtab={len(tov)} ourtab={len(tou)} corrections={len(diffs)}")
    matched=0
    for k, sold, widx in sorted(diffs):
        wname=nst.get(widx)
        oidx=ourname2idx.get(wname)
        cur=tou.get(k)
        print(f"  key={list(k)} stock={sold} winner={widx} name={str(wname)[:60]}... our_idx={oidx} our_current={cur}")
        if oidx is not None: matched+=1
        result.setdefault(tag,[]).append((list(k), widx, oidx))
    print(f"  MATCHED {matched}/{len(diffs)}")
json.dump(result, open('~/opt-lib9070-match.json','w'), indent=1)
print('SAVED ~/opt-lib9070-match.json')
'''
open("~/match20.py","w").write(MATCH)
out("=== MATCH ANALYSIS")
out(run("/usr/bin/python3 ~/match20.py 2>&1")[:4500])
out("[done] opt-lib9070-20-match")
