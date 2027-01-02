#!/usr/bin/env python3
import os, subprocess
os.nice(10)
def out(s=""): print(s, flush=True)
def run(cmd, timeout=600):
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (r.stdout or "")+(r.stderr or "")
    except Exception as e: return str(e)
MATCH = '''
import zlib, msgpack, json
def load(p):
    raw=open(p,'rb').read()
    if p.endswith('.zlib'): raw=zlib.decompress(raw)
    return msgpack.unpackb(raw, raw=False, strict_map_key=False)
def table_of(d):
    tabs={}
    for r in d['library']['rows']:
        lib=r.get('library',{})
        if isinstance(lib,dict) and 'table' in lib:
            for e in lib['table']:
                tabs[tuple(e['key'])]=e['index']
    return tabs
def solnames(d):
    return {s['index']: s['name'] for s in d['solutions']}
FILES={
 'BIAS_NN': 'TensileLibrary_HH_HH_HA_Bias_SAV_UA_Type_HH_HPA_Contraction_l_Ailk_Bljk_Cijk_Dijk_gfx1201.dat',
 'NOBIAS_NN': 'TensileLibrary_HH_HH_HA_UA_Type_HH_HPA_Contraction_l_Ailk_Bljk_Cijk_Dijk_gfx1201.dat',
 'BIAS_TN': 'TensileLibrary_HH_HH_HA_Bias_SAV_UA_Type_HH_HPA_Contraction_l_Alik_Bljk_Cijk_Dijk_gfx1201.dat',
}
STOCK='/opt/rocm/lib/hipblaslt/library/'
OVR='~/hipblaslt-override/library/'
OURS='~/hipblaslt-gfx1201-install/lib/hipblaslt/library/gfx1201/'
result={}
for tag,f in FILES.items():
    st=load(STOCK+f); ov=load(OVR+f); ou=load(OURS+f+'.zlib')
    tst, tov, tou = table_of(st), table_of(ov), table_of(ou)
    nst, nou = solnames(st), solnames(ou)
    ourname2idx={v:k for k,v in nou.items()}
    diffs=[(k, tst.get(k), v) for k,v in tov.items() if tst.get(k)!=v]
    print(f"{tag}: stocktab={len(tst)} ovrtab={len(tov)} ourtab={len(tou)} corrections={len(diffs)}")
    matched=0
    for k, sold, widx in sorted(diffs):
        wname=nst.get(widx)
        oidx=ourname2idx.get(wname)
        print(f"  key={list(k)} stock={sold} winner={widx} our_idx={oidx} our_cur={tou.get(k)} name={str(wname)[:70]}")
        if oidx is not None: matched+=1
        result.setdefault(tag,[]).append({'key':list(k),'stock':sold,'winner':widx,'our_idx':oidx,'name':wname})
    print(f"  MATCHED {matched}/{len(diffs)}")
json.dump(result, open('~/opt-lib9070-match.json','w'), indent=1)
print('SAVED ~/opt-lib9070-match.json')
'''
open("~/match21.py","w").write(MATCH)
out(run("/usr/bin/python3 ~/match21.py 2>&1")[:5200])
out("[done] opt-lib9070-21-match2")
