#!/usr/bin/env python3
import os, subprocess
os.nice(10)
def out(s=""): print(s, flush=True)
def run(cmd, timeout=600):
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (r.stdout or "")+(r.stderr or "")
    except Exception as e: return str(e)
out("=== OUR TN FILE NAME")
out(run("ls ~/hipblaslt-gfx1201-install/lib/hipblaslt/library/gfx1201/ | grep -E 'HH_HH_HA_Bias.*Alik_Bljk' ; ls ~/hipblaslt-gfx1201-install/lib/hipblaslt/library/gfx1201/ | wc -l")[:800])
PROBE = '''
import zlib, msgpack
def load(p):
    raw=open(p,'rb').read()
    if p.endswith('.zlib'): raw=zlib.decompress(raw)
    return msgpack.unpackb(raw, raw=False, strict_map_key=False)
f='TensileLibrary_HH_HH_HA_Bias_SAV_UA_Type_HH_HPA_Contraction_l_Ailk_Bljk_Cijk_Dijk_gfx1201.dat'
st=load('/opt/rocm/lib/hipblaslt/library/'+f)
ou=load('~/hipblaslt-gfx1201-install/lib/hipblaslt/library/gfx1201/'+f+'.zlib')
print('stock solutions:', len(st['solutions']), 'ours:', len(ou['solutions']))
s85920=[s for s in st['solutions'] if s['index']==85920][0]
print('STOCK 85920 name:', s85920['name'])
print('STOCK 85920 keys:', sorted(s85920.keys())[:40])
cand=[s for s in ou['solutions'] if 'MT128x128x32' in s['name']]
print('our MT128x128x32 candidates:', len(cand))
for s in cand[:6]:
    print('  OUR idx', s['index'], 'name:', s['name'])
# param-dict comparison: compare all fields except index/name
def params(s): return {k:v for k,v in s.items() if k not in ('index','name')}
ps=params(s85920)
print('stock param fields:', len(ps))
hits=[s['index'] for s in ou['solutions'] if params(s)==ps]
print('EXACT PARAM MATCH in ours:', hits)
# how many fields differ for the closest candidate
if cand:
    c0=cand[0]; pc=params(c0)
    diff=[k for k in set(ps)|set(pc) if ps.get(k)!=pc.get(k)]
    print('first candidate differing fields:', diff[:20])
'''
open("~/probe22.py","w").write(PROBE)
out("=== NAME PROBE")
out(run("/usr/bin/python3 ~/probe22.py 2>&1")[:3800])
out("[done] opt-lib9070-22-names")
