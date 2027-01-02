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
SCAN = '''
import zlib, msgpack, os
LIB='~/hipblaslt-gfx1201-install/lib/hipblaslt/library/gfx1201/'
def load(p):
    return msgpack.unpackb(zlib.decompress(open(p,'rb').read()), raw=False, strict_map_key=False)
for f in sorted(os.listdir(LIB)):
    if not f.endswith('.dat.zlib') or 'HH' not in f: continue
    try: d=load(LIB+f)
    except Exception as e: print('ERR', f, e); continue
    si={s['index'] for s in d['solutions']}
    tabs=sum(1 for r in d['library']['rows'] if isinstance(r.get('library',{}),dict) and 'table' in r['library'])
    print(f"{f[:80]} sols={len(si)} tables={tabs} has46076={46076 in si} has46075={46075 in si} has46257={46257 in si}")
'''
open("~/scan26.py","w").write(SCAN)
out(run("/usr/bin/python3 ~/scan26.py 2>&1")[:3500])
out("[done] opt-lib9070-26-tnfix-scan")
