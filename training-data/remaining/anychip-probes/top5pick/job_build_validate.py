
import subprocess, threading, time, os, json, zlib, base64
_stop=False
def hb():
    t0=time.time()
    while not _stop:
        time.sleep(30); print(f"[hb {int(time.time()-t0)}s]", flush=True)
threading.Thread(target=hb, daemon=True).start()
HOME=os.path.expanduser("~")
DIR=os.path.join(HOME,"top5pick"); os.makedirs(DIR, exist_ok=True)
open(os.path.join(DIR,"top5pick.cpp"),"w").write(zlib.decompress(base64.b64decode("TRAINING_PAYLOAD payloads/181283ff3cb6c05a.b64.txt")).decode())
def sh(cmd, cwd=None, env=None):
    print("+", cmd, flush=True)
    e=dict(os.environ); e.update(env or {})
    pr=subprocess.Popen(cmd, shell=True, cwd=cwd, env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in pr.stdout: print(line, end="", flush=True)
    pr.wait(); print(f"[exit {pr.returncode}]", flush=True)
    return pr.returncode
# --- extract the 47-shape panel + recorded true bests from G1 results ---
rows=[json.loads(l) for l in open(os.path.join(HOME,"wave4-results-g1","results.jsonl"))]
p46=[r for r in rows if r.get('phase')=='p46']
assert len(p46)==47, len(p46)
panel=[]; recorded=[]
for r in p46:
    panel.append(f"{r['dtype']} {r['layout']} {r['M']} {r['N']} {r['K']} 32")
    cands=[c for c in r['candidates'] if c['ms']>0]
    best=min(cands, key=lambda c: c['ms'])
    recorded.append({'dtype':r['dtype'],'layout':r['layout'],'M':r['M'],'N':r['N'],'K':r['K'],
                     'pick_index':r['pick_index'],'pick_ms':r['pick_ms'],
                     'true_best_index':best['index'],'true_best_ms':best['ms'],'n_candidates':len(r['candidates'])})
open(os.path.join(DIR,"panel47.txt"),"w").write("\n".join(panel)+"\n")
json.dump(recorded, open(os.path.join(DIR,"recorded47.json"),"w"), indent=1)
print("PANEL", len(panel), "shapes; first:", panel[0], flush=True)
# --- build ---
rc=sh("/opt/rocm/bin/hipcc -O2 --offload-arch=gfx1201 -o %s/top5pick %s/top5pick.cpp -lhipblaslt -lamdhip64" % (DIR,DIR))
assert rc==0, "compile failed"
# --- smoke: one shape via args ---
rc=sh("TENSILE_AUTO_GSU_ALGO=1 %s/top5pick fp16 NN 4 4 65536" % DIR)
assert rc==0, "smoke failed"
# --- full validation run ---
t0=time.time()
out=open(os.path.join(DIR,"validation.jsonl"),"w")
pr=subprocess.Popen(["/bin/bash","-c","TENSILE_AUTO_GSU_ALGO=1 %s/top5pick --file %s/panel47.txt" % (DIR,DIR)],
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
n=0
for line in pr.stdout:
    print(line, end="", flush=True)
    if '"mode":"top5pick"' in line or '"mode": "top5pick"' in line:
        out.write(line); out.flush(); n+=1
pr.wait(); out.close()
print(f"RUN exit={pr.returncode} rows={n} elapsed={time.time()-t0:.1f}s", flush=True)
# --- score: tool best-of-5 vs recorded true best (all 16 candidates) ---
tool={}
for l in open(os.path.join(DIR,"validation.jsonl")):
    try: r=json.loads(l[l.index('{'):])
    except Exception: continue
    if r.get('mode')=='top5pick' and 'best_ms' in r:
        tool.setdefault((r['dtype'],r['layout'],r['M'],r['N'],r['K']),[]).append(r)
used={}
npass=0; details=[]
for rec in recorded:
    key=(rec['dtype'],rec['layout'],rec['M'],rec['N'],rec['K'])
    lst=tool.get(key,[]); i=used.get(key,0); used[key]=i+1
    t=lst[i] if i<len(lst) else None
    if t is None:
        details.append({**rec,'tool':None,'pass':False,'why':'no tool row'}); continue
    ratio=t['best_ms']/rec['true_best_ms'] if rec['true_best_ms']>0 else -1
    ok = ratio<=1.05
    npass+=ok
    details.append({**rec,'tool_best_ms':t['best_ms'],'tool_chosen_index':t['chosen_index'],
                    'tool_chosen_rank':t['chosen_rank'],'tool_pick_ms':t['pick_ms'],
                    'tool_pick_correct':t.get('pick_correct'),'tool_chosen_correct':t.get('chosen_correct'),
                    'tool_pick_rel_l2':t.get('pick_rel_l2'),'tool_chosen_rel_l2':t.get('chosen_rel_l2'),
                    'ratio_vs_recorded_best':ratio,'pass':bool(ok),
                    'same_index_as_recorded_best': t['chosen_index']==rec['true_best_index']})
json.dump(details, open(os.path.join(DIR,"scores47.json"),"w"), indent=1)
print(f"SCORE within5pct={npass}/47", flush=True)
for d in details:
    if not d['pass'] or not d.get('same_index_as_recorded_best', True):
        print("MISS/DIFF", json.dumps(d), flush=True)
bad=[d for d in details if d.get('tool') is not None and (d.get('tool_pick_correct') is False or d.get('tool_chosen_correct') is False)]
print("CORRECTNESS_FAILURES", len(bad), flush=True)
for d in bad: print("BADCHK", json.dumps(d), flush=True)
_stop=True
print("TOP5PICK_VALIDATION_DONE", flush=True)
