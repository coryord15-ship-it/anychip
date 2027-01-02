
import subprocess, threading, time, os, json, zlib, base64
_stop=False
def hb():
    t0=time.time()
    while not _stop:
        time.sleep(30); print(f"[hb {int(time.time()-t0)}s]", flush=True)
threading.Thread(target=hb, daemon=True).start()
HOME=os.path.expanduser("~")
DIR=os.path.join(HOME,"top5pick"); os.makedirs(DIR, exist_ok=True)
open(os.path.join(DIR,"top5pick.cpp"),"w").write(zlib.decompress(base64.b64decode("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")).decode())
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
