#!/usr/bin/env python3
"""Build3 job07: agreement redo with Lane 4's EXACT extraction (split prompt,
split [end of text]) for trunkmix@moe28; inspect job06 stored gens;
trunk cli speed repeat @c131072 + diagnostic @c4096."""
import json, os, re, subprocess, threading, time
os.nice(10); os.environ.setdefault("OMP_NUM_THREADS","8")
def out(s=""): print(s, flush=True)
R=json.load(open("/mnt/nvme-stage/auth-work/phase2/results/opt-trunkmix-trial2.json"))
for k in ("stock_moe20","trunk_moe28"):
    for i,g in enumerate(R[k].get("generations",[])):
        out(f"JOB06GEN {k} batt{i+1} len={len(g)} words={len(g.split())} head={g[:110]!r}")
LLAMA="~/src/llama.cpp/build-hip-mgr/bin"
TRUNK="/mnt/nvme-stage/auth-work/phase2/qwen4-q8_0-trunkmix.gguf"
ENV=dict(os.environ); ENV.update({"HIP_VISIBLE_DEVICES":"0","TENSILE_AUTO_GSU_ALGO":"1","LD_LIBRARY_PATH":LLAMA+":"+os.environ.get("LD_LIBRARY_PATH","")})
os.system("pkill -9 -f llama-cli; pkill -9 -f llama-server; sleep 2")
PROMPTS=[
 "The city of Paris is the capital of France. The city of Berlin is the capital of",
 "To make a basic tomato sauce, first heat olive oil in a pan, then add",
 "Write a haiku about autumn leaves falling in a quiet forest.",
 "If a train travels 60 miles per hour for 2.5 hours, it covers a distance of"]
def run(cmd,timeout=1200):
    r=subprocess.run(cmd,shell=True,env=ENV,capture_output=True,text=True,timeout=timeout)
    return r.returncode,(r.stdout or "")+(r.stderr or "")
def agree(a,b):
    wa,wb=a.split(),b.split(); n=min(len(wa),len(wb))
    return sum(1 for i in range(n) if wa[i]==wb[i])/n if n else 0.0
base=json.load(open("/mnt/nvme-stage/auth-work/phase2/results/C1__baseline.json"))
gens=[]
for pi,pr in enumerate(PROMPTS):
    rc,o=run(f"{LLAMA}/llama-cli -m {TRUNK} -ngl 99 --n-cpu-moe 28 -c 131072 -ctk q8_0 -ctv q8_0 -t 8 -p {json.dumps(pr)} -n 32 --temp 0 --seed 1234 --no-warmup")
    gen=o
    if pr in gen: gen=gen.split(pr,1)[1]
    gen=gen.split("[end of text]")[0].strip()
    gens.append(gen); out(f"LANE4EXT batt{pi+1} rc={rc} words={len(gen.split())} head={gen[:90]!r}")
scores=[agree(g,b) for g,b in zip(gens,base["generations"])]
out(f"LANE4EXT agreement per-prompt={[round(s,3) for s in scores]} mean={sum(scores)/len(scores):.3f}")
json.dump({"generations":gens,"agreement":scores},open("/mnt/nvme-stage/auth-work/phase2/results/opt-trunkmix-agree-lane4ext.json","w"),indent=1)
for ctx in (131072,4096):
    rc,o=run(f"{LLAMA}/llama-cli -m {TRUNK} -ngl 99 --n-cpu-moe 28 -c {ctx} -ctk q8_0 -ctv q8_0 -t 8 -p {json.dumps(PROMPTS[0])} -n 256 --temp 0 --seed 1234 --no-warmup")
    m=re.search(r"Prompt:\s+([0-9.]+) t/s \| Generation:\s+([0-9.]+) t/s",o)
    out(f"TRUNK cli256 ctx{ctx} rc={rc} prompt={m.group(1) if m else None} gen={m.group(2) if m else None}")
out("JOB07 DONE")
