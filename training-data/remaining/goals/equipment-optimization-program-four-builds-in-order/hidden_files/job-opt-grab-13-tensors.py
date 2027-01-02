#!/usr/bin/env python3
# Wrapper: agent python has no numpy; payload runs under torch1201-venv python.
# Payload writes its own log + incremental results into staging files.
import os, subprocess
os.nice(10)
def out(s=""): print(s, flush=True)
PY="~/torch1201-venv/bin/python3"
DEST="/mnt/nvme-stage/model-staging/tensors-run.py"
PAYLOAD = r'''
import os, sys, json, hashlib, re, time, gc, traceback
os.nice(10); os.environ.setdefault("OMP_NUM_THREADS","8")
sys.path.insert(0, "~/src/llama.cpp/gguf-py")
import gguf
STAGE="/mnt/nvme-stage/model-staging"
SUS=os.path.join(STAGE,"Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf")
STOCK1="~/q1/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
STOCK2="~/q1/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf"
LOGF=open(os.path.join(STAGE,"tensors-run.log"),"w", buffering=1)
def log(s):
    m=f"{time.strftime('%H:%M:%S')} {s}"
    print(m, flush=True); LOGF.write(m+"\n")
def hash_tensors(reader, label, savepath):
    d={}; errs={}
    n=len(reader.tensors)
    for i,t in enumerate(reader.tensors):
        try:
            h=hashlib.sha256()
            arr=t.data
            u8=arr.view("uint8").reshape(-1)
            step=64*1024*1024
            for j in range(0, u8.shape[0], step): h.update(u8[j:j+step].tobytes())
            d[t.name]={"sha256":h.hexdigest(),"nbytes":int(arr.nbytes),"type":str(t.tensor_type),"shape":[int(x) for x in t.shape]}
        except Exception as e:
            errs[t.name]=f"{type(e).__name__}: {e}"
            log(f"ERR {label} tensor {t.name}: {errs[t.name]}")
        if i%100==0:
            log(f"hash {label} {i}/{n}")
            json.dump({"tensors":d,"errors":errs}, open(savepath,"w"), indent=0)
            gc.collect()
    json.dump({"tensors":d,"errors":errs}, open(savepath,"w"), indent=0)
    log(f"hash {label} DONE ok={len(d)} errors={len(errs)}")
    return d, errs
try:
    sus=gguf.GGUFReader(SUS); stk1=gguf.GGUFReader(STOCK1); stk2=gguf.GGUFReader(STOCK2)
    log(f"counts suspect={len(sus.tensors)} stock1={len(stk1.tensors)} stock2={len(stk2.tensors)}")
    sus_t, sus_e = hash_tensors(sus, "suspect", os.path.join(STAGE,"tensors-suspect.json"))
    s1_t, s1_e = hash_tensors(stk1, "stock1", os.path.join(STAGE,"tensors-stock1.json"))
    s2_t, s2_e = hash_tensors(stk2, "stock2", os.path.join(STAGE,"tensors-stock2.json"))
    stk_t=dict(s1_t); dup=[]
    for k,v in s2_t.items():
        if k in stk_t: dup.append(k)
        stk_t[k]=v
    common=set(sus_t)&set(stk_t)
    changed=[n for n in sorted(common) if sus_t[n]["sha256"]!=stk_t[n]["sha256"]]
    same=len(common)-len(changed)
    def layer_of(n):
        m=re.search(r"blk\.(\d+)\.", n); return int(m.group(1)) if m else -1
    from collections import Counter
    lc=Counter(layer_of(n) for n in changed)
    summary={"suspect_n":len(sus_t),"stock_n":len(stk_t),"stock1_n":len(s1_t),"stock2_n":len(s2_t),
             "common":len(common),"changed":len(changed),"unchanged":same,
             "only_suspect":sorted(set(sus_t)-set(stk_t)),"only_stock":sorted(set(stk_t)-set(sus_t)),
             "changed_names":changed,"changed_by_layer":{str(k):v for k,v in sorted(lc.items())},
             "changed_min_layer":min([layer_of(n) for n in changed],default=None),
             "changed_max_layer":max([layer_of(n) for n in changed],default=None),
             "errors":{"suspect":sus_e,"stock1":s1_e,"stock2":s2_e},"dup_across_shards":dup}
    json.dump(summary, open(os.path.join(STAGE,"tensor-diff-summary.json"),"w"), indent=1)
    log(f"SUMMARY changed={len(changed)} unchanged={same} common={len(common)} only_sus={len(summary['only_suspect'])} only_stk={len(summary['only_stock'])} layers={dict(sorted(lc.items()))}")
    log("TENSORS DONE")
except Exception:
    log("FATAL\n"+traceback.format_exc())
'''
with open(DEST,"w") as f: f.write(PAYLOAD)
out(f"payload written {DEST} bytes={len(PAYLOAD)}")
p=subprocess.Popen([PY,DEST], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in p.stdout: out("T| "+line.rstrip())
out(f"TENSORS subprocess rc={p.wait()}")
out("JOB13 DONE")
