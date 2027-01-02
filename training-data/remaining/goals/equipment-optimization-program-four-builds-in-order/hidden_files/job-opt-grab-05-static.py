#!/usr/bin/env python3
import os, sys, json, hashlib, re, difflib, time
os.nice(10); os.environ.setdefault("OMP_NUM_THREADS","8")
sys.path.insert(0, "~/src/llama.cpp/gguf-py")
import gguf
def out(s=""): print(s, flush=True)
STAGE="/mnt/nvme-stage/model-staging"
SUS=os.path.join(STAGE,"Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf")
STOCK1="~/q1/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
STOCK2="~/q1/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf"
RES=os.path.join(STAGE,"static-results.json")
def hb(s): out(f"[hb] {s}")
# ---- sha256 suspect + stocks (streaming, heartbeat)
def sha256_file(p):
    h=hashlib.sha256(); tot=os.path.getsize(p); done=0; t0=time.time()
    with open(p,"rb") as f:
        while True:
            b=f.read(64*1024*1024)
            if not b: break
            h.update(b); done+=len(b)
            if done%(4*1024*1024*1024)<64*1024*1024: hb(f"sha {os.path.basename(p)} {done/tot*100:.0f}% elapsed={int(time.time()-t0)}s")
    return h.hexdigest()
result={}
for label,p in [("suspect",SUS),("stock1",STOCK1),("stock2",STOCK2)]:
    result[label+"_size"]=os.path.getsize(p)
    result[label+"_sha256"]=sha256_file(p)
    out(f"{label} size={result[label+'_size']} sha256={result[label+'_sha256']}")
# ---- GGUF parse helpers
def field_str(reader, key):
    f=reader.get_field(key)
    if f is None: return None
    try:
        return f.contents()
    except Exception as e:
        return f"<contents err {e}>"
def load(p):
    return gguf.GGUFReader(p)
sus=load(SUS); stk1=load(STOCK1); stk2=load(STOCK2)
# sample tensor attrs to a debug file
with open(os.path.join(STAGE,"tensor-attr-debug.txt"),"w") as f:
    t=sus.tensors[0]
    f.write(f"attrs={dir(t)}\n")
    try: f.write(f"dict={ {k:repr(v)[:200] for k,v in vars(t).items()} }\n")
    except Exception as e: f.write(f"vars err {e}\n")
    f.write(f"name={t.name} shape={t.shape} type={t.tensor_type}\n")
def meta_map(reader):
    m={}
    for k in reader.fields.keys():
        try:
            v=field_str(reader,k)
            if isinstance(v,(str,int,float,bool)): m[k]=v
            elif isinstance(v,list): m[k]=f"<list len={len(v)}>"
            else: m[k]=repr(v)[:200]
        except Exception as e: m[k]=f"<err {e}>"
    return m
sus_meta=meta_map(sus); stk_meta=meta_map(stk1)
with open(os.path.join(STAGE,"metadata-suspect.json"),"w") as f: json.dump(sus_meta,f,indent=1,default=str)
with open(os.path.join(STAGE,"metadata-stock.json"),"w") as f: json.dump(stk_meta,f,indent=1,default=str)
meta_diff={"only_suspect":sorted(set(sus_meta)-set(stk_meta)),"only_stock":sorted(set(stk_meta)-set(sus_meta)),"differing":{}}
for k in sorted(set(sus_meta)&set(stk_meta)):
    if str(sus_meta[k])!=str(stk_meta[k]): meta_diff["differing"][k]={"suspect":str(sus_meta[k])[:500],"stock":str(stk_meta[k])[:500]}
result["meta_diff"]=meta_diff
out(f"META only_sus={meta_diff['only_suspect']} only_stock={meta_diff['only_stock']} differing_keys={list(meta_diff['differing'].keys())}")
# ---- templates
sus_tpl=field_str(sus,"tokenizer.chat_template") or ""
stk_tpl=field_str(stk1,"tokenizer.chat_template") or ""
open(os.path.join(STAGE,"template-suspect.txt"),"w").write(sus_tpl)
open(os.path.join(STAGE,"template-stock.txt"),"w").write(stk_tpl)
sl=sus_tpl.splitlines(); tl=stk_tpl.splitlines()
diff=list(difflib.unified_diff(tl, sl, fromfile="stock", tofile="suspect", lineterm=""))
open(os.path.join(STAGE,"template-diff.txt"),"w").write("\n".join(diff))
result["template"]={"suspect_lines":len(sl),"stock_lines":len(tl),"suspect_chars":len(sus_tpl),"stock_chars":len(stk_tpl),"identical":sus_tpl==stk_tpl,"diff_lines":len(diff)}
out(f"TEMPLATE sus_lines={len(sl)} stock_lines={len(tl)} identical={sus_tpl==stk_tpl} diff_lines={len(diff)}")
for line in diff[:120]: out("DIFF| "+line[:300])
# ---- EOF / structure check (suspect)
def tensor_nbytes(t):
    # data is numpy memmap array; nbytes attr is exact stored bytes
    return int(t.data.nbytes)
def eof_check(reader, path):
    fsize=os.path.getsize(path)
    offs=[]
    for t in reader.tensors:
        do=int(getattr(t,"data_offset",0))
        offs.append((do, tensor_nbytes(t), t.name))
    mn=min(o[0] for o in offs); mx_rel=max(o[0]+o[1] for o in offs)
    # interpretation A: data_offset absolute in file
    endA=mx_rel
    # interpretation B: data_offset relative to data start (=mn if mn is first tensor abs offset? then data start unknown) -- report both raw numbers
    return {"file_size":fsize,"min_data_offset":mn,"max_offset_plus_nbytes":mx_rel,"endA_trailing":fsize-mx_rel,"n_tensors":len(reader.tensors)}
sus_eof=eof_check(sus,SUS); result["suspect_eof"]=sus_eof
out(f"EOF suspect {sus_eof}")
stk_eof1=eof_check(stk1,STOCK1); stk_eof2=eof_check(stk2,STOCK2)
result["stock_eof"]={"shard1":stk_eof1,"shard2":stk_eof2}
out(f"EOF stock1 {stk_eof1}"); out(f"EOF stock2 {stk_eof2}")
# ---- tensor hashing + diff (FULL)
def hash_tensors(reader, label):
    d={}
    for i,t in enumerate(reader.tensors):
        h=hashlib.sha256()
        arr=t.data
        flat=arr.reshape(-1) if hasattr(arr,"reshape") else arr
        # view as bytes in chunks via tobytes on slices of the underlying uint8 view
        try:
            u8=arr.view("uint8").reshape(-1)
            step=64*1024*1024
            for j in range(0, u8.shape[0], step): h.update(u8[j:j+step].tobytes())
        except Exception:
            h.update(arr.tobytes())
        if t.name in d: out(f"WARN duplicate tensor name in {label}: {t.name}")
        d[t.name]={"sha256":h.hexdigest(),"nbytes":tensor_nbytes(t),"type":str(t.tensor_type),"shape":[int(x) for x in t.shape]}
        if i%50==0: hb(f"hash {label} {i}/{len(reader.tensors)}")
    return d
sus_t=hash_tensors(sus,"suspect")
stk_t={}
for r_,lab in [(stk1,"stock1"),(stk2,"stock2")]:
    part=hash_tensors(r_,lab)
    for k,v in part.items():
        if k in stk_t: out(f"WARN duplicate across stock shards: {k}")
        stk_t[k]=v
json.dump(sus_t, open(os.path.join(STAGE,"tensors-suspect.json"),"w"), indent=0)
json.dump(stk_t, open(os.path.join(STAGE,"tensors-stock.json"),"w"), indent=0)
common=set(sus_t)&set(stk_t)
changed=[]; same=0
for n in sorted(common):
    if sus_t[n]["sha256"]!=stk_t[n]["sha256"]: changed.append(n)
    else: same+=1
only_sus=sorted(set(sus_t)-set(stk_t)); only_stk=sorted(set(stk_t)-set(sus_t))
def layer_of(n):
    m=re.search(r"blk\.(\d+)\.", n); return int(m.group(1)) if m else -1
from collections import Counter
lay_counter=Counter(layer_of(n) for n in changed)
result["tensor_diff"]={"suspect_n":len(sus_t),"stock_n":len(stk_t),"common":len(common),"changed":len(changed),"unchanged":same,"only_suspect":only_sus,"only_stock":only_stk,"changed_names":changed,"changed_by_layer":{str(k):v for k,v in sorted(lay_counter.items())},"changed_min_layer":min([layer_of(n) for n in changed],default=None),"changed_max_layer":max([layer_of(n) for n in changed],default=None)}
out(f"TENSORS sus={len(sus_t)} stock={len(stk_t)} common={len(common)} changed={len(changed)} unchanged={same} only_sus={len(only_sus)} only_stk={len(only_stk)}")
out(f"CHANGED by layer: {dict(sorted(lay_counter.items()))}")
out(f"CHANGED names: {changed}")
json.dump(result, open(RES,"w"), indent=1, default=str)
out("JOB05 DONE")
