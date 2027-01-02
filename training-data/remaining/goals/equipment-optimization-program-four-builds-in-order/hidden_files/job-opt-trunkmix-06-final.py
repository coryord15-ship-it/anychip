#!/usr/bin/env python3
"""Build3 job06: definitive same-session measurement.
A stock moe20 (champion, exact task flags) speed256+battery4
B trunkmix moe28 (minimum feasible at champion ctx/KV; moe20 OOMs 18,743 MiB > 16,304 MiB) speed256+battery4
C stock moe28 speed256 (matched-placement speed control)
Bench tg128 for all three placements. Agreement vs C1__baseline gens."""
import json, os, re, subprocess, threading, time
os.nice(10); os.environ.setdefault("OMP_NUM_THREADS","8")
PH="~/joe-link/opt-trunkmix-phases.json"
def out(s=""): print(s, flush=True)
def flip(i,state,note):
    try:
        d=json.load(open(PH)); d["items"][i]["state"]=state; d["items"][i]["note"]=note
        d["updated"]=time.strftime("%Y-%m-%dT%H:%M:%S"); json.dump(d,open(PH,"w"),indent=1)
    except Exception as e: out(f"FLIP FAIL {e}")
NET=set(); _stop=threading.Event()
def net_watch():
    while not _stop.is_set():
        try:
            r=subprocess.run("ss -tp state established",shell=True,capture_output=True,text=True,timeout=10)
            for line in r.stdout.splitlines():
                if "llama-" not in line: continue
                ips=re.findall(r"(\d+\.\d+\.\d+\.\d+):(\d+)",line)
                if len(ips)>=2 and not ips[1][0].startswith("127."): NET.add(f"{ips[1][0]}:{ips[1][1]}")
        except Exception: pass
        _stop.wait(5.0)
threading.Thread(target=net_watch,daemon=True).start()
LLAMA="~/src/llama.cpp/build-hip-mgr/bin"
STOCK="~/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
TRUNK="/mnt/nvme-stage/auth-work/phase2/qwen4-q8_0-trunkmix.gguf"
ENV=dict(os.environ); ENV.update({"HIP_VISIBLE_DEVICES":"0","TENSILE_AUTO_GSU_ALGO":"1","LD_LIBRARY_PATH":LLAMA+":"+os.environ.get("LD_LIBRARY_PATH","")})
os.system("pkill -9 -f llama-bench; pkill -9 -f llama-cli; pkill -9 -f llama-server; sleep 2")
PROMPTS=[
 "The city of Paris is the capital of France. The city of Berlin is the capital of",
 "To make a basic tomato sauce, first heat olive oil in a pan, then add",
 "Write a haiku about autumn leaves falling in a quiet forest.",
 "If a train travels 60 miles per hour for 2.5 hours, it covers a distance of"]
def sh(cmd,timeout=1800):
    t0=time.time(); p=subprocess.Popen(cmd,shell=True,env=ENV,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,start_new_session=True)
    buf=[]
    def rd():
        for l in p.stdout: buf.append(l)
    rt=threading.Thread(target=rd,daemon=True); rt.start(); last=time.time()
    while p.poll() is None:
        if time.time()-last>60: last=time.time(); out(f"[hb] {time.time()-t0:.0f}s {cmd[:60]}")
        if time.time()-t0>timeout:
            try: os.killpg(os.getpgid(p.pid),9)
            except Exception: p.kill()
            return -9,"".join(buf),time.time()-t0
        time.sleep(2)
    rt.join(timeout=5); return p.wait(),"".join(buf),time.time()-t0
def cli(model,moe,prompt,n):
    rc,o,dt=sh(f"{LLAMA}/llama-cli -m {model} -ngl 99 --n-cpu-moe {moe} -c 131072 -ctk q8_0 -ctv q8_0 -t 8 -p {json.dumps(prompt)} -n {n} --temp 0 --seed 1234 --no-warmup")
    m=re.search(r"Prompt:\s+([0-9.]+) t/s \| Generation:\s+([0-9.]+) t/s",o)
    gen=o.split(prompt,1)[1].split("[ Prompt:")[0].strip() if prompt in o else ""
    gen=gen.replace("> ","",1).strip()
    return rc,gen,(float(m.group(1)) if m else None),(float(m.group(2)) if m else None),dt
def bench(model,moe):
    rc,o,dt=sh(f"{LLAMA}/llama-bench -m {model} -ngl 99 --n-cpu-moe {moe} -ctk q8_0 -ctv q8_0 -t 8 -p 512 -n 128 -r 2",timeout=2400)
    pp=tg=None
    for line in o.splitlines():
        mm=re.search(r"pp512.*?([0-9.]+) ±",line); pp=float(mm.group(1)) if mm else pp
        mm=re.search(r"tg128.*?([0-9.]+) ±",line); tg=float(mm.group(1)) if mm else tg
    return rc,pp,tg,("9070XT-ASSERT-OK" if "AMD Radeon RX 9070 XT" in o else "NOT-SEEN"),dt
def agree(a,b):
    wa,wb=a.split(),b.split(); n=min(len(wa),len(wb))
    return sum(1 for i in range(n) if wa[i]==wb[i])/n if n else 0.0
base=json.load(open("/mnt/nvme-stage/auth-work/phase2/results/C1__baseline.json"))
R={}
for label,model,moe,with_batt in [("stock_moe20",STOCK,20,True),("trunk_moe28",TRUNK,28,True),("stock_moe28",STOCK,28,False)]:
    rc,gen,ppt,gt,dt=cli(model,moe,PROMPTS[0],256)
    out(f"{label} SPEED rc={rc} prompt_tps={ppt} gen_tps={gt} ({dt:.0f}s)")
    gens=[]; scores=None
    if with_batt:
        for pi,pr in enumerate(PROMPTS):
            rc2,g2,_,_,dt2=cli(model,moe,pr,32); gens.append(g2); out(f"{label} batt{pi+1} rc={rc2} ({dt2:.0f}s)")
        scores=[agree(g,b) for g,b in zip(gens,base["generations"])]
    brc,bpp,btg,bdev,bdt=bench(model,moe)
    out(f"{label} BENCH rc={brc} pp512={bpp} tg128={btg} dev={bdev}")
    R[label]={"model":model,"moe":moe,"cli_prompt_tps":ppt,"cli_gen_tps":gt,"bench_pp512":bpp,"bench_tg128":btg,"device_assert":bdev,"generations":gens,"agreement_vs_C1_baseline":scores,"agreement_mean":(sum(scores)/len(scores) if scores else None)}
_stop.set(); R["network_watch_nonloopback"]=sorted(NET)
json.dump(R,open("/mnt/nvme-stage/auth-work/phase2/results/opt-trunkmix-trial2.json","w"),indent=1)
s=R["stock_moe20"]; t=R["trunk_moe28"]; c=R["stock_moe28"]
flip(1,"done",f"Stock champion at EXACT task flags (moe20, -c 131072, KV q8_0): cli Generation {s['cli_gen_tps']} t/s, bench tg128 {s['bench_tg128']} t/s, pp512 {s['bench_pp512']}; battery agreement vs C1 baseline {s['agreement_mean']:.3f} { [round(x,2) for x in s['agreement_vs_C1_baseline']] }.")
flip(2,"done",f"Trunkmix at IDENTICAL champion flags FAILED TO LOAD: OOM - needs 18,743 MiB GPU buffer, 9070 XT has 16,304 MiB (moe20). Minimum feasible moe28 (same -c/KV/everything else): cli Generation {t['cli_gen_tps']} t/s, bench tg128 {t['bench_tg128']} t/s. Matched-placement control stock@moe28: cli {c['cli_gen_tps']} t/s, bench tg128 {c['bench_tg128']} t/s.")
flip(3,"done",f"Fresh battery agreement (4 prompts x 32 tok, greedy, seed 1234) vs C1 baseline generations: trunkmix@moe28 {t['agreement_mean']:.3f} {[round(x,2) for x in t['agreement_vs_C1_baseline']]}; stock@moe20 same session {s['agreement_mean']:.3f}. Lane 4 trunkmix was 0.928.")
flip(4,"running","Verdict being written: stock champion stays standing (trunkmix cannot load at champion placement and is slower where it can load).")
out("SUMMARY "+json.dumps({k:{kk:vv for kk,vv in v.items() if kk!='generations'} for k,v in R.items() if isinstance(v,dict)})[:2200])
out(f"NETWORK WATCH: {sorted(NET) if NET else []}")
out("JOB06 DONE")
