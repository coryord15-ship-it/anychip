#!/usr/bin/env python3
"""Build 3 trial: stock champion vs trunkmix, same session, 9070 XT alone.
Real-config harness = llama-cli with the task's champion flags exactly:
-ngl 99 --n-cpu-moe 20 -c 131072 -ctk q8_0 -ctv q8_0 -t 8,
HIP_VISIBLE_DEVICES=0, TENSILE_AUTO_GSU_ALGO=1.
Speed: (a) cli decode eval rate on -n 256 greedy; (b) llama-bench tg128
with same moe/KV flags (bench has no -c flag; noted).
Agreement: standard Lane-4 battery, 4 prompts x 32 tok greedy seed 1234,
word-agreement vs C1__baseline.json generations (Lane 4's reference)."""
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
flip(0,"done","Artifact VERIFIED on box: /mnt/nvme-stage/auth-work/phase2/qwen4-q8_0-trunkmix.gguf = 59,993,231,456 B (59.99 GB, Lane 4 record size) - no rebuild needed. Stock shards also verified (23,664,328,800 + 11,520,258,240 B).")
flip(1,"running","Same-session trial running: llama-cli, champion flags (-ngl 99 --n-cpu-moe 20 -c 131072 KV q8_0), 9070 XT alone, GSU guard on.")
LLAMA="~/src/llama.cpp/build-hip-mgr/bin"
STOCK="~/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
TRUNK="/mnt/nvme-stage/auth-work/phase2/qwen4-q8_0-trunkmix.gguf"
ENV=dict(os.environ); ENV.update({"HIP_VISIBLE_DEVICES":"0","TENSILE_AUTO_GSU_ALGO":"1","LD_LIBRARY_PATH":LLAMA+":"+os.environ.get("LD_LIBRARY_PATH","")})
os.system("pkill -9 -f llama-bench; pkill -9 -f llama-cli; pkill -9 -f llama-server; sleep 2")
FLAGS="-ngl 99 --n-cpu-moe 20 -c 131072 -ctk q8_0 -ctv q8_0 -t 8"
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
        if time.time()-last>60: last=time.time(); out(f"[hb] running {time.time()-t0:.0f}s: {cmd[:70]}")
        if time.time()-t0>timeout:
            try: os.killpg(os.getpgid(p.pid),9)
            except Exception: p.kill()
            return -9,"".join(buf),time.time()-t0
        time.sleep(2)
    rt.join(timeout=5); return p.wait(),"".join(buf),time.time()-t0
def cli_gen(model,prompt,n):
    rc,o,dt=sh(f"{LLAMA}/llama-cli -m {model} {FLAGS} -p {json.dumps(prompt)} -n {n} --temp 0 --seed 1234 --no-warmup")
    gen=o.split(prompt,1)[1].split("[end of text]")[0].strip() if prompt in o else ""
    m=re.search(r"eval time =\s+([0-9.]+) ms /\s+(\d+) runs.*?([0-9.]+) tokens per second",o)
    ev=float(m.group(3)) if m else None
    m2=re.search(r"prompt eval time =\s+([0-9.]+) ms /\s+(\d+) tokens.*?([0-9.]+) tokens per second",o)
    pp=float(m2.group(3)) if m2 else None
    dev="9070XT-ASSERT-OK" if "AMD Radeon RX 9070 XT" in o else "DEVICE-NAME-NOT-SEEN"
    return rc,gen,pp,ev,dev,dt,o[-300:]
def bench(model):
    rc,o,dt=sh(f"{LLAMA}/llama-bench -m {model} -ngl 99 --n-cpu-moe 20 -ctk q8_0 -ctv q8_0 -t 8 -p 512 -n 128 -r 2",timeout=2400)
    pp=tg=None
    for line in o.splitlines():
        m=re.search(r"pp512.*?([0-9.]+) ±",line); pp=float(m.group(1)) if m else pp
        m=re.search(r"tg128.*?([0-9.]+) ±",line); tg=float(m.group(1)) if m else tg
    dev="9070XT-ASSERT-OK" if "AMD Radeon RX 9070 XT" in o else "DEVICE-NAME-NOT-SEEN"
    return rc,pp,tg,dev,dt
def agree(a,b):
    wa,wb=a.split(),b.split(); n=min(len(wa),len(wb))
    return sum(1 for i in range(n) if wa[i]==wb[i])/n if n else 0.0
base=json.load(open("/mnt/nvme-stage/auth-work/phase2/results/C1__baseline.json"))
results={}
for name,model in [("stock",STOCK),("trunkmix",TRUNK)]:
    out(f"=== ARM {name}")
    rc,gen,pp,ev,dev,dt,tail=cli_gen(model,PROMPTS[0],256)
    out(f"{name} SPEEDCLI rc={rc} prompt_tps={pp} decode_tps={ev} dev={dev} ({dt:.0f}s)")
    gens=[]
    for pi,pr in enumerate(PROMPTS):
        rc2,g2,_,_,_,dt2,_=cli_gen(model,pr,32)
        gens.append(g2); out(f"{name} battery{pi+1} rc={rc2} ({dt2:.0f}s) gen[:60]={g2[:60]!r}")
    brc,bpp,btg,bdev,bdt=bench(model)
    out(f"{name} BENCH rc={brc} pp512={bpp} tg128={btg} dev={bdev} ({bdt:.0f}s)")
    scores=[agree(g,b) for g,b in zip(gens,base["generations"])]
    results[name]={"model":model,"cli_prompt_tps":pp,"cli_decode_tps":ev,"bench_pp512":bpp,"bench_tg128":btg,"device_assert":dev,"bench_device_assert":bdev,"generations":gens,"agreement_vs_C1_baseline":scores,"agreement_mean":sum(scores)/len(scores) if scores else None}
    if name=="stock": flip(1,"done",f"Stock champion (same session): cli decode {ev} t/s, bench tg128 {btg} t/s, pp512 {bpp}; battery agreement vs C1 baseline {results[name]['agreement_mean']:.3f}. Flags: -ngl 99 --n-cpu-moe 20 -c 131072 KV q8_0, 9070 alone, GSU guard.")
    else: flip(2,"done",f"Trunkmix (identical settings, same session): cli decode {ev} t/s, bench tg128 {btg} t/s, pp512 {bpp}; battery agreement vs C1 baseline {results[name]['agreement_mean']:.3f}.")
    flip(3,"running","Agreement computed per arm as runs land; final spot-check after both arms.")
# LM Studio standing-config recon (Q-tip's real launcher on Windows side)
out("=== LMSTUDIO PRESETS")
try:
    r=subprocess.run("ls ~/.lmstudio/config-presets/ 2>/dev/null; grep -R -i -l 'Qwen4\\|35B' ~/.lmstudio/config-presets/ 2>/dev/null; test -w ~/.lmstudio/settings.json && echo WIN-C-WRITABLE || echo WIN-C-NOT-WRITABLE",shell=True,capture_output=True,text=True,timeout=60)
    out(r.stdout[:1500])
except Exception as e: out(str(e))
_stop.set()
results["network_watch_nonloopback"]=sorted(NET)
results["flags"]=FLAGS; results["env"]="HIP_VISIBLE_DEVICES=0 TENSILE_AUTO_GSU_ALGO=1"
json.dump(results,open("/mnt/nvme-stage/auth-work/phase2/results/opt-trunkmix-trial.json","w"),indent=1)
out("RESULTS_JSON "+json.dumps({k:{kk:vv for kk,vv in v.items() if kk!='generations'} if isinstance(v,dict) else v for k,v in results.items()})[:2500])
out(f"NETWORK WATCH: {sorted(NET) if NET else []}")
out("JOB03 DONE")
