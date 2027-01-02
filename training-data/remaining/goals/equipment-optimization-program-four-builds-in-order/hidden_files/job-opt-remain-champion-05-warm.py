import subprocess, os, json, time, threading, re

OUT="~/champion-profile"
BIN="~/src/llama.cpp/build-hip-mgr/bin"
MODEL="~/q1/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
ENV=dict(os.environ); ENV["HIP_VISIBLE_DEVICES"]="0"; ENV["TENSILE_AUTO_GSU_ALGO"]="1"; ENV["HF_HUB_OFFLINE"]="1"
def log(m): print(m, flush=True)
NET=set(); STOP=False
def watcher():
    while not STOP:
        try:
            r=subprocess.run("ss -tn state established", shell=True, capture_output=True, text=True, timeout=10)
            for line in r.stdout.splitlines()[1:]:
                p=line.split()
                if len(p)>=5: NET.add(p[4])
        except Exception: pass
        time.sleep(1.0)
threading.Thread(target=watcher, daemon=True).start()

def bench(moe, reps, tag):
    outf=f"{OUT}/wbench-{tag}.jsonl"; errf=f"{OUT}/wbench-{tag}.err"
    cmd=f"{BIN}/llama-bench -m {MODEL} -ngl 99 -ncmoe {moe} -ctk q8_0 -ctv q8_0 -p 0 -n 128 -r {reps} -o jsonl > {outf} 2> {errf}"
    r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=1800, env=ENV)
    tg=None
    try:
        for line in open(outf):
            d=json.loads(line)
            if d.get("n_gen",0)>0: tg=d["avg_ts"]
    except Exception as e: log(f"parse err {tag}: {e}")
    log(f"WBENCH {tag} moe={moe} rc={r.returncode} tg128={tg}" + ("" if tg else " ERR: "+open(errf).read()[-300:].replace("\n"," ")))
    return tg

log("=== warm interleaved benches (probes labeled; moe=20 = champion) ===")
res={}
seq=[(20,"a"),(40,"p40"),(20,"b"),(28,"p28"),(20,"c"),(36,"p36")]
for moe,tag in seq: res[tag]=bench(moe,2,tag)
log("WBENCH_RESULTS "+json.dumps(res))

PROMPT="The valley lay quiet under a grey morning sky, and the dwarf hefted his axe, checked the edge with his thumb, and set off down the old road toward the mountain gate, whistling an old mining tune as he went."
log("=== cli --perf (champion flags, -c 131072) ===")
cmd=(f"{BIN}/llama-cli -m {MODEL} -ngl 99 -ncmoe 20 -c 131072 -ctk q8_0 -ctv q8_0 --perf "
     f"-p \"{PROMPT}\" -n 256 --temp 0 --seed 1234 > {OUT}/cli2.out 2> {OUT}/cli2.err")
t0=time.time(); r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=1800, env=ENV); wall=time.time()-t0
err=open(f"{OUT}/cli2.err").read(); out=open(f"{OUT}/cli2.out").read()
gen=re.findall(r"[Gg]eneration[^0-9]*([0-9.]+)\s*t/s", err+out)
log(f"CLI2 rc={r.returncode} wall={wall:.0f}s gen={gen}")
tl=[l for l in (err+out).splitlines() if re.search(r"llama_perf|perf_|time.*=|eval time|prompt eval", l)]
log("TIMING_LINES_BEGIN"); [log(l[:260]) for l in tl[:50]]; log("TIMING_LINES_END")

log("=== cli run with thread-CPU + GPU-util sampling ===")
cmd=(f"{BIN}/llama-cli -m {MODEL} -ngl 99 -ncmoe 20 -c 131072 -ctk q8_0 -ctv q8_0 "
     f"-p \"{PROMPT}\" -n 256 --temp 0 --seed 1234")
proc=subprocess.Popen(cmd, shell=True, stdout=open(f"{OUT}/cli3.out","w"), stderr=open(f"{OUT}/cli3.err","w"), env=ENV)
# find the llama-cli pid (child of shell)
lid=None
for _ in range(600):
    r=subprocess.run("pgrep -f 'llama-cli -m ~/q1'", shell=True, capture_output=True, text=True)
    ids=[x for x in r.stdout.split() if x.strip()]
    if ids: lid=int(ids[0]); break
    if proc.poll() is not None: break
    time.sleep(0.5)
log(f"CLI3 llama pid={lid} shell rc so far={proc.poll()}")
CLK=100.0; prev={}; total={}
gpu_samples=[]
t_start=time.time(); last_t=t_start
while proc.poll() is None and lid:
    time.sleep(0.25)
    now=time.time()
    try:
        for tid in os.listdir(f"/proc/{lid}/task"):
            try:
                comm=open(f"/proc/{lid}/task/{tid}/comm").read().strip()
                st=open(f"/proc/{lid}/task/{tid}/stat").read().split()
                ut=int(st[13])+int(st[14])
                if tid in prev:
                    d=(ut-prev[tid][0])/CLK
                    if d>0: total[comm]=total.get(comm,0.0)+d
                prev[tid]=(ut,comm)
            except Exception: pass
    except Exception: pass
    if now-last_t>=2.0:
        last_t=now
        try:
            r=subprocess.run("rocm-smi --showuse 2>/dev/null | grep -oE 'GPU use.*: [0-9]+' | grep -oE '[0-9]+$'", shell=True, capture_output=True, text=True, timeout=8)
            vals=[int(x) for x in r.stdout.split()]
            if vals: gpu_samples.append(vals[0])
        except Exception: pass
proc.wait(); wall=time.time()-t_start
err3=open(f"{OUT}/cli3.err").read()
gen3=re.findall(r"[Gg]eneration[^0-9]*([0-9.]+)\s*t/s", err3+open(f"{OUT}/cli3.out").read())
log(f"CLI3 rc={proc.returncode} wall={wall:.0f}s gen={gen3} thread_cpu_seconds={json.dumps({k: round(v,1) for k,v in sorted(total.items(), key=lambda x:-x[1])})}")
log(f"GPU_UTIL_SAMPLES n={len(gpu_samples)} vals={gpu_samples[:40]}")
STOP=True; time.sleep(2)
nonloop=sorted(a for a in NET if not (a.startswith("127.") or a.startswith("[::1]")))
log(f"NETWORK_WATCH addrs={sorted(NET)} NONLOOPBACK={nonloop}")
r=subprocess.run("pgrep -af 'llama-' | grep -v pgrep; echo RC=$?", shell=True, capture_output=True, text=True)
log("POST_PROCS: "+r.stdout.strip()[:200])
open(f"{OUT}/summary2.json","w").write(json.dumps({"wbench":res,"cli2_gen":gen,"cli3_gen":gen3,"thread_cpu":total,"gpu_samples":gpu_samples,"nonloopback":nonloop}, indent=1))
log("[done] champion-warm")
print("HOLD", flush=True); time.sleep(20)
