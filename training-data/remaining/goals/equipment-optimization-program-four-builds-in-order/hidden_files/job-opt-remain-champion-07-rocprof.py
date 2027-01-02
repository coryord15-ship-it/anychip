import subprocess, os, json, time, threading, re, glob, csv

OUT="~/champion-profile"
BIN="~/src/llama.cpp/build-hip-mgr/bin"
MODEL="~/q1/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
ENV=dict(os.environ); ENV["HIP_VISIBLE_DEVICES"]="0"; ENV["TENSILE_AUTO_GSU_ALGO"]="1"; ENV["HF_HUB_OFFLINE"]="1"
def log(m): print(m, flush=True)
def run(c,t=1200,env=ENV):
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t,env=env); return r

log("=== grep cli2.out for perf/timing ===")
r=run("grep -inE 'perf|eval time|graph|node' ~/champion-profile/cli2.out | head -40; echo ---SIZE---; wc -c ~/champion-profile/cli2.out")
log(r.stdout.strip()[:2500])

log("=== rocprofv3 kernel trace on tg bench (moe=20) ===")
r=run(f"rm -rf {OUT}/rocprof; mkdir -p {OUT}/rocprof; timeout 900 rocprofv3 --kernel-trace --memory-copy-trace --output-directory {OUT}/rocprof --output-file champ -- {BIN}/llama-bench -m {MODEL} -ngl 99 -ncmoe 20 -ctk q8_0 -ctv q8_0 -p 0 -n 128 -r 1 2>&1 | tail -5")
log("ROCPROF_RUN: "+(r.stdout+r.stderr).strip()[-600:])
r=run(f"ls -la {OUT}/rocprof/ {OUT}/rocprof/*/ 2>/dev/null | head -30")
log(r.stdout.strip()[:1200])
# aggregate kernel durations from any csv/json produced
agg={}
for f in glob.glob(f"{OUT}/rocprof/**/*.csv", recursive=True)+glob.glob(f"{OUT}/rocprof/**/*.json", recursive=True):
    log("TRACEFILE "+f+" "+str(os.path.getsize(f)))
    if f.endswith(".csv"):
        try:
            rd=csv.DictReader(open(f))
            cols=rd.fieldnames or []
            log("COLS "+str(cols)[:300])
            n=0; tot=0.0
            for row in rd:
                n+=1
                for k in cols:
                    if k and ("Duration" in k or "duration" in k):
                        try: tot+=float(row[k])
                        except Exception: pass
                        break
            log(f"CSV rows={n} total_duration_units={tot:.3e}")
        except Exception as e: log("csv err "+str(e))

log("=== cli run, fixed thread sampler ===")
PROMPT="The valley lay quiet under a grey morning sky, and the dwarf hefted his axe, checked the edge with his thumb, and set off down the old road toward the mountain gate, whistling an old mining tune as he went."
cmd=f"{BIN}/llama-cli -m {MODEL} -ngl 99 -ncmoe 20 -c 131072 -ctk q8_0 -ctv q8_0 -p \"{PROMPT}\" -n 256 --temp 0 --seed 1234"
proc=subprocess.Popen(cmd, shell=True, stdout=open(f"{OUT}/cli4.out","w"), stderr=subprocess.STDOUT, env=ENV)
lid=None
for _ in range(240):
    r=subprocess.run("pgrep -f '^~/src/llama.cpp/build-hip-mgr/bin/llama-cli -m'", shell=True, capture_output=True, text=True)
    ids=[x for x in r.stdout.split() if x.strip()]
    if ids: lid=int(ids[0]); break
    if proc.poll() is not None: break
    time.sleep(0.25)
log(f"CLI4 lid={lid}")
CLK=100.0; prev={}; total={}
t0=time.time()
while proc.poll() is None and lid:
    time.sleep(0.2)
    try: tids=os.listdir(f"/proc/{lid}/task")
    except Exception: break
    for tid in tids:
        try:
            comm=open(f"/proc/{lid}/task/{tid}/comm").read().strip()
            raw=open(f"/proc/{lid}/task/{tid}/stat").read()
            st=raw.rsplit(")",1)[1].split()
            ut=int(st[11])+int(st[12])  # fields 14,15 overall -> idx 11,12 after comm
            key=(tid,comm)
            if key in prev:
                d=(ut-prev[key])/CLK
                if d>0: total[comm]=total.get(comm,0.0)+d
            prev[key]=ut
        except Exception: pass
proc.wait(); wall=time.time()-t0
out4=open(f"{OUT}/cli4.out").read()
gen4=re.findall(r"Generation:\s*([0-9.]+)\s*t/s", out4)
log(f"CLI4 rc={proc.returncode} wall={wall:.1f}s gen={gen4} thread_cpu={json.dumps({k: round(v,2) for k,v in sorted(total.items(), key=lambda x:-x[1])})}")
open(f"{OUT}/summary3.json","w").write(json.dumps({"cli4_gen":gen4,"cli4_wall":wall,"thread_cpu":total}, indent=1))
log("[done] champion-rocprof")
print("HOLD", flush=True); time.sleep(20)
