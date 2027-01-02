import subprocess, os, json, time, threading, re, resource

OUT="~/champion-profile"; os.makedirs(OUT, exist_ok=True)
BIN="~/src/llama.cpp/build-hip-mgr/bin"
MODEL="~/q1/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
ENV=dict(os.environ); ENV["HIP_VISIBLE_DEVICES"]="0"; ENV["TENSILE_AUTO_GSU_ALGO"]="1"; ENV["HF_HUB_OFFLINE"]="1"
SUM=[]

def log(m): print(m, flush=True); SUM.append(m)
def run(cmd, timeout=2400, env=ENV):
    t0=time.time(); r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
    return r, time.time()-t0

# network watch: sample ss during the whole job
NET=set(); STOP=False
def watcher():
    while not STOP:
        try:
            r=subprocess.run("ss -tn state established", shell=True, capture_output=True, text=True, timeout=10)
            for line in r.stdout.splitlines()[1:]:
                parts=line.split()
                if len(parts)>=5: NET.add(parts[4])
        except Exception: pass
        time.sleep(1.0)
wt=threading.Thread(target=watcher, daemon=True); wt.start()

log("=== preamble ===")
r,_=run("pgrep -af 'llama-' | grep -v pgrep; echo PGREP_RC=$?; rocm-smi --showclocks 2>/dev/null | head -30")
log(r.stdout.strip()[:800])
r,_=run(f"{BIN}/llama-bench --list-devices 2>&1 | head -12")
log("DEVICES: "+ " | ".join(x.strip() for x in r.stdout.splitlines() if "Radeon" in x or "ROCm" in x)[:500])
r,_=run(f"ls -la {MODEL} ~/q1/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf")
log(r.stdout.strip()[:300])

def bench(moe, reps, tag):
    outf=f"{OUT}/bench-moe{moe}.jsonl"; errf=f"{OUT}/bench-moe{moe}.stderr.txt"
    cmd=(f"{BIN}/llama-bench -m {MODEL} -ngl 99 -ncmoe {moe} -ctk q8_0 -ctv q8_0 "
         f"-p 512 -n 128 -r {reps} -o jsonl > {outf} 2> {errf}")
    log(f"[hb] bench moe={moe} starting")
    r,wall=run(cmd)
    tg=None; pp=None
    try:
        for line in open(outf):
            d=json.loads(line)
            if d.get("n_gen",0)>0: tg=d["avg_ts"]
            if d.get("n_prompt",0)>0: pp=d["avg_ts"]
    except Exception as e: log(f"parse err moe{moe}: {e}")
    errtail=open(errf).read()[-400:] if os.path.exists(errf) else ""
    log(f"BENCH moe={moe} rc={r.returncode} wall={wall:.0f}s tg128={tg} pp512={pp}" + ("" if tg else " ERRTAIL: "+errtail.replace("\n"," ")[:350]))
    return tg

log("=== baseline (champion, moe=20) ===")
base=bench(20, 3, "champion")
log("=== attribution probes (NOT champion measurements) ===")
probe={}
for moe in (28, 36, 40, 12):
    probe[moe]=bench(moe, 2, "probe")

log("=== cli --perf run (exact champion flags incl -c 131072) ===")
prompt="The valley lay quiet under a grey morning sky, and the dwarf hefted his axe, checked the edge with his thumb, and set off down the old road toward the mountain gate, whistling an old mining tune as he went."
cmd=(f"{BIN}/llama-cli -m {MODEL} -ngl 99 -ncmoe 20 -c 131072 -ctk q8_0 -ctv q8_0 --perf -no-cnv "
     f"-p \"{prompt}\" -n 256 --temp 0 --seed 1234 > {OUT}/cli.out 2> {OUT}/cli.err")
t0=time.time(); r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=2400, env=ENV); wall=time.time()-t0
ru=resource.getrusage(resource.RUSAGE_CHILDREN)
err=open(f"{OUT}/cli.err").read()
gen=re.findall(r"[Gg]eneration[^0-9]*([0-9.]+)\s*t/s", err+open(f"{OUT}/cli.out").read())
perf_lines=[l for l in err.splitlines() if "perf" in l.lower() or "llama_perf" in l]
log(f"CLI rc={r.returncode} wall={wall:.0f}s gen_tps={gen} child_user={ru.ru_utime:.1f}s child_sys={ru.ru_stime:.1f}s")
log("PERF_LINES_BEGIN"); [log(l[:300]) for l in perf_lines[:60]]; log("PERF_LINES_END")

log("=== perf stat attempt (attribution method 2 support) ===")
cmd=(f"perf stat -e task-clock,context-switches,cpu-migrations {BIN}/llama-bench -m {MODEL} -ngl 99 -ncmoe 20 "
     f"-ctk q8_0 -ctv q8_0 -p 0 -n 128 -r 1 -o jsonl > {OUT}/perfstat-bench.jsonl 2> {OUT}/perfstat.txt")
r,wall=run(cmd)
log("PERFSTAT: "+" ".join(x.strip() for x in open(f"{OUT}/perfstat.txt").read().splitlines() if x.strip())[:700])

log("=== perf record attempt ===")
cmd=(f"perf record -o {OUT}/perf.data -g --call-graph dwarf -F 99 {BIN}/llama-cli -m {MODEL} -ngl 99 -ncmoe 20 "
     f"-c 4096 -ctk q8_0 -ctv q8_0 -no-cnv -p \"{prompt}\" -n 96 --temp 0 --seed 1234 > {OUT}/perfrec.out 2> {OUT}/perfrec.err")
r,wall=run(cmd)
log(f"PERFREC rc={r.returncode} wall={wall:.0f}s err="+" ".join(open(f"{OUT}/perfrec.err").read().split())[:400])
if r.returncode==0:
    r2,_=run(f"perf report -i {OUT}/perf.data --stdio --no-children 2>/dev/null | head -60")
    open(f"{OUT}/perf-report.txt","w").write(r2.stdout)
    log("PERFREPORT_BEGIN"); [log(l[:200]) for l in r2.stdout.splitlines()[:45]]; log("PERFREPORT_END")

STOP=True; time.sleep(2)
nonloop=sorted(a for a in NET if not (a.startswith("127.") or a.startswith("[::1]") or a=="::1"))
log(f"NETWORK_WATCH established_remote_addrs={sorted(NET)} NONLOOPBACK={nonloop}")
r,_=run("pgrep -af 'llama-' | grep -v pgrep; echo POST_PGREP_RC=$?")
log("POST_PROCS: "+r.stdout.strip()[:200])
summary={"baseline_tg128": base, "probes": {str(k): v for k, v in probe.items()}, "cli_gen": gen, "nonloopback": nonloop}
open(f"{OUT}/summary.json","w").write(json.dumps(summary, indent=1))
log("SUMMARY_JSON "+json.dumps(summary))
log("[done] champion-measure")
print("HOLD", flush=True); time.sleep(20)
