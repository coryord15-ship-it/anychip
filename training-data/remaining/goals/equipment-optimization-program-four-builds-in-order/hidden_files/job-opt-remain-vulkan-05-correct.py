import subprocess, os, json, time, threading

OUT="~/vulkan-compare"
VK="~/src/llama.cpp/build-vulkan/bin"
HIP9070="~/src/llama.cpp/build-hip-mgr/bin"
HIP5700="~/src/llama.cpp/build-hip-gfx1010/bin"
M05="~/l2r/models/qwen2.5-0.5b-instruct-q4_k_m.gguf"
PROMPT="The capital of France is Paris. The capital of Germany is"
def log(m): print(m, flush=True)
def run(cmd, env, timeout=1200):
    e=dict(os.environ); e.update(env); e["HF_HUB_OFFLINE"]="1"
    t0=time.time(); r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
    return r, time.time()-t0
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
threading.Thread(target=watcher, daemon=True).start()

log("=== fresh HIP-only 9070 0.5B recheck (after cooldown, no Vulkan in this job before it) ===")
time.sleep(30)
for rnd in range(2):
    outf=f"{OUT}/bench-05-9070-hip-fresh-r{rnd}.jsonl"; errf=f"{OUT}/bench-05-9070-hip-fresh-r{rnd}.err"
    r,wall=run(f"{HIP9070}/llama-bench -m {M05} -ngl 99 -p 128 -n 32 -r 2 -o jsonl > {outf} 2> {errf}", {"HIP_VISIBLE_DEVICES":"0","TENSILE_AUTO_GSU_ALGO":"1"})
    pp=tg=None
    for line in open(outf):
        d=json.loads(line)
        if d.get("n_gen",0)>0: tg=d["avg_ts"]
        if d.get("n_prompt",0)>0: pp=d["avg_ts"]
    log(f"HIP9070-FRESH r{rnd} rc={r.returncode} pp={pp} tg={tg} name_ok={'RX 9070 XT' in open(errf).read()}")

log("=== correctness: same prompt, greedy, per card per backend ===")
def gen(tag, binpath, env, name):
    outf=f"{OUT}/cli-{tag}.out"; errf=f"{OUT}/cli-{tag}.err"
    base=f"{binpath}/llama-cli -m {M05} -ngl 99 -p \"{PROMPT}\" -n 48 --temp 0 --seed 42"
    r,wall=run(f"{base} -no-cnv > {outf} 2> {errf}", env)
    if r.returncode!=0:
        log(f"CLI {tag} -no-cnv rc={r.returncode}, retrying plain")
        r,wall=run(f"{base} > {outf} 2> {errf}", env)
    txt=open(outf).read(); err=open(errf).read()
    ok=name in err or name in txt
    gen_txt=txt.split(PROMPT)[-1].strip() if PROMPT in txt else txt.strip()
    log(f"CLI {tag} rc={r.returncode} wall={wall:.0f}s name_ok={ok} GEN={gen_txt[:220]!r}")
    return gen_txt
G={}
G["9070-vk"]=gen("9070-vk", VK, {"GGML_VK_VISIBLE_DEVICES":"0"}, "RX 9070 XT")
G["9070-hip"]=gen("9070-hip", HIP9070, {"HIP_VISIBLE_DEVICES":"0","TENSILE_AUTO_GSU_ALGO":"1"}, "RX 9070 XT")
G["5700-vk"]=gen("5700-vk", VK, {"GGML_VK_VISIBLE_DEVICES":"1"}, "RX 5700 XT")
G["5700-hip"]=gen("5700-hip", HIP5700, {"HIP_VISIBLE_DEVICES":"1","TENSILE_AUTO_GSU_ALGO":"1"}, "RX 5700 XT")
for card in ("9070","5700"):
    a,b=G[f"{card}-vk"],G[f"{card}-hip"]
    log(f"AGREE {card}: identical={a==b}")
    if a!=b:
        log(f"  VK : {a[:300]!r}"); log(f"  HIP: {b[:300]!r}")
STOP=True; time.sleep(2)
nonloop=sorted(a for a in NET if not (a.startswith("127.") or a.startswith("[::1]") or a=="::1"))
log(f"NETWORK established={sorted(NET)} NONLOOPBACK={nonloop}")
open(f"{OUT}/correctness.json","w").write(json.dumps({"gen":G,"nonloopback":nonloop}, indent=1))
r,_=run("pgrep -af 'llama-' | grep -v pgrep; echo POST_DONE", {})
log("POST_PROCS: "+r.stdout.strip()[:200])
log("[done] vulkan-correct")
print("HOLD", flush=True); time.sleep(15)
