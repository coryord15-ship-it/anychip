#!/usr/bin/env python3
import os, subprocess, time, json, re, statistics, threading
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def run(cmd, timeout=600, env=None):
    e=dict(os.environ)
    if env: e.update(env)
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        return r.returncode, (r.stdout or "")+(r.stderr or "")
    except Exception as ex:
        return -9, f"TIMEOUT {ex}"
hb("smoke/grade/speed start")
rc,o=run("for d in /sys/bus/pci/devices/*; do v=$(cat $d/vendor 2>/dev/null); dev=$(cat $d/device 2>/dev/null); if [ \"$v\" = \"0x1002\" ] && { [ \"$dev\" = \"0x731f\" ] || [ \"$dev\" = \"0xab38\" ]; }; then echo on | sudo -n tee $d/power/control >/dev/null 2>&1; echo \"$d control=$(cat $d/power/control)\"; fi; done; pkill -f llama-server; true")
out("PWR "+o.strip().replace("\n"," | ")[:250])
p="~/joe-link/opt-llama-phases.json"
d=json.load(open(p)); d["items"][3]["state"]="running"; d["updated"]=time.strftime("%Y-%m-%dT%H:%M:%S"); json.dump(d,open(p,"w"),indent=1)

NET=set(); NET_STOP=threading.Event()
def ss_peers():
    s=set()
    try:
        r=subprocess.run("ss -tp state established 2>/dev/null", shell=True, capture_output=True, text=True, timeout=10)
        for ln in r.stdout.splitlines()[1:]:
            parts=ln.split()
            if len(parts)>=5:
                peer=parts[4]
                if not (peer.startswith("127.") or peer.startswith("[::1]")): s.add(peer)
    except Exception: pass
    return s
NET_BASE=ss_peers()
def netwatch():
    while not NET_STOP.is_set():
        NET.update(ss_peers()-NET_BASE); time.sleep(5)
nth=threading.Thread(target=netwatch, daemon=True); nth.start()

BIN="~/src/llama.cpp/build-hip-b8x2/bin"
MODEL="~/survey/a2/Qwen2.5-3B-Instruct-Q8_0.gguf"
ENV={"HIP_VISIBLE_DEVICES":"1","HF_HUB_OFFLINE":"1"}
rc,help_o=run(f"{BIN}/llama-cli --help 2>&1 | grep -iE 'conversation|single-turn|display-prompt' | head -8", timeout=120)
out("HELP "+help_o.replace("\n"," | ")[:400])
flags=""
if "--no-conversation" in help_o or "-no-cnv" in help_o: flags="-no-cnv"
rc,o=run("rocminfo 2>/dev/null | grep -A1 'gfx1010' | head -4; ls -lh "+MODEL)
out("MODEL "+o.replace("\n"," | ")[:300])

def cli_gen(prompt, n, extra_env):
    env=dict(ENV); env.update(extra_env)
    cmd=f"{BIN}/llama-cli -m {MODEL} -p \"{prompt}\" -n {n} --temp 0 --top-k 1 -ngl 99 -c 1024 {flags} --no-warmup 2>&1"
    rc,o=run(cmd, timeout=900, env=env)
    return rc,o

# ---- SMOKE (packed path, debug on) ----
hb("smoke")
rc,o=cli_gen("The capital of France is", 16, {"GGML_B8X2_DEBUG":"1"})
out("SMOKE rc=%d" % rc)
hits=o.count("B8X2_GEMV hit")
out(f"SMOKE b8x2_hits_printed={hits}")
dev_ok = "5700" in o
out("SMOKE device_5700_in_output=%s" % dev_ok)
# extract generation: find prompt text, take what follows last occurrence
gen=""
idx=o.rfind("The capital of France is")
if idx>=0: gen=o[idx+len("The capital of France is"):].split("llama_perf")[0].strip()
out("SMOKE_GEN>>>" + gen[:300].replace("\n"," ") + "<<<")
out("SMOKE sane_paris=%s" % ("Paris" in gen))

# ---- GRADE ----
hb("grade")
prompts=json.load(open("~/hip-kernel/b5/prompts.json"))["prompts"]
ref=json.load(open("~/hip-kernel/b5/cpu_ref.json"))
# build decoder from B5 tokenizer source (first part, before PROMPTS =)
tsrc=open("~/hip-kernel/b5/tokenizer.py").read().split("PROMPTS =")[0]
g={}; exec(tsrc, g); decode=g["decode"]
total_agree=0
for pi,pr in enumerate(prompts):
    exp_ids=ref[f"p{pi}"]["argmaxes"]  # 8 ids
    exp_text=decode(exp_ids)
    rc,o=cli_gen(pr["text"], 8, {"GGML_B8X2_DEBUG":"1"})
    gen=""
    idx=o.rfind(pr["text"])
    if idx>=0: gen=o[idx+len(pr["text"]):].split("llama_perf")[0]
    # llama-cli may add a leading space/newlines; compare stripped-start
    gen_clean=gen.lstrip("\n")
    match = gen_clean.startswith(exp_text)
    # per-token agreement: longest prefix of exp ids whose decode is a prefix of gen
    agree=0
    for k in range(1,9):
        if gen_clean.startswith(decode(exp_ids[:k])): agree=k
        else: break
    total_agree+=agree
    out(f"GRADE p{pi} agree={agree}/8 expected_text={exp_text!r} gen_text={gen_clean[:80]!r} full_match={match} hits={o.count('B8X2_GEMV hit')}")
out(f"GRADE_TOTAL {total_agree}/16")

# ---- SPEED ----
hb("speed bench")
d=json.load(open(p)); d["items"][3]["state"]="done" if ("Paris" in gen or total_agree>0) else "running"; d["items"][4]["state"]="done" if total_agree==16 else "failed"; d["items"][4]["note"]=f"llama-cli greedy 8 tokens vs B5 FP64 cpu_ref.json: {total_agree}/16 argmax agreement (text-prefix method)."; d["items"][5]["state"]="running"; d["updated"]=time.strftime("%Y-%m-%dT%H:%M:%S"); json.dump(d,open(p,"w"),indent=1)
res={"packed":[],"stock":[]}
for rnd in range(2):
    for label,extra in [("packed",{}),("stock",{"GGML_B8X2_GEMV":"0"})]:
        env=dict(ENV); env.update(extra)
        rc,o=run(f"{BIN}/llama-bench -m {MODEL} -p 512 -n 128 -ngl 99 -r 2 2>&1", timeout=1800, env=env)
        tg=None; pp=None
        for ln in o.splitlines():
            if "tg128" in ln:
                m=re.findall(r"([\d.]+) ±", ln);  tg=float(m[-1]) if m else None
            if "pp512" in ln:
                m=re.findall(r"([\d.]+) ±", ln);  pp=float(m[-1]) if m else None
        out(f"BENCH {label} round{rnd} rc={rc} pp512={pp} tg128={tg}")
        if tg: res[label].append(tg)
        hb(f"bench {label} {rnd} done")
for label in res:
    if res[label]: out(f"SPEED {label} tg128 median={statistics.median(res[label]):.2f} runs={res[label]}")
if res["packed"] and res["stock"]:
    out(f"SPEED_RATIO packed/stock = {statistics.median(res['packed'])/statistics.median(res['stock']):.3f}x ; packed vs harness 46.41 = {statistics.median(res['packed'])/46.41:.3f}x")
NET_STOP.set(); nth.join(timeout=5)
out("NETWATCH new_nonloopback=%s" % (sorted(NET) if NET else "NONE"))
out("[done] opt-llama-smoke-grade-speed")
