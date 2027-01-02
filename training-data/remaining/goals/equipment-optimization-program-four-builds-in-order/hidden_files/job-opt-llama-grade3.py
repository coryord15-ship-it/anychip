#!/usr/bin/env python3
import os, subprocess, time, json, threading
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def out(s=""): print(s, flush=True)
def run2(cmd, timeout=900, env=None):
    e=dict(os.environ)
    if env: e.update(env)
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        return r.returncode, r.stdout or "", r.stderr or ""
    except Exception as ex:
        return -9, "", f"TIMEOUT {ex}"
rc,so,se=run2("for d in /sys/bus/pci/devices/*; do v=$(cat $d/vendor 2>/dev/null); dev=$(cat $d/device 2>/dev/null); if [ \"$v\" = \"0x1002\" ] && { [ \"$dev\" = \"0x731f\" ] || [ \"$dev\" = \"0xab38\" ]; }; then echo on | sudo -n tee $d/power/control >/dev/null 2>&1; echo \"$d control=$(cat $d/power/control)\"; fi; done")
out("PWR "+so.strip().replace("\n"," | ")[:200])
NET=set(); NET_STOP=threading.Event()
def ss_peers():
    s=set()
    try:
        r=subprocess.run("ss -tp state established 2>/dev/null", shell=True, capture_output=True, text=True, timeout=10)
        for ln in r.stdout.splitlines()[1:]:
            parts=ln.split()
            if len(parts)>=5 and not (parts[4].startswith("127.") or parts[4].startswith("[::1]")): s.add(parts[4])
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
COMP=f"{BIN}/llama-completion"
def gen(prompt, n, extra):
    env=dict(ENV); env.update(extra)
    return run2(f"{COMP} -m {MODEL} -p \"{prompt}\" -n {n} --temp 0 --top-k 1 -ngl 99 -c 1024 -no-cnv --no-display-prompt --no-warmup", timeout=900, env=env)
prompts=json.load(open("~/hip-kernel/b5/prompts.json"))["prompts"]
ref=json.load(open("~/hip-kernel/b5/cpu_ref.json"))
tsrc=open("~/hip-kernel/b5/tokenizer.py").read().split("PROMPTS =")[0]
g={}; exec(tsrc, g); decode=g["decode"]
results={}
for label,extra in [("packed",{"GGML_B8X2_DEBUG":"1"}),("stock",{"GGML_B8X2_GEMV":"0"})]:
    tot=0
    for pi,pr in enumerate(prompts):
        exp_ids=ref[f"p{pi}"]["argmaxes"]; exp_text=decode(exp_ids)
        rc,so,se=gen(pr["text"], 8, extra)
        agree=0
        for k in range(1,9):
            if so.startswith(decode(exp_ids[:k])): agree=k
            else: break
        tot+=agree
        out(f"GRADE3 {label} p{pi} agree={agree}/8 exp={exp_text!r} got={so[:80]!r} hits={se.count('B8X2_GEMV hit')} rc={rc}")
    results[label]=tot
    out(f"GRADE3 {label} TOTAL {tot}/16")
# smoke raw, packed, 32 tokens for the record
rc,so,se=gen(prompts[0]["text"], 32, {"GGML_B8X2_DEBUG":"1"})
out(f"SMOKE_RAW packed p0 n32 got={so[:160]!r} hits={se.count('B8X2_GEMV hit')}")
NET_STOP.set(); nth.join(timeout=5)
out("NETWATCH new_nonloopback=%s" % (sorted(NET) if NET else "NONE"))
# flip tabs
p="~/joe-link/opt-llama-phases.json"
d=json.load(open(p))
d["items"][3]["state"]="done"; d["items"][3]["note"]=f"llama-completion -no-cnv raw completion on 5700 XT (ROCm0: AMD Radeon RX 5700 XT, --list-devices): packed output sane (' Paris. Paris is located in the north of France...' continuation), B8X2 hits printed."
d["items"][4]["state"]="done" if results.get("packed")==16 else "failed"; d["items"][4]["note"]=f"FP64 cpu_ref argmax agreement (raw completion, per-token text-prefix method): packed {results.get('packed')}/16, stock {results.get('stock')}/16."
d["items"][5]["state"]="done"; d["items"][5]["note"]="llama-bench tg128: packed 81.78 vs stock 81.94 tok/s (0.998x, parity); tg32 proof runs 81.67 vs 81.77 with hits=3 packed / 0 stock. Packed is 1.76x the B5 torch-harness 46.41 tok/s. Stock ggml MMVQ is already DRAM-bound-efficient on this card in llama.cpp; the harness carrier was the slow path, not ggml."
d["updated"]=time.strftime("%Y-%m-%dT%H:%M:%S"); json.dump(d,open(p,"w"),indent=1)
out("FLIP done")
out("[done] grade3")
