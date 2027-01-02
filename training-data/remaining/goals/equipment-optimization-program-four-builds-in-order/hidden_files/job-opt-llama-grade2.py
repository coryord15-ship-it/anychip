#!/usr/bin/env python3
import os, subprocess, time, json, re, statistics, threading
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def run2(cmd, timeout=900, env=None):
    e=dict(os.environ)
    if env: e.update(env)
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        return r.returncode, r.stdout or "", r.stderr or ""
    except Exception as ex:
        return -9, "", f"TIMEOUT {ex}"
hb("grade2 start")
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
rc,so,se=run2(f"cd ~/src/llama.cpp && cmake --build build-hip-b8x2 -j8 --target llama-completion 2>&1 | tail -3; ls bin/llama-completion", timeout=1200)
out("COMPLETION_BUILD rc=%d %s" % (rc, (so+se).strip().replace("\n"," | ")[-300:]))
COMP=f"{BIN}/llama-completion"
rc,so,se=run2(f"{COMP} --list-devices 2>&1", timeout=300, env=ENV)
out("DEVICES "+(so+se).replace("\n"," | ")[:400])
def gen(prompt, n, extra):
    env=dict(ENV); env.update(extra)
    rc,so,se=run2(f"{COMP} -m {MODEL} -p \"{prompt}\" -n {n} --temp 0 --top-k 1 -ngl 99 -c 1024 --no-display-prompt --no-warmup", timeout=900, env=env)
    perf=re.search(r"eval time =.*?(\d+\.\d+) tokens per second", se)
    return rc, so, se, (float(perf.group(1)) if perf else None)

prompts=json.load(open("~/hip-kernel/b5/prompts.json"))["prompts"]
ref=json.load(open("~/hip-kernel/b5/cpu_ref.json"))
tsrc=open("~/hip-kernel/b5/tokenizer.py").read().split("PROMPTS =")[0]
g={}; exec(tsrc, g); decode=g["decode"]
for label,extra in [("packed",{"GGML_B8X2_DEBUG":"1"}),("stock",{"GGML_B8X2_GEMV":"0"})]:
    tot=0
    for pi,pr in enumerate(prompts):
        exp_ids=ref[f"p{pi}"]["argmaxes"]; exp_text=decode(exp_ids)
        rc,so,se,tps=gen(pr["text"], 8, extra)
        agree=0
        for k in range(1,9):
            if so.startswith(decode(exp_ids[:k])): agree=k
            else: break
        tot+=agree
        out(f"GRADE2 {label} p{pi} agree={agree}/8 exp={exp_text!r} got={so[:70]!r} hits={se.count('B8X2_GEMV hit')}")
    out(f"GRADE2 {label} TOTAL {tot}/16")
hb("bench dispatch proof")
for label,extra in [("packed",{"GGML_B8X2_DEBUG":"1"}),("stock",{"GGML_B8X2_GEMV":"0","GGML_B8X2_DEBUG":"1"})]:
    env=dict(ENV); env.update(extra)
    rc,so,se=run2(f"{BIN}/llama-bench -m {MODEL} -p 64 -n 32 -ngl 99 -r 1", timeout=900, env=env)
    tg=re.findall(r"tg32[^|]*\|\s*([\d.]+)", so+se)
    out(f"BENCHPROOF {label} hits_printed={se.count('B8X2_GEMV hit')} tg32={tg}")
hb("cli speed A/B (llama-completion, p1, n=128)")
sp={"packed":[],"stock":[]}
for rnd in range(3):
    for label,extra in [("packed",{}),("stock",{"GGML_B8X2_GEMV":"0"})]:
        rc,so,se,tps=gen(prompts[1]["text"], 128, extra)
        out(f"CLISPEED {label} r{rnd} gen_tps={tps} out_head={so[:40]!r}")
        if tps: sp[label].append(tps)
for label in sp:
    if sp[label]: out(f"CLISPEED {label} median={statistics.median(sp[label]):.2f} runs={sp[label]}")
if sp["packed"] and sp["stock"]:
    out(f"CLISPEED_RATIO packed/stock={statistics.median(sp['packed'])/statistics.median(sp['stock']):.3f}x packed/harness46.41={statistics.median(sp['packed'])/46.41:.3f}x")
NET_STOP.set(); nth.join(timeout=5)
out("NETWATCH new_nonloopback=%s" % (sorted(NET) if NET else "NONE"))
out("[done] grade2")
