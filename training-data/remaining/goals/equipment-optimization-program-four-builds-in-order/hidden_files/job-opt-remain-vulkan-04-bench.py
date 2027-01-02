import subprocess, os, json, time, threading

OUT="~/vulkan-compare"; os.makedirs(OUT, exist_ok=True)
VK="~/src/llama.cpp/build-vulkan/bin"
HIP9070="~/src/llama.cpp/build-hip-mgr/bin"
HIP5700="~/src/llama.cpp/build-hip-gfx1010/bin"
M05="~/l2r/models/qwen2.5-0.5b-instruct-q4_k_m.gguf"
M3B="~/survey/a2/Qwen2.5-3B-Instruct-Q8_0.gguf"
RES={"vk05":{},"hip05":{},"vk3b":[],"hip3b":[],"asserts":{}}
def log(m): print(m, flush=True)
def run(cmd, env, timeout=1800):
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

log("=== preamble: 5700 power/control=on ===")
r,_=run("sudo sh -c 'echo on > /sys/bus/pci/devices/0000:07:00.0/power/control; echo on > /sys/bus/pci/devices/0000:07:00.1/power/control'; cat /sys/bus/pci/devices/0000:07:00.0/power/control /sys/bus/pci/devices/0000:07:00.1/power/control; pgrep -af 'llama-' | grep -v pgrep; echo PGREP_DONE", {})
log(r.stdout.strip()[:400])

def bench(tag, binpath, model, p, n, env, expect_name, reps=2):
    outf=f"{OUT}/bench-{tag}.jsonl"; errf=f"{OUT}/bench-{tag}.err"
    cmd=f"{binpath}/llama-bench -m {model} -ngl 99 -p {p} -n {n} -r {reps} -o jsonl > {outf} 2> {errf}"
    r,wall=run(cmd, env)
    err=open(errf).read() if os.path.exists(errf) else ""
    ok = expect_name in err
    RES["asserts"][tag]=ok
    pp=tg=None
    try:
        for line in open(outf):
            d=json.loads(line)
            if d.get("n_gen",0)>0: tg=d["avg_ts"]
            if d.get("n_prompt",0)>0: pp=d["avg_ts"]
    except Exception as e: log(f"parse err {tag}: {e}")
    log(f"BENCH {tag} rc={r.returncode} wall={wall:.0f}s name_assert={ok} pp={pp} tg={tg}" + ("" if ok else " ERRSNIP: "+err.replace("\n"," ")[:300]))
    return pp, tg

VKENV9070={"GGML_VK_VISIBLE_DEVICES":"0"}; VKENV5700={"GGML_VK_VISIBLE_DEVICES":"1"}
HIPENV9070={"HIP_VISIBLE_DEVICES":"0","TENSILE_AUTO_GSU_ALGO":"1"}
HIPENV5700={"HIP_VISIBLE_DEVICES":"1","TENSILE_AUTO_GSU_ALGO":"1"}

log("=== 0.5B interleaved: 3 rounds x (VK,HIP) per card ===")
for card, vkenv, hipenv, hipbin, name in [
    ("9070", VKENV9070, HIPENV9070, HIP9070, "RX 9070 XT"),
    ("5700", VKENV5700, HIPENV5700, HIP5700, "RX 5700 XT")]:
    RES["vk05"][card]=[]; RES["hip05"][card]=[]
    for rnd in range(3):
        pp,tg=bench(f"05-{card}-vk-r{rnd}", VK, M05, 128, 32, vkenv, name)
        RES["vk05"][card].append([pp,tg])
        pp,tg=bench(f"05-{card}-hip-r{rnd}", hipbin, M05, 128, 32, hipenv, name)
        RES["hip05"][card].append([pp,tg])

log("=== 3B Q8_0 tg128 on 9070 only, interleaved ===")
for rnd in range(3):
    _,tg=bench(f"3b-9070-vk-r{rnd}", VK, M3B, 0, 128, VKENV9070, "RX 9070 XT")
    RES["vk3b"].append(tg)
    _,tg=bench(f"3b-9070-hip-r{rnd}", HIP9070, M3B, 0, 128, HIPENV9070, "RX 9070 XT")
    RES["hip3b"].append(tg)

STOP=True; time.sleep(2)
nonloop=sorted(a for a in NET if not (a.startswith("127.") or a.startswith("[::1]") or a=="::1"))
RES["network"]={"established": sorted(NET), "nonloopback": nonloop}
r,_=run("pgrep -af 'llama-' | grep -v pgrep; echo POST_DONE", {})
RES["post_procs"]=r.stdout.strip()[:200]
open(f"{OUT}/results.json","w").write(json.dumps(RES, indent=1))
log("RESULTS_JSON "+json.dumps(RES))
log("[done] vulkan-bench")
print("HOLD", flush=True); time.sleep(20)
