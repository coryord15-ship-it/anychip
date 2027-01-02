import subprocess, os, json, time, re

OUT="~/champion-profile"
BIN="~/src/llama.cpp/build-hip-mgr/bin"
MODEL="~/q1/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
ENV=dict(os.environ); ENV["HIP_VISIBLE_DEVICES"]="0"; ENV["TENSILE_AUTO_GSU_ALGO"]="1"; ENV["HF_HUB_OFFLINE"]="1"
def log(m): print(m, flush=True)
PROMPT="The valley lay quiet under a grey morning sky, and the dwarf hefted his axe, checked the edge with his thumb, and set off down the old road toward the mountain gate, whistling an old mining tune as he went."
cmd=f"{BIN}/llama-cli -m {MODEL} -ngl 99 -ncmoe 20 -c 131072 -ctk q8_0 -ctv q8_0 -p \"{PROMPT}\" -n 768 --temp 0 --seed 1234"
proc=subprocess.Popen(cmd, shell=True, stdout=open(f"{OUT}/cli5.out","w"), stderr=subprocess.STDOUT, env=ENV)
lid=None
for _ in range(240):
    r=subprocess.run("pgrep -f '^~/src/llama.cpp/build-hip-mgr/bin/llama-cli -m'", shell=True, capture_output=True, text=True)
    ids=[x for x in r.stdout.split() if x.strip()]
    if ids: lid=int(ids[0]); break
    if proc.poll() is not None: break
    time.sleep(0.25)
log(f"CLI5 lid={lid}")
CLK=100.0; prev={}; windows=[]; cur=0.0; tmark=time.time(); t0=tmark
def snap():
    tot=0.0
    try: tids=os.listdir(f"/proc/{lid}/task")
    except Exception: return 0.0
    for tid in tids:
        try:
            raw=open(f"/proc/{lid}/task/{tid}/stat").read()
            st=raw.rsplit(")",1)[1].split()
            ut=int(st[11])+int(st[12])
            if tid in prev: tot+=(ut-prev[tid])/CLK
            prev[tid]=ut
        except Exception: pass
    return tot
while proc.poll() is None and lid:
    time.sleep(0.2)
    cur+=snap()
    now=time.time()
    if now-tmark>=2.0:
        windows.append((round(now-t0,1), round(cur,2))); cur=0.0; tmark=now
proc.wait(); wall=time.time()-t0
out5=open(f"{OUT}/cli5.out").read()
gen5=re.findall(r"Generation:\s*([0-9.]+)\s*t/s", out5)
log(f"CLI5 rc={proc.returncode} wall={wall:.1f}s gen={gen5}")
log("WINDOWS_2s (t_end, cpu_thread_seconds_in_window): "+json.dumps(windows))
open(f"{OUT}/summary5.json","w").write(json.dumps({"cli5_gen":gen5,"cli5_wall":wall,"windows":windows}, indent=1))
log("[done] champion-cpuwin")
print("HOLD", flush=True); time.sleep(15)
