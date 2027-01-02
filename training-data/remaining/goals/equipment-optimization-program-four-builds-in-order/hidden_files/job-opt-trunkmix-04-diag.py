#!/usr/bin/env python3
import json, os, subprocess
os.nice(10)
def out(s=""): print(s, flush=True)
LLAMA="~/src/llama.cpp/build-hip-mgr/bin"
TRUNK="/mnt/nvme-stage/auth-work/phase2/qwen4-q8_0-trunkmix.gguf"
STOCK="~/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
ENV=dict(os.environ); ENV.update({"HIP_VISIBLE_DEVICES":"0","TENSILE_AUTO_GSU_ALGO":"1","LD_LIBRARY_PATH":LLAMA+":"+os.environ.get("LD_LIBRARY_PATH","")})
os.system("pkill -9 -f llama-cli; pkill -9 -f llama-bench; sleep 2")
def run(cmd,timeout=600):
    r=subprocess.run(cmd,shell=True,env=ENV,capture_output=True,text=True,timeout=timeout)
    return r.returncode,(r.stdout or "")+(r.stderr or "")
rc,o=run(f"{LLAMA}/llama-cli -m {TRUNK} -ngl 99 --n-cpu-moe 20 -c 131072 -ctk q8_0 -ctv q8_0 -t 8 -p 'Hello' -n 8 --temp 0 --seed 1234 --no-warmup")
out(f"TRUNK moe20 rc={rc} TAIL: "+o[-1800:].replace("\n"," | "))
rc,o=run(f"{LLAMA}/llama-cli -m {STOCK} -ngl 99 --n-cpu-moe 20 -c 131072 -ctk q8_0 -ctv q8_0 -t 8 -p 'The city of Paris is the capital of France. The city of Berlin is the capital of' -n 32 --temp 0 --seed 1234 --no-warmup")
out(f"STOCK timing lines: "+ " | ".join([l for l in o.splitlines() if 'eval time' in l or 'tokens per second' in l or 'llama_perf' in l][:8]))
out("JOB04 DONE")
