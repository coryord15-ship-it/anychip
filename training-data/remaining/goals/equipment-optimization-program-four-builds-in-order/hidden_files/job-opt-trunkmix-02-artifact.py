#!/usr/bin/env python3
import json, os, subprocess
os.nice(10)
def out(s=""): print(s, flush=True)
for ph in ["~/joe-link/opt-trunkmix-phases.json","~/joe-link/opt-plan-phases.json"]:
    d=json.load(open(ph)); out(f"PHASE {ph}")
    for i,it in enumerate(d["items"]): out(f" {i}: {it.get('state')} :: {it.get('name')}")
for f in ["/mnt/nvme-stage/auth-work/phase2/qwen4-q8_0-trunkmix.gguf",
          "/mnt/nvme-stage/auth-work/phase2/qwen4-f16.gguf",
          "~/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
          "~/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf"]:
    try: out(f"SIZE {os.path.getsize(f)} {f}")
    except Exception as e: out(f"MISSING {f} {e}")
r=subprocess.run("grep -R -l -e 'n-cpu-moe' ~/joe-link/*.py 2>/dev/null | head; ls ~/*.sh 2>/dev/null; find ~ -maxdepth 2 -iname '*qtip*' -o -maxdepth 2 -iname '*q-tip*' -o -maxdepth 2 -iname '*launch*' 2>/dev/null | head -20; ls ~/.lmstudio/ 2>/dev/null", shell=True, capture_output=True, text=True)
out("SEARCH: "+r.stdout[:2000])
d=json.load(open("/mnt/nvme-stage/auth-work/phase2/results/C1__baseline.json"))
out(f"C1 baseline gens={len(d['generations'])} ppl={d['ppl']}")
for i,g in enumerate(d['generations']): out(f" GEN{i}: {g[:100]!r}")
out("JOB02 DONE")
