#!/usr/bin/env python3
import json, os, subprocess, time
os.nice(10); os.environ.setdefault("OMP_NUM_THREADS","8")
def out(s=""): print(s, flush=True)
def run(cmd, timeout=120):
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout or "")+(r.stderr or "")
    except Exception as e: return -1, str(e)
# flips: read first
for ph in ["~/joe-link/opt-trunkmix-phases.json","~/joe-link/opt-plan-phases.json"]:
    out(f"=== PHASEFILE {ph}")
    try: out(open(ph).read())
    except Exception as e: out(f"MISSING {e}")
# flip plan item3 running, trunkmix item0 running (preserve others)
try:
    p="~/joe-link/opt-plan-phases.json"; d=json.load(open(p))
    d["items"][3]["state"]="running"; d["items"][3]["note"]="Build 3 TRUNKMIX trial running Dec 14: same-session champion vs trunkmix on 9070 XT."
    d["updated"]=time.strftime("%Y-%m-%dT%H:%M:%S"); json.dump(d, open(p,"w"), indent=1); out("PLAN FLIP OK")
except Exception as e: out(f"PLAN FLIP FAIL {e}")
try:
    p="~/joe-link/opt-trunkmix-phases.json"; d=json.load(open(p))
    d["items"][0]["state"]="running"; d["items"][0]["note"]="Artifact check + harness recon running."
    d["updated"]=time.strftime("%Y-%m-%dT%H:%M:%S"); json.dump(d, open(p,"w"), indent=1); out("TRUNKMIX FLIP OK")
except Exception as e: out(f"TRUNK FLIP FAIL {e}")

os.system("pkill -9 -f llama-bench; pkill -9 -f llama-cli; pkill -9 -f llama-server; pkill -9 -f llama-perplexity; sleep 2")
out("=== GPU")
rc,o=run("rocm-smi --showproductname; rocm-smi --showmeminfo vram | head -40"); out(o[:3000])
out("=== ARTIFACTS")
for f in ["/mnt/nvme-stage/auth-work/phase2/qwen4-q8_0-trunkmix.gguf",
          "/mnt/nvme-stage/auth-work/phase2/qwen4-f16.gguf",
          "~/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
          "~/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf"]:
    try: out(f"{f} size={os.path.getsize(f)}")
    except Exception as e: out(f"{f} MISSING {e}")
rc,o=run("ls -la /mnt/nvme-stage/auth-work/phase2/; ls -la /mnt/nvme-stage/auth-work/phase2/results/ | head -60; df -h /mnt/nvme-stage"); out(o[:5000])
out("=== RESULTS BASELINE JSON keys")
for cfg in ["C1"]:
    for cand in ["baseline","trunkmix"]:
        p=f"/mnt/nvme-stage/auth-work/phase2/results/{cfg}__{cand}.json"
        try:
            d=json.load(open(p)); out(f"{p} keys={list(d.keys())} ppl={d.get('ppl')} pp={d.get('pp_tps')} tg={d.get('tg_tps')} ngens={len(d.get('generations',[]))} gen0={str(d.get('generations',[''])[0])[:120]!r}")
        except Exception as e: out(f"{p} {e}")
out("=== LAUNCH SCRIPT SEARCH")
rc,o=run("grep -R -l --include='*.sh' --include='*.py' --include='*.json' --include='*.txt' --include='*.md' -e 'n-cpu-moe' -e 'Qwen4-35B' ~/joe-link ~/*.sh ~/scripts 2>/dev/null | head -40; echo ---; ls -la ~/joe-link/ | head -80; echo ---; ls ~/src/llama.cpp/build-hip-mgr/bin/"); out(o[:6000])
rc,o=run("grep -R -n -e '131072' -e 'cache-type' ~/joe-link/*.py ~/joe-link/*.json 2>/dev/null | head -60"); out("CTX/KV SEARCH: "+o[:3000])
out("=== BENCH HELP")
rc,o=run("~/src/llama.cpp/build-hip-mgr/bin/llama-bench --help 2>&1 | head -120"); out(o[:6000])
out("=== CLI HELP KV/CTX")
rc,o=run("~/src/llama.cpp/build-hip-mgr/bin/llama-cli --help 2>&1 | grep -i -A1 -e 'cache-type' -e 'ctx-size' | head -60"); out(o[:3000])
out("JOB01 DONE")
