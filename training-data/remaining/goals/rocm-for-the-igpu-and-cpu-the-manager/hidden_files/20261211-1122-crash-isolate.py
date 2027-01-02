#!/usr/bin/env python3
"""Isolate the gpt-oss abort. Three probes:
(1) raw tail of the canary log, Tensile spam removed - the
    real crash text should be there;
(2) stock gfx1201 build benches gpt-oss on the 9070 - if it
    dies too, the model/build combo is broken generally, not
    an iGPU problem;
(3) patched build + flag ON benches the dense 0.5B on the
    iGPU - proves the patched binary itself is sound."""
import subprocess, time, os

WORK = "~/joe-link/gap-probe"
MGR = "~/src/llama.cpp/build-hip-mgr/bin/llama-bench"
STOCK = "~/src/llama.cpp/build-hip1201/bin/llama-bench"
MODEL = "~/.lmstudio/models/lmstudio-community/gpt-oss-20b-GGUF/gpt-oss-20b-MXFP4.gguf"

def run(cmd, timeout=120, extra_env=None):
    env = dict(os.environ)
    env["PATH"] = "/opt/rocm/bin:" + env.get("PATH", "")
    if extra_env:
        env.update(extra_env)
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
        return p.returncode, (p.stdout + p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"

rc, out = run(f"grep -av TensileLibrary {WORK}/mgr-canary.log | tail -30", 30)
print("CANARY_RAW_TAIL:\n" + out[:2200], flush=True)

rc, out = run(f"timeout 300 {STOCK} -m {MODEL} -ngl 99 -p 32 -n 8 2>&1 | grep -av TensileLibrary | tail -8",
              330, {"HIP_VISIBLE_DEVICES": "0"})
print(f"STOCK_9070 rc={rc}: " + out.replace("\n", " | ")[:700], flush=True)

rc, small = run("find ~ -iname '*0.5b*.gguf' 2>/dev/null | head -3", 60)
print("SMALL_MODELS: " + small.replace("\n", " | "), flush=True)
if small:
    m0 = small.split("\n")[0].strip()
    rc, out = run(f"timeout 300 {MGR} -m {m0} -ngl 99 -p 32 -n 8 2>&1 | grep -av TensileLibrary | tail -6",
                  330, {"HIP_VISIBLE_DEVICES": "2", "GGML_MGR_IGPU": "1"})
    print(f"MGR_DENSE_IGPU rc={rc}: " + out.replace("\n", " | ")[:700], flush=True)
print("DONE_ISOLATE", flush=True)
