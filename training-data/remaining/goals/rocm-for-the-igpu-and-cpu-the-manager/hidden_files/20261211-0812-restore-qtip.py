#!/usr/bin/env python3
"""Restore Q-tip: the champion server went down during the
iGPU bench sequence. Check the GPU stack is sane, clear
leftovers, relaunch the champion (dual build, 9070 alone,
-ngl 99 --n-cpu-moe 20, 128K, q8 KV, FA on), verify health
and a timed generation."""
import subprocess, time, os, json

WORK = "~/joe-link/gap-probe"
BD = "~/src/llama.cpp/build-hip-rpc-dual"
MODEL = "~/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"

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

print("SMI: " + run("rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'VRAM Total Used'", 30)[1].replace("\n", " | "), flush=True)
run("pkill -9 -x llama-server 2>/dev/null; pkill -9 -x ggml-rpc-server 2>/dev/null; pkill -9 -f llama-bench 2>/dev/null; sleep 3; echo k", 40)
srv = os.path.join(BD, "bin/llama-server")
run(f"cd {WORK} && HIP_VISIBLE_DEVICES=0 setsid nohup {srv} -m \"{MODEL}\" -ngl 99 "
    f"--n-cpu-moe 20 -c 131072 --cache-type-k q8_0 --cache-type-v q8_0 --flash-attn on "
    f"-t 12 --host 0.0.0.0 --port 8080 > qwen4-server-moe.log 2>&1 & echo srv", 30)
t0 = time.time()
ok = False
while time.time() - t0 < 420:
    if "ok" in run("curl -s --max-time 5 http://127.0.0.1:8080/health", 30)[1]:
        ok = True
        print(f"HEALTHY after {int(time.time()-t0)}s", flush=True)
        break
    print(f"PROGRESS restore {int(time.time()-t0)}s", flush=True)
    time.sleep(20)
print("RESTORED:", ok, flush=True)
if ok:
    out = run("curl -s --max-time 600 http://127.0.0.1:8080/v1/chat/completions "
              "-H 'Content-Type: application/json' "
              "-d '{\"messages\":[{\"role\":\"user\",\"content\":\"Write a short paragraph about a lighthouse keeper who finds a mysterious key.\"}],"
              "\"max_tokens\":256,\"temperature\":0.7}'", 640)[1]
    try:
        t = json.loads(out).get("timings", {})
        print(f"TIMED_GEN: tok/s={round(t.get('predicted_per_second',0),2)}", flush=True)
    except Exception:
        print("TIMED_GEN: parse failed", flush=True)
print("DONE_RESTORE", flush=True)
