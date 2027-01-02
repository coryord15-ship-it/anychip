import subprocess, os, time, sys
def run(cmd, timeout=1800):
    env = dict(os.environ); env["PATH"] = "/opt/rocm/bin:" + env.get("PATH","")
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
        return p.returncode, (p.stdout+p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"
LLAMA = "~/src/llama.cpp"
BENCH = f"{LLAMA}/build-hip-rpc-dual/bin/llama-bench"
MODEL = "~/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
rc, st = run(f"stat -c %s '{MODEL}'")
print("MODEL_SHARD1_BYTES: " + st, flush=True)
for pat in ["llama-server", "ggml-rpc-server", "llama-bench", "llama-cli"]:
    run(f"pkill -f '[{pat[0]}]{pat[1:]}'")
time.sleep(3)
_, ps = run("pgrep -a -f '[l]lama|[g]gml-rpc' | head -2")
print("PROCS_BEFORE: " + (ps if ps else "(none)"), flush=True)
rc, helpout = run(f"{BENCH} --help 2>&1 | grep -iE 'cpu-moe|n-cpu' | head -3")
print("FLAG_CHECK: " + (helpout if helpout else "NO cpu-moe flag found"), flush=True)
def arm(ncmoe, tag):
    cmd = (f"cd {LLAMA} && HIP_VISIBLE_DEVICES=0 {BENCH} -m '{MODEL}' "
           f"-ngl 99 --n-cpu-moe {ncmoe} -fa 1 -p 512,2048 -n 128 -r 2 2>&1 | "
           f"grep -av TensileLibrary | grep -aiE 'model|buffer|test|pp512|pp2048|tg128|error|fail' | head -22")
    t0 = time.time()
    rc, out = run(cmd, timeout=1500)
    print(f"ARM_{tag} ncmoe={ncmoe} rc={rc} wall={time.time()-t0:.0f}s:\n" + out[:1500], flush=True)
    _, v = run("rocm-smi --showmeminfo vram 2>/dev/null | grep -iE 'GPU\\[[0-9]\\].*Used' | head -4")
    print(f"VRAM_AFTER_{tag}: " + " / ".join(l.split(":")[-1].strip() for l in v.split("\n") if l), flush=True)
arm(20, "CHAMPION")
arm(40, "ALLCPU")
print("DONE_PREFILL_PROBE", flush=True)
