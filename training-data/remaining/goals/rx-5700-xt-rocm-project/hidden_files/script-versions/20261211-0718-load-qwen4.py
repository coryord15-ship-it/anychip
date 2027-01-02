#!/usr/bin/env python3
"""Just load Qwen4-35B and leave it serving, the Q3/Q5 way:
ggml-rpc-server on the 5700 XT (Vulkan1), llama-server local on
the 9070 XT connected over RPC, -ngl 20 --tensor-split 3,2, the
remaining layers in system RAM. Both daemons are started
detached (setsid) so they stay up after this job exits. The job
waits for the server's health endpoint and reports where the
model is sitting (both cards' VRAM + system RAM).
"""
import subprocess, json, time, os

HOME = "~"
SRC = os.path.join(HOME, "src/llama.cpp")
BLD = os.path.join(SRC, "build-vulkan-rpc")
MODEL = "~/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
WORK = "~/joe-link/gap-probe"

def run(cmd, timeout=120):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout + p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"

def streamed(cmd, logpath, cap, label):
    t0 = time.time()
    with open(logpath, "w") as lf:
        p = subprocess.Popen(cmd, shell=True, stdout=lf, stderr=subprocess.STDOUT)
        while p.poll() is None:
            el = time.time() - t0
            if el > cap:
                p.kill()
                return -99, int(el)
            print(f"PROGRESS {label} {int(el)}s", flush=True)
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                pass
    return p.returncode, int(time.time() - t0)

run("pkill -9 -x ggml-rpc-server 2>/dev/null; pkill -9 -x llama-server 2>/dev/null; "
    "pkill -9 -x llama-cli 2>/dev/null; pkill -f llama-bench 2>/dev/null; sleep 2; echo strays-cleared", 30)
print("VRAM_START: " + run("rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'VRAM Total Used'", 30)[1].replace("\n", " | "), flush=True)

srv_bin = os.path.join(BLD, "bin/llama-server")
if not os.path.exists(srv_bin):
    print("building llama-server in build-vulkan-rpc...", flush=True)
    rc, secs = streamed(f"cmake --build {BLD} --target llama-server -j 8",
                        os.path.join(WORK, "llama-server-build.log"), 2400, "build")
    print(f"BUILD_RC={rc} secs={secs}", flush=True)

rpc_bin = os.path.join(BLD, "bin/ggml-rpc-server")
print("BINS: rpc=%s server=%s" % (os.path.exists(rpc_bin), os.path.exists(srv_bin)), flush=True)
if os.path.exists(rpc_bin) and os.path.exists(srv_bin) and os.path.exists(MODEL):
    run(f"cd {WORK} && setsid nohup {rpc_bin} -H 127.0.0.1 -p 50052 --device Vulkan1 > qwen4-rpc.log 2>&1 & echo rpc-started", 30)
    time.sleep(8)
    print("RPC_ALIVE: " + run("pgrep -x ggml-rpc-server | head -2", 30)[1], flush=True)
    run(f"cd {WORK} && setsid nohup {srv_bin} -m \"{MODEL}\" -ngl 20 --tensor-split 3,2 "
        f"-c 4096 -t 12 --host 0.0.0.0 --port 8080 --rpc 127.0.0.1:50052 > qwen4-server.log 2>&1 & echo server-started", 30)
    ok = False
    t0 = time.time()
    while time.time() - t0 < 900:
        rc, out = run("curl -s --max-time 5 http://127.0.0.1:8080/health", 30)
        if "ok" in out:
            ok = True
            break
        print(f"PROGRESS loading {int(time.time()-t0)}s", flush=True)
        time.sleep(20)
    print("HEALTH_OK:", ok, flush=True)
    print("SERVER_LOG: " + run(f"grep -iE 'offload|rpc|error|listening|Vulkan' {WORK}/qwen4-server.log | head -12", 30)[1].replace("\n", " | ")[:900], flush=True)
    print("VRAM_LOADED: " + run("rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'VRAM Total Used'", 30)[1].replace("\n", " | "), flush=True)
    print("RAM: " + run("free -g | head -2", 30)[1].replace("\n", " | "), flush=True)
    print("MODELS: " + run("curl -s --max-time 5 http://127.0.0.1:8080/v1/models", 30)[1][:300], flush=True)
print("DONE_LOAD_QWEN4", flush=True)
