#!/usr/bin/env python3
"""Cory's idea: put ONE layer on the iGPU. It shares system
RAM, so its memory is already local. Test on the Vulkan build
(the HIP build has no gfx1036 target): devices = 9070 XT +
iGPU only (5700 left out, so the iGPU is the only new
variable), -ngl 99 --n-cpu-moe 20 like the champion, tensor
split 39,1 so the iGPU carries ~1 layer of the GPU-resident
tensors, 128K ctx, q8 KV. Device indices are parsed from
vulkaninfo so the split lands on the right physical cards.
Champion to beat: 46.11/47.97 (HIP, 9070 alone). If the test
does not beat it, restore the champion.
"""
import subprocess, time, os, json, re

HOME = "~"
SRC = os.path.join(HOME, "src/llama.cpp")
BVK = os.path.join(SRC, "build-vulkan")
BHIP = os.path.join(SRC, "build-hip-rpc-dual")
MODEL = "~/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
WORK = "~/joe-link/gap-probe"
CHAMP = 46.11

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

def mem_avail_gb():
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1048576.0
    except Exception:
        pass
    return 99.0

def kill_all():
    run("pkill -9 -x llama-server 2>/dev/null; pkill -9 -x ggml-rpc-server 2>/dev/null; sleep 3; echo killed", 40)

def wait_health(name, logf, cap=420):
    t0 = time.time()
    while time.time() - t0 < cap:
        if not run("pgrep -x llama-server | head -1", 30)[1]:
            print(f"RUNG {name}: llama-server died during load", flush=True)
            print("LOGTAIL: " + run(f"tail -5 {WORK}/{logf}", 30)[1].replace("\n", " | ")[:500], flush=True)
            return False
        if mem_avail_gb() < 1.2:
            print(f"RUNG {name}: RAM guard", flush=True)
            return False
        rc, out = run("curl -s --max-time 5 http://127.0.0.1:8080/health", 30)
        if "ok" in out:
            print(f"RUNG {name}: HEALTHY after {int(time.time()-t0)}s", flush=True)
            return True
        print(f"PROGRESS {name} loading {int(time.time()-t0)}s", flush=True)
        time.sleep(20)
    print(f"RUNG {name}: health timeout", flush=True)
    return False

def timed_gen_toks():
    out = run("curl -s --max-time 600 http://127.0.0.1:8080/v1/chat/completions "
              "-H 'Content-Type: application/json' "
              "-d '{\"messages\":[{\"role\":\"user\",\"content\":\"Write a short paragraph about a lighthouse keeper who finds a mysterious key.\"}],"
              "\"max_tokens\":256,\"temperature\":0.7}'", 640)[1]
    try:
        d = json.loads(out)
        t = d.get("timings", {})
        return round(t.get("predicted_per_second", 0), 2), round(t.get("prompt_per_second", 0), 2)
    except Exception:
        return 0.0, 0.0

def report(tag):
    print(f"VRAM[{tag}]: " + run("rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'VRAM Total Used'", 30)[1].replace("\n", " | "), flush=True)
    print(f"RAM[{tag}]: " + run("free -g | head -2", 30)[1].replace("\n", " | "), flush=True)

# --- which Vulkan index is which physical card?
rc, vki = run("vulkaninfo --summary 2>/dev/null | grep -E 'deviceName' | head -6", 60)
names = re.findall(r"deviceName\s*=\s*(.+)", vki)
print("VULKAN_DEVICES:", json.dumps(names), flush=True)
idx_9070 = next((i for i, n in enumerate(names) if "9070" in n), None)
idx_igpu = next((i for i, n in enumerate(names) if "RX" not in n and "Radeon" in n), None)
print("IDX: 9070=%s igpu=%s" % (idx_9070, idx_igpu), flush=True)

srv_vk = os.path.join(BVK, "bin/llama-server")
if not os.path.exists(srv_vk):
    print("building llama-server in build-vulkan...", flush=True)
    rc, secs = streamed(f"cmake --build {BVK} --target llama-server -j 8",
                        os.path.join(WORK, "llama-server-vk-build.log"), 3000, "vkbuild")
    print(f"VK_BUILD_RC={rc} secs={secs}", flush=True)

test_toks = 0.0
if idx_9070 is not None and idx_igpu is not None and os.path.exists(srv_vk):
    devs = f"Vulkan{idx_9070},Vulkan{idx_igpu}"
    for name, fa in [("A-igpu1layer-fa", " --flash-attn on"), ("B-igpu1layer-nofa", "")]:
        print("TRYING RUNG:", name, "devices:", devs, flush=True)
        kill_all()
        run(f"cd {WORK} && setsid nohup {srv_vk} -m \"{MODEL}\" -ngl 99 --tensor-split 39,1 "
            f"--device {devs} --n-cpu-moe 20 -c 131072 --cache-type-k q8_0 --cache-type-v q8_0{fa} "
            f"-t 12 --host 0.0.0.0 --port 8080 > qwen4-server-igpu.log 2>&1 & echo srv", 30)
        if wait_health(name, "qwen4-server-igpu.log"):
            tg, pp = timed_gen_toks()
            print(f"TIMED_GEN[{name}]: tok/s={tg} prompt_tok/s={pp}", flush=True)
            report(name)
            print("DEVLOG: " + run(f"grep -iE 'Vulkan[0-9]|device|buffer size' {WORK}/qwen4-server-igpu.log | head -8", 30)[1].replace("\n", " | ")[:700], flush=True)
            test_toks = tg
            break
print("IGPU_TEST_TOKS:", test_toks, "CHAMPION:", CHAMP, flush=True)

if test_toks <= CHAMP:
    print("iGPU test did not beat the champion - restoring it", flush=True)
    kill_all()
    srv_hip = os.path.join(BHIP, "bin/llama-server")
    run(f"cd {WORK} && HIP_VISIBLE_DEVICES=0 setsid nohup {srv_hip} -m \"{MODEL}\" -ngl 99 "
        f"--n-cpu-moe 20 -c 131072 --cache-type-k q8_0 --cache-type-v q8_0 --flash-attn on "
        f"-t 12 --host 0.0.0.0 --port 8080 > qwen4-server-moe.log 2>&1 & echo srv", 30)
    ok = wait_health("champion-restore", "qwen4-server-moe.log")
    print("CHAMPION_RESTORED:", ok, flush=True)
    if ok:
        tg, pp = timed_gen_toks()
        print(f"TIMED_GEN[champion-restore]: tok/s={tg} prompt_tok/s={pp}", flush=True)
        report("champion-restore")
else:
    print("IGPU TEST BEAT THE CHAMPION - leaving it live", flush=True)
print("DONE_IGPU_TEST", flush=True)
