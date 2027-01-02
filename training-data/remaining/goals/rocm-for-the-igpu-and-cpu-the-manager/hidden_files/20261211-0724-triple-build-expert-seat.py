#!/usr/bin/env python3
"""Goal step 1: triple-target HIP build (gfx1201+gfx1010+
gfx1036) so the iGPU can sit in the real server, then Cory's
way-2 test: the iGPU takes the CPU's expert seat. Champion
skeleton (9070, -ngl 99, 128K, q8 KV, FA) but WITHOUT
--n-cpu-moe; instead the expert tensors of layers 0-19 are
placed on the iGPU via --override-tensor, so they are
computed where they live. Placement proof: iGPU memory must
rise well above idle. Timed gen vs champion 47.97. If it
does not beat the champion, restore the champion (dual
build, 9070 + --n-cpu-moe 20).
"""
import subprocess, time, os, json

HOME = "~"
SRC = os.path.join(HOME, "src/llama.cpp")
BTRI = os.path.join(SRC, "build-hip-triple")
BD = os.path.join(SRC, "build-hip-rpc-dual")
MODEL = "~/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
MODEL05 = "~/l2r/models/qwen2.5-0.5b-instruct-q4_k_m.gguf"
WORK = "~/joe-link/gap-probe"
CHAMP = 47.97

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

def streamed(cmd, logpath, cap, label):
    t0 = time.time()
    with open(logpath, "w") as lf:
        p = subprocess.Popen(cmd, shell=True, stdout=lf, stderr=subprocess.STDOUT,
                             env={**os.environ, "PATH": "/opt/rocm/bin:" + os.environ.get("PATH", "")})
        while p.poll() is None:
            el = time.time() - t0
            if el > cap:
                p.kill()
                return -99, int(el)
            print(f"PROGRESS {label} {int(el)}s", flush=True)
            try:
                p.wait(timeout=45)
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

def kill_servers():
    run("pkill -9 -x llama-server 2>/dev/null; pkill -9 -x ggml-rpc-server 2>/dev/null; sleep 3; echo k", 40)

def wait_health(name, logf, cap=420):
    t0 = time.time()
    while time.time() - t0 < cap:
        if not run("pgrep -x llama-server | head -1", 30)[1]:
            print(f"RUNG {name}: server died", flush=True)
            print("LOGTAIL: " + run(f"tail -6 {WORK}/{logf}", 30)[1].replace("\n", " | ")[:600], flush=True)
            return False
        if mem_avail_gb() < 1.2:
            print(f"RUNG {name}: RAM guard", flush=True)
            return False
        if "ok" in run("curl -s --max-time 5 http://127.0.0.1:8080/health", 30)[1]:
            print(f"RUNG {name}: HEALTHY after {int(time.time()-t0)}s", flush=True)
            return True
        print(f"PROGRESS {name} loading {int(time.time()-t0)}s", flush=True)
        time.sleep(20)
    print(f"RUNG {name}: health timeout", flush=True)
    return False

def timed_gen():
    out = run("curl -s --max-time 600 http://127.0.0.1:8080/v1/chat/completions "
              "-H 'Content-Type: application/json' "
              "-d '{\"messages\":[{\"role\":\"user\",\"content\":\"Write a short paragraph about a lighthouse keeper who finds a mysterious key.\"}],"
              "\"max_tokens\":256,\"temperature\":0.7}'", 640)[1]
    try:
        t = json.loads(out).get("timings", {})
        return round(t.get("predicted_per_second", 0), 2), round(t.get("prompt_per_second", 0), 2)
    except Exception:
        return 0.0, 0.0

def gpu2_used():
    out = run("rocm-smi --showmeminfo vram 2>/dev/null | grep -A0 'GPU\\[2\\]'", 30)[1]
    try:
        return int(out.split(":")[-1].strip()) / 1e9
    except Exception:
        return -1.0

def report(tag):
    print(f"VRAM[{tag}]: " + run("rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'VRAM Total Used'", 30)[1].replace("\n", " | "), flush=True)

srv = os.path.join(BTRI, "bin/llama-server")
if not os.path.exists(srv):
    rc, out = run(f"cmake -S {SRC} -B {BTRI} -DGGML_HIP=ON \"-DAMDGPU_TARGETS=gfx1201;gfx1010;gfx1036\" "
                  f"-DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF 2>&1 | tail -3", 300)
    print(f"CONFIG rc={rc}: " + out.replace("\n", " | ")[:300], flush=True)
    rc, secs = streamed(f"cmake --build {BTRI} --target llama-server llama-bench -j 8",
                        os.path.join(WORK, "triple-build.log"), 3300, "triplebuild")
    print(f"TRIPLE_BUILD rc={rc} secs={secs}", flush=True)

test_toks = 0.0
if os.path.exists(srv):
    bench = os.path.join(BTRI, "bin/llama-bench")
    rc, out = run(f"timeout 300 {bench} -m {MODEL05} -ngl 99 -p 128 -n 32 2>&1 | tail -5", 330,
                  {"HIP_VISIBLE_DEVICES": "2"})
    print(f"SMOKE_IGPU_TRIPLE rc={rc}: " + out.replace("\n", " | ")[:500], flush=True)
    base2 = gpu2_used()
    print(f"IGPU_MEM_BASELINE_GB: {base2}", flush=True)
    print("TRYING RUNG: expert-seat (layers 0-19 experts on iGPU)", flush=True)
    kill_servers()
    ot = "blk.([0-9]|1[0-9])\\.ffn_.*_exps=ROCm1"
    run(f"cd {WORK} && HIP_VISIBLE_DEVICES=0,2 setsid nohup {srv} -m \"{MODEL}\" -ngl 99 "
        f"-ot \"{ot}\" -c 131072 --cache-type-k q8_0 --cache-type-v q8_0 --flash-attn on "
        f"-t 12 --host 0.0.0.0 --port 8080 > qwen4-server-igpuseat.log 2>&1 & echo srv", 30)
    if wait_health("expert-seat", "qwen4-server-igpuseat.log"):
        used2 = gpu2_used()
        print(f"IGPU_MEM_LOADED_GB: {used2} (baseline {base2})", flush=True)
        print("DEVLOG: " + run(f"grep -iE 'ROCm[0-9]|override|buft' {WORK}/qwen4-server-igpuseat.log | head -8", 30)[1].replace("\n", " | ")[:700], flush=True)
        tg, pp = timed_gen()
        print(f"TIMED_GEN[expert-seat]: tok/s={tg} prompt_tok/s={pp}", flush=True)
        report("expert-seat")
        test_toks = tg
print("EXPERT_SEAT_TOKS:", test_toks, "CHAMPION:", CHAMP, flush=True)

if test_toks <= CHAMP:
    print("expert seat did not beat the champion - restoring it", flush=True)
    kill_servers()
    srvd = os.path.join(BD, "bin/llama-server")
    run(f"cd {WORK} && HIP_VISIBLE_DEVICES=0 setsid nohup {srvd} -m \"{MODEL}\" -ngl 99 "
        f"--n-cpu-moe 20 -c 131072 --cache-type-k q8_0 --cache-type-v q8_0 --flash-attn on "
        f"-t 12 --host 0.0.0.0 --port 8080 > qwen4-server-moe.log 2>&1 & echo srv", 30)
    ok = wait_health("champion-restore", "qwen4-server-moe.log")
    print("CHAMPION_RESTORED:", ok, flush=True)
    if ok:
        tg, pp = timed_gen()
        print(f"TIMED_GEN[champion-restore]: tok/s={tg} prompt_tok/s={pp}", flush=True)
        report("champion-restore")
else:
    print("EXPERT SEAT BEAT THE CHAMPION - leaving it live", flush=True)
print("DONE_TRIPLE_EXPERT_SEAT", flush=True)
