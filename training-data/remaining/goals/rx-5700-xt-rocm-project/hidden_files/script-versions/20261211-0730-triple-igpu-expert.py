#!/usr/bin/env python3
"""STEP 1 of the iGPU-manager goal (Cory-approved Dec 11):
Triple-target HIP llama-server build (gfx1201+gfx1010+gfx1036) so the
iGPU can sit in the real server, then test the expert-seat variant
against the 47.97 champion: layers 0-19 experts (the CPU's current
seat) routed to the iGPU via --override-tensor to an RPC server
running on gfx1036, layers stay on the 9070, same -c 131072, q8 KV,
FA on, same timed 256-token lighthouse test. Optional second rung
(direct layer-holding, tensor-split 39,1) only if the expert seat
completes quickly and cleanly. Champion restored on :8080 at the
end whatever happens, and re-verified.

LIVE-SERVER RULE: the preamble kills orphans (rpc, cli, bench) but
NOT the live llama-server on :8080. The build runs while it stays
live. Only for the test itself is it gracefully stopped (SIGTERM
by PID, planned swap, restore in finally) and the TEST server runs
on :8081; only the test instance is killed by PID afterwards.
Model ONLY from /mnt/win-c/... (NVMe) - never ~/q1/models/.
"""
import subprocess, time, os, json, re, signal

HOME = "~"
SRC = os.path.join(HOME, "src/llama.cpp")
BT = os.path.join(SRC, "build-hip-triple")
BD = os.path.join(SRC, "build-hip-rpc-dual")
MODEL = "~/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
WORK = "~/joe-link/gap-probe"
CHAMP = 47.97
RPC_PORT = 50053
TEST_PORT = 8081
T0 = time.time()

def run(cmd, timeout=120, env_extra=None):
    env = dict(os.environ)
    env["PATH"] = "/opt/rocm/bin:" + env.get("PATH", "")
    if env_extra:
        env.update(env_extra)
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

def vram_report(tag):
    rc, out = run("rocm-smi --showproductname 2>/dev/null | grep -E 'GPU|Card series' | head -8", 30)
    names = out.replace("\n", " | ")[:400]
    rc, out = run("rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'VRAM Total|GPU\\['", 30)
    mem = out.replace("\n", " | ")[:600]
    print(f"VRAM[{tag}]: {names} || {mem}", flush=True)

def wait_health(port, name, logf, cap=420, pid=None):
    t0 = time.time()
    while time.time() - t0 < cap:
        if pid is not None:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                print(f"RUNG {name}: server pid {pid} died during load", flush=True)
                print("LOGTAIL: " + run(f"tail -5 {WORK}/{logf}", 30)[1].replace("\n", " | ")[:500], flush=True)
                return False
        if mem_avail_gb() < 1.2:
            print(f"RUNG {name}: RAM guard tripped", flush=True)
            return False
        rc, out = run(f"curl -s --max-time 5 http://127.0.0.1:{port}/health", 30)
        if "ok" in out:
            print(f"RUNG {name}: HEALTHY after {int(time.time()-t0)}s", flush=True)
            return True
        print(f"PROGRESS {name} loading {int(time.time()-t0)}s", flush=True)
        time.sleep(20)
    print(f"RUNG {name}: health timeout", flush=True)
    return False

def timed_gen(port, tag):
    cmd = ("curl -s --max-time 600 http://127.0.0.1:%d/v1/chat/completions "
           "-H 'Content-Type: application/json' "
           "-d '{\"messages\":[{\"role\":\"user\",\"content\":\"Write a short paragraph about a lighthouse keeper who finds a mysterious key.\"}],"
           "\"max_tokens\":256,\"temperature\":0.7}'" % port)
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    n = 0
    while p.poll() is None:
        time.sleep(2)
        n += 1
        if n <= 5:
            vram_report(f"MIDGEN-{tag}-{n}")
    out = p.communicate()[0]
    try:
        d = json.loads(out)
        t = d.get("timings", {})
        tg = round(t.get("predicted_per_second", 0), 2)
        pp = round(t.get("prompt_per_second", 0), 2)
        pn = t.get("predicted_n", 0)
        print(f"TIMED_GEN[{tag}]: tok/s={tg} prompt_tok/s={pp} predicted_n={pn}", flush=True)
        return tg, pp
    except Exception:
        print(f"TIMED_GEN[{tag}]: PARSE FAIL: " + out[:300].replace("\n", " | "), flush=True)
        return 0.0, 0.0

def kill_pid(pid, sig=signal.SIGTERM, wait=30):
    try:
        os.kill(pid, sig)
    except Exception:
        return False
    t0 = time.time()
    while time.time() - t0 < wait:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(2)
    try:
        os.kill(pid, signal.SIGKILL)
    except Exception:
        pass
    return False

def start_rpc():
    rc, out = run(f"cd {WORK} && HIP_VISIBLE_DEVICES=2 nohup {BT}/bin/ggml-rpc-server "
                  f"-H 127.0.0.1 -p {RPC_PORT} > qwen4-rpc-igpu.log 2>&1 & echo $!", 30)
    try:
        pid = int(out.strip().split()[-1])
    except Exception:
        print("RPC: no pid captured: " + out[:200], flush=True)
        return None
    for _ in range(15):
        time.sleep(2)
        rc, o2 = run(f"curl -s --max-time 3 http://127.0.0.1:{RPC_PORT}/ 2>&1 | head -c 100; "
                     f"pgrep -x ggml-rpc-server | head -1", 30)
        if str(pid) in o2 or run("pgrep -x ggml-rpc-server | head -1", 30)[1]:
            print(f"RPC: up pid={pid}", flush=True)
            return pid
    print("RPC: did not come up", flush=True)
    return pid

def start_test_server(extra_args, logname):
    cmd = (f"cd {WORK} && HIP_VISIBLE_DEVICES=0 nohup {BT}/bin/llama-server -m \"{MODEL}\" "
           f"{extra_args} -t 12 --host 0.0.0.0 --port {TEST_PORT} > {logname} 2>&1 & echo $!")
    rc, out = run(cmd, 30)
    try:
        return int(out.strip().split()[-1])
    except Exception:
        print("SRV: no pid captured: " + out[:200], flush=True)
        return None

live_pid = None
live_stopped = False
test_pid = None
rpc_pid = None
expert_tg = 0.0
expert_pp = 0.0
layer_tg = 0.0
layer_pp = 0.0
override_ok = False

try:
    # ---- 1. preamble: kill orphans, spare the live server ----
    run("pkill -9 -x ggml-rpc-server 2>/dev/null; pkill -9 -x llama-cli 2>/dev/null; "
        "pkill -f llama-bench 2>/dev/null; sleep 2; echo orphans-cleared", 40)
    rc, out = run("pgrep -x llama-server", 30)
    pids = [l for l in out.splitlines() if l.strip()]
    print("LIVE_SERVER_PIDS: " + json.dumps(pids), flush=True)
    if len(pids) == 1:
        live_pid = int(pids[0])
        rc, out = run(f"ps -p {live_pid} -o args= 2>/dev/null", 30)
        print("LIVE_SERVER_CMD: " + out.replace("\n", " ")[:500], flush=True)
    rc, out = run("curl -s --max-time 5 http://127.0.0.1:8080/health", 30)
    print("LIVE_8080_HEALTH: " + out[:100], flush=True)
    vram_report("baseline-live-server-up")
    print(f"RAM_AVAIL_GB: {mem_avail_gb():.1f}", flush=True)

    # ---- 2. mirror the proven dual-build flags; check override-tensor ----
    rc, out = run(f"grep -E 'AMDGPU_TARGETS|GGML_RPC|GGML_HIP|CMAKE_BUILD_TYPE|LLAMA_CURL|GGML_CUDA' "
                  f"{BD}/CMakeCache.txt 2>/dev/null | head -12", 30)
    print("DUAL_CACHE_FLAGS: " + out.replace("\n", " | ")[:600], flush=True)
    rc, out = run(f"grep -rn 'override-tensor' {SRC}/common/ 2>/dev/null | head -3", 60)
    print("OVERRIDE_TENSOR_IN_SOURCE: " + ("YES " + out.replace("\n", " | ")[:300] if out else "NO"), flush=True)
    rc, out = run(f"grep -rn 'RPC%d' {SRC}/ggml/src/ggml-rpc/*.cpp {SRC}/ggml/src/ggml-rpc/*.h 2>/dev/null | head -3", 60)
    print("RPC_DEVNAME_SOURCE: " + out.replace("\n", " | ")[:300], flush=True)

    # ---- 3. triple-target build (live server keeps running) ----
    srv = os.path.join(BT, "bin/llama-server")
    rpc = os.path.join(BT, "bin/ggml-rpc-server")
    if os.path.exists(srv) and os.path.exists(rpc):
        print("TRIPLE_BUILD: binaries already exist, skipping build", flush=True)
    else:
        rc, out = run(f"cmake -S {SRC} -B {BT} -DGGML_HIP=ON -DAMDGPU_TARGETS='gfx1201;gfx1010;gfx1036' "
                      f"-DGGML_RPC=ON -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF 2>&1 | tail -3", 300)
        print(f"CONFIG_TRIPLE rc={rc}: " + out.replace("\n", " | ")[:300], flush=True)
        if rc == 0:
            rc, secs = streamed(f"cmake --build {BT} --target llama-server ggml-rpc-server -j 8",
                                os.path.join(WORK, "llama-triple-build.log"), 3000, "triple-build")
            print(f"BUILD_TRIPLE rc={rc} secs={secs}", flush=True)
    print(f"TRIPLE_BINARIES: server={os.path.exists(srv)} rpc={os.path.exists(rpc)}", flush=True)
    if not (os.path.exists(srv) and os.path.exists(rpc)):
        print("TRIPLE_BUILD_FAILED: cannot run expert-seat test", flush=True)
        raise SystemExit(0)
    rc, out = run(f"{srv} --help 2>&1 | grep -iE 'override-tensor|rpc' | head -6", 60)
    print("TRIPLE_HELP: " + out.replace("\n", " | ")[:500], flush=True)
    override_ok = "override-tensor" in out

    # ---- 4. planned swap: gracefully stop live server, test on :8081 ----
    if live_pid:
        print(f"SWAP: stopping live server pid={live_pid} (SIGTERM, planned, restore in finally)", flush=True)
        kill_pid(live_pid, signal.SIGTERM, 60)
        time.sleep(3)
        rc, out = run("curl -s --max-time 5 http://127.0.0.1:8080/health || echo DOWN", 30)
        print("SWAP_8080_AFTER_STOP: " + out[:80], flush=True)
        live_stopped = True
    vram_report("after-live-stop")

    # ---- 5. expert-seat rung ----
    if override_ok:
        rpc_pid = start_rpc()
        if rpc_pid:
            time.sleep(3)
            print("RPC_LOG: " + run(f"head -6 {WORK}/qwen4-rpc-igpu.log", 30)[1].replace("\n", " | ")[:400], flush=True)
            ov = "blk\\.([0-9]|1[0-9])\\.ffn_(gate|up|down).*=RPC0"
            args = (f"-ngl 99 --n-cpu-moe 0 --override-tensor '{ov}' --rpc 127.0.0.1:{RPC_PORT} "
                    f"-c 131072 --cache-type-k q8_0 --cache-type-v q8_0 --flash-attn on")
            test_pid = start_test_server(args, "qwen4-server-igpu-expert.log")
            print(f"EXPERT_TEST_PID: {test_pid}", flush=True)
            if test_pid and wait_health(TEST_PORT, "expert-seat", "qwen4-server-igpu-expert.log", pid=test_pid):
                print("SRVLOG_EXPERT: " + run(
                    f"grep -iE 'RPC0|override|n_cpu_moe|tensor split|available devices' "
                    f"{WORK}/qwen4-server-igpu-expert.log | head -10", 30)[1].replace("\n", " | ")[:800], flush=True)
                vram_report("expert-seat-loaded")
                expert_tg, expert_pp = timed_gen(TEST_PORT, "expert-seat")
                vram_report("expert-seat-after-gen")
            else:
                print("SRVLOG_EXPERT_FAIL: " + run(
                    f"tail -6 {WORK}/qwen4-server-igpu-expert.log", 30)[1].replace("\n", " | ")[:600], flush=True)
            if test_pid:
                kill_pid(test_pid, signal.SIGTERM, 30)
                test_pid = None
            if rpc_pid:
                kill_pid(rpc_pid, signal.SIGTERM, 20)
                rpc_pid = None
    else:
        print("EXPERT_SEAT_SKIPPED: --override-tensor not in triple build help", flush=True)

    # ---- 6. layer-holding rung, only if expert seat ran clean and budget allows ----
    elapsed = time.time() - T0
    print(f"ELAPSED_AFTER_EXPERT: {int(elapsed)}s expert_tg={expert_tg}", flush=True)
    if expert_tg > 0 and elapsed < 4200:
        rpc_pid = start_rpc()
        if rpc_pid:
            time.sleep(3)
            args = (f"-ngl 99 --n-cpu-moe 20 --tensor-split 39,1 --rpc 127.0.0.1:{RPC_PORT} "
                    f"-c 131072 --cache-type-k q8_0 --cache-type-v q8_0 --flash-attn on")
            test_pid = start_test_server(args, "qwen4-server-igpu-layer.log")
            print(f"LAYER_TEST_PID: {test_pid}", flush=True)
            if test_pid and wait_health(TEST_PORT, "layer-hold", "qwen4-server-igpu-layer.log", pid=test_pid):
                vram_report("layer-hold-loaded")
                layer_tg, layer_pp = timed_gen(TEST_PORT, "layer-hold")
                vram_report("layer-hold-after-gen")
            else:
                print("SRVLOG_LAYER_FAIL: " + run(
                    f"tail -6 {WORK}/qwen4-server-igpu-layer.log", 30)[1].replace("\n", " | ")[:600], flush=True)
            if test_pid:
                kill_pid(test_pid, signal.SIGTERM, 30)
                test_pid = None
            if rpc_pid:
                kill_pid(rpc_pid, signal.SIGTERM, 20)
                rpc_pid = None
    else:
        print("LAYER_RUNG_SKIPPED", flush=True)
finally:
    # ---- 7. restore champion on :8080, always ----
    if test_pid:
        kill_pid(test_pid, signal.SIGTERM, 30)
    if rpc_pid:
        kill_pid(rpc_pid, signal.SIGTERM, 20)
    run("pkill -9 -x ggml-rpc-server 2>/dev/null; sleep 2; echo rpc-cleaned", 40)
    rc, out = run("pgrep -x llama-server", 30)
    stray = [l.strip() for l in out.splitlines() if l.strip() and int(l.strip()) != (live_pid or -1)]
    if stray and live_stopped:
        # only ever kill by explicit PID, never a blanket pkill here
        for sp in stray:
            kill_pid(int(sp), signal.SIGKILL, 5)
        print("RESTORE: stray test pids killed: " + ",".join(stray), flush=True)
    elif stray:
        print("RESTORE: live server still running (pids=" + ",".join(stray) + "), leaving it", flush=True)
    need_restore = live_stopped
    if not need_restore:
        rc, out = run("curl -s --max-time 5 http://127.0.0.1:8080/health", 30)
        need_restore = "ok" not in out
    if need_restore:
        srv_d = os.path.join(BD, "bin/llama-server")
        rc, out = run(f"cd {WORK} && HIP_VISIBLE_DEVICES=0 nohup {srv_d} -m \"{MODEL}\" -ngl 99 "
                      f"--n-cpu-moe 20 -c 131072 --cache-type-k q8_0 --cache-type-v q8_0 --flash-attn on "
                      f"-t 12 --host 0.0.0.0 --port 8080 > qwen4-server-moe.log 2>&1 & echo $!", 30)
        print("CHAMPION_RESTART_PID: " + out.strip()[:60], flush=True)
        ok = wait_health(8080, "champion-restore", "qwen4-server-moe.log")
        print("CHAMPION_RESTORED:", ok, flush=True)
        if ok:
            ctg, cpp = timed_gen(8080, "champion-restore")
            vram_report("champion-restore")
            print(f"CHAMPION_RETEST: tok/s={ctg} prompt_tok/s={cpp} (champion was {CHAMP})", flush=True)
    else:
        print("CHAMPION_NEVER_STOPPED: :8080 already healthy, re-verifying speed", flush=True)
        ctg, cpp = timed_gen(8080, "champion-verify")
        print(f"CHAMPION_RETEST: tok/s={ctg} prompt_tok/s={cpp} (champion was {CHAMP})", flush=True)

print(f"SUMMARY: expert_seat_tok_s={expert_tg} expert_prompt_tok_s={expert_pp} "
      f"layer_hold_tok_s={layer_tg} layer_prompt_tok_s={layer_pp} champion={CHAMP} "
      f"override_tensor_available={override_ok}", flush=True)
print("DONE_TRIPLE_IGPU_EXPERT", flush=True)
