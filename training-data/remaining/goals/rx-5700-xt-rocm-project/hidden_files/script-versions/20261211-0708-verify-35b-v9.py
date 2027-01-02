#!/usr/bin/env python3
"""Verify the 35B tok/s, v9 — same Q3 RPC design as v8, but the
measurement is fixed: a sampler thread reads both cards' VRAM
and MemAvailable every 2 seconds for the whole run (v8's run was
too short for its 30 s sampler). Generation is -n 512 so the
loaded state persists long enough to be unmistakable. Peaks are
the verdict: the mix is real only if the 5700's VRAM climbs.
"""
import subprocess, json, time, os, threading

HOME = "~"
BLD = os.path.join(HOME, "src/llama.cpp/build-vulkan-rpc")
MODEL = "~/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
WORK = "~/joe-link/gap-probe"

def run(cmd, timeout=120):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout + p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"

def mem_avail_mb():
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    except Exception:
        pass
    return 999999

def vram_used():
    rc, out = run("rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'VRAM Total Used'", 30)
    vals = []
    for l in out.splitlines():
        try:
            vals.append(int(l.rsplit(":", 1)[1].strip()) // 1048576)
        except Exception:
            pass
    return vals

state = {"peak": None, "avail_min": 999999, "stop": False, "samples": 0}
def sampler():
    base = vram_used()
    state["peak"] = base[:]
    while not state["stop"]:
        vu = vram_used()
        if len(vu) == len(state["peak"]):
            state["peak"] = [max(a, b) for a, b in zip(state["peak"], vu)]
        state["avail_min"] = min(state["avail_min"], mem_avail_mb())
        state["samples"] += 1
        time.sleep(2)

print("VRAM_START_MB: " + json.dumps(vram_used()), flush=True)
run("pkill -9 -x ggml-rpc-server 2>/dev/null; pkill -9 -x llama-cli 2>/dev/null; pkill -f llama-bench 2>/dev/null; sleep 2; echo strays-cleared", 30)
rpc_bin = os.path.join(BLD, "bin/ggml-rpc-server")
cli_bin = os.path.join(BLD, "bin/llama-cli")

arm = {"attempted": 0}
if os.path.exists(rpc_bin) and os.path.exists(cli_bin) and os.path.exists(MODEL):
    srvlog = open(os.path.join(WORK, "v9-rpcserver.log"), "w")
    srv = subprocess.Popen([rpc_bin, "-H", "127.0.0.1", "-p", "50052", "--device", "Vulkan1"],
                           stdout=srvlog, stderr=subprocess.STDOUT)
    time.sleep(8)
    arm["server_alive"] = int(srv.poll() is None)
    print("SERVER_ALIVE:", arm["server_alive"], flush=True)
    if srv.poll() is None:
        arm["attempted"] = 1
        prompt = ("The history of the steam engine begins in the first century with Hero of Alexandria, "
                  "and runs through Savery, Newcomen, and Watt, whose improvements turned steam into the "
                  "engine of the industrial revolution. Explain in detail how Watt's separate condenser "
                  "changed the efficiency of the engine and why it mattered for factories and railways. ") * 3
        cmd = [cli_bin, "-m", MODEL, "-ngl", "20", "--tensor-split", "3,2", "-t", "12",
               "-c", "2048", "-n", "512", "--temp", "0", "--no-display-prompt", "--verbose",
               "-p", prompt, "--rpc", "127.0.0.1:50052"]
        logp = os.path.join(WORK, "v9-client.log")
        avail0 = mem_avail_mb()
        th = threading.Thread(target=sampler, daemon=True)
        th.start()
        t0 = time.time(); guard = 0
        with open(logp, "w") as lf:
            p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
            while p.poll() is None:
                el = time.time() - t0
                if el > 1800:
                    p.kill(); guard = -99; break
                if mem_avail_mb() < 1536:
                    p.kill(); guard = -98; break
                print(f"PROGRESS v9 done={int(el)} vram={vram_used()} avail={mem_avail_mb()}", flush=True)
                try:
                    p.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    pass
        state["stop"] = True
        time.sleep(3)
        arm["rc"] = p.returncode if guard == 0 else guard
        arm["secs"] = int(time.time() - t0)
        arm["vram_peak_mb"] = state["peak"]
        arm["samples"] = state["samples"]
        arm["mem_avail_start_mb"] = avail0
        arm["mem_avail_min_mb"] = state["avail_min"]
        txt = ""
        try:
            txt = open(logp, errors="ignore").read()
        except Exception:
            pass
        clean = "".join(c if (c.isprintable() or c == "\n") else " " for c in txt)
        arm["rates"] = [l.strip()[:150] for l in clean.splitlines() if "t/s" in l][-4:]
        arm["offload_lines"] = [l.strip()[:180] for l in clean.splitlines()
                                if ("offload" in l.lower() or "RPC" in l or "tensor" in l.lower() and "split" in l.lower())][:12]
        arm["errkeys"] = [l.strip()[:160] for l in clean.splitlines()
                          if ("error" in l.lower() or "out of memory" in l.lower() or "failed" in l.lower())][:6]
    try:
        srv.terminate(); srv.wait(timeout=10)
    except Exception:
        try:
            srv.kill()
        except Exception:
            pass
print("ARM: " + json.dumps(arm)[:1600], flush=True)
print("VRAM_END_MB: " + json.dumps(vram_used()), flush=True)
print("DONE_VERIFY_35B_V9", flush=True)
