#!/usr/bin/env python3
"""Verify the 35B tok/s, v8 — last night's Q3/Q5 RPC design,
reused as built (build-vulkan-rpc): one ggml-rpc-server serving
the 5700 XT (--device Vulkan1), llama-cli local on the 9070 XT,
--rpc connecting them; layers not offloaded stay in system RAM.
Cory's mix: -ngl 20 --tensor-split 3,2 (~12 layers 9070, ~8
layers 5700, 20 layers system RAM). VRAM peaks for both cards
and RAM delta sampled during the run (Q5 pattern) — the mix is
proven by the samples, not the flags.
"""
import subprocess, json, time, os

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

print("VRAM_START_MB: " + json.dumps(vram_used()), flush=True)
run("pkill -9 -x ggml-rpc-server 2>/dev/null; pkill -9 -x llama-cli 2>/dev/null; pkill -f llama-bench 2>/dev/null; sleep 2; echo strays-cleared", 30)
bins = {n: (os.path.getsize(os.path.join(BLD, "bin", n)) if os.path.exists(os.path.join(BLD, "bin", n)) else 0)
        for n in ["llama-cli", "ggml-rpc-server"]}
print("BINS: " + json.dumps(bins), flush=True)
rpc_bin = os.path.join(BLD, "bin/ggml-rpc-server")
cli_bin = os.path.join(BLD, "bin/llama-cli")

arm = {"attempted": 0}
if bins.get("llama-cli") and bins.get("ggml-rpc-server") and os.path.exists(MODEL):
    srvlog_path = os.path.join(WORK, "v8-rpcserver.log")
    srvlog = open(srvlog_path, "w")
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
               "-c", "1024", "-n", "128", "--temp", "0", "--no-display-prompt",
               "-p", prompt, "--rpc", "127.0.0.1:50052"]
        logp = os.path.join(WORK, "v8-client.log")
        cap = 1800; guard = 0; t0 = time.time()
        avail0 = mem_avail_mb(); avail_min = avail0; vram_peak = vram_used()
        with open(logp, "w") as lf:
            p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
            while p.poll() is None:
                el = time.time() - t0
                if el > cap:
                    p.kill(); guard = -99; break
                if mem_avail_mb() < 1536:
                    p.kill(); guard = -98; break
                avail_min = min(avail_min, mem_avail_mb())
                vu = vram_used()
                if len(vu) == len(vram_peak):
                    vram_peak = [max(a, b) for a, b in zip(vram_peak, vu)]
                print(f"PROGRESS v8 done={int(el)} total={cap} value=running vram={vu}", flush=True)
                try:
                    p.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    pass
        arm["rc"] = p.returncode if guard == 0 else guard
        arm["secs"] = int(time.time() - t0)
        arm["mem_avail_start_mb"] = avail0
        arm["mem_avail_min_mb"] = avail_min
        arm["vram_peak_mb"] = vram_peak
        txt = ""
        try:
            txt = open(logp, errors="ignore").read()
        except Exception:
            pass
        clean = "".join(c if (c.isprintable() or c == "\n") else " " for c in txt)
        arm["rates"] = [l.strip()[:150] for l in clean.splitlines() if "t/s" in l or "tok/s" in l][-4:]
        arm["offload_lines"] = [l.strip()[:180] for l in clean.splitlines()
                                if ("offload" in l.lower() or "RPC" in l or "assigned" in l.lower())][:10]
        arm["errkeys"] = [l.strip()[:160] for l in clean.splitlines()
                          if ("error" in l.lower() or "out of memory" in l.lower() or "failed" in l.lower())][:6]
    try:
        srv.terminate(); srv.wait(timeout=10)
    except Exception:
        try:
            srv.kill()
        except Exception:
            pass
    try:
        stxt = open(srvlog_path, errors="ignore").read()
        sclean = "".join(c if (c.isprintable() or c == "\n") else " " for c in stxt)
        arm["server_head"] = sclean.replace("\n", " | ")[:400]
    except Exception:
        arm["server_head"] = ""
print("ARM: " + json.dumps(arm)[:1500], flush=True)
print("VRAM_END_MB: " + json.dumps(vram_used()), flush=True)
print("DONE_VERIFY_35B_V8", flush=True)
