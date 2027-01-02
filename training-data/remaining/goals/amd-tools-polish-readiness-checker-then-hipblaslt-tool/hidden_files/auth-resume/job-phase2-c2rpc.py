#!/usr/bin/env python3
"""C2-via-RPC proof probe: ggml-rpc-server from build-hip-rpc-dual on
the 5700 (HIP_VISIBLE_DEVICES=1), hip-mgr llama-cli as client with
--rpc + tensor-split 2,1 + moe 34."""
import os, subprocess, time
os.nice(10)
MGR = "~/src/llama.cpp/build-hip-mgr/bin"
RPC = "~/src/llama.cpp/build-hip-rpc-dual/bin"
MODEL = "/mnt/nvme-stage/auth-work/phase2/qwen4-q8_0-baseline.gguf"

ctl_p = "/sys/bus/pci/devices/0000:07:00.0/power/control"
run_p = "/sys/bus/pci/devices/0000:07:00.0/power/runtime_status"
if open(ctl_p).read().strip() != "on":
    os.system(f"echo on | sudo -n tee {ctl_p} >/dev/null")
    os.system("echo on | sudo -n tee "
              "/sys/bus/pci/devices/0000:07:00.1/power/control "
              ">/dev/null")
print(f"5700 guard: runtime={open(run_p).read().strip()}", flush=True)

env_s = dict(os.environ)
env_s["HIP_VISIBLE_DEVICES"] = "1"
env_s["LD_LIBRARY_PATH"] = RPC + ":" + env_s.get("LD_LIBRARY_PATH", "")
srv = subprocess.Popen([f"{RPC}/ggml-rpc-server", "--host",
                        "127.0.0.1", "--port", "50052"],
                       env=env_s, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, text=True)
time.sleep(20)
print(f"rpc server poll (None=running): {srv.poll()}", flush=True)

env = dict(os.environ)
env["HIP_VISIBLE_DEVICES"] = "0"
env["LD_LIBRARY_PATH"] = MGR + ":" + env.get("LD_LIBRARY_PATH", "")
p = subprocess.run(
    f"{MGR}/llama-cli -m {MODEL} -ngl 99 --rpc 127.0.0.1:50052 "
    "--tensor-split 2,1 --n-cpu-moe 34 "
    "-p 'The city of Paris is the capital of France. The city of "
    "Berlin is the capital of' -n 16 --temp 0 --seed 1234 --no-warmup",
    shell=True, env=env, capture_output=True, text=True, timeout=1200)
print(f"client rc={p.returncode}", flush=True)
blob = p.stderr + "\n" + p.stdout
for line in blob.splitlines():
    low = line.lower()
    if any(k in low for k in ("failed", "out of memory", "rpc",
                              "generation:", "offload")):
        print("   ", line.strip()[:200], flush=True)
srv.terminate()
print("=== done ===")
