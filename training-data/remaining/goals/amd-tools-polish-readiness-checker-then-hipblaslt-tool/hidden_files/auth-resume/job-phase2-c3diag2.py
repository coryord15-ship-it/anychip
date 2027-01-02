#!/usr/bin/env python3
"""Decisive C3 test: is --chunks 4 the storm trigger? Run perplexity
--chunks 2 at moe 99, sampling the child's read_bytes + RSS every
10 s. Also verifies no llama orphan survives from the cancelled
attempt (exact-comm match)."""
import os, subprocess, time
os.nice(10)
LLAMA = "~/src/llama.cpp/build-hip-mgr/bin"
MODEL = "/mnt/nvme-stage/auth-work/phase2/qwen4-q8_0-baseline.gguf"
env = dict(os.environ)
env["HIP_VISIBLE_DEVICES"] = "0"
env["LD_LIBRARY_PATH"] = LLAMA + ":" + env.get("LD_LIBRARY_PATH", "")

r = subprocess.run("ps -eo pid,comm | awk '$2 ~ /^llama/ {print}'",
                   shell=True, capture_output=True, text=True)
print("leftover llama pids:", r.stdout.strip() or "(none)", flush=True)
os.system("pkill -9 -x llama-perplexity; pkill -9 -x llama-cli; "
          "sleep 2")

p = subprocess.Popen(
    f"{LLAMA}/llama-perplexity -m {MODEL} -f "
    "/mnt/nvme-stage/auth-work/eval_corpus.txt -c 512 --chunks 2 "
    "-ngl 99 --n-cpu-moe 99",
    shell=True, env=env, stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT, text=True, start_new_session=True)
t0 = time.time()
kids = []
while p.poll() is None and time.time() - t0 < 600:
    time.sleep(10)
    q = subprocess.run("ps -eo pid,comm | awk '$2 ~ /^llama/ "
                       "{print $1}'", shell=True, capture_output=True,
                       text=True)
    for pid in q.stdout.split():
        try:
            io = dict(l.split(": ") for l in
                      open(f"/proc/{pid}/io").read().splitlines()
                      if ": " in l)
            rss = [l for l in open(f"/proc/{pid}/status")
                   if l.startswith("VmRSS")][0].split()[1]
            kids.append((int(time.time() - t0), pid,
                         int(io["read_bytes"]) // 2**20, int(rss) // 1024))
        except Exception:
            pass
    if kids:
        print(f"  t={kids[-1][0]}s pid={kids[-1][1]} "
              f"read={kids[-1][2]} MB rss={kids[-1][3]} MB", flush=True)
if p.poll() is None:
    os.killpg(os.getpgid(p.pid), 9)
    print("chunks=2: TIMEOUT 600s (storm confirmed at chunks=2 too)",
          flush=True)
else:
    out = p.stdout.read() if p.stdout else ""
    print(f"chunks=2: rc={p.returncode} in {time.time()-t0:.0f}s",
          flush=True)
    for line in out.splitlines():
        if "PPL" in line or "per pass" in line:
            print("   ", line.strip()[:160], flush=True)
print("=== done ===")
