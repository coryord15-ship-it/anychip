#!/usr/bin/env python3
"""Definitive C3 test on a VERIFIED-clean machine: kill leftovers by
full-cmdline pkill, confirm RAM freed, then time chunks=4 moe99 with
child read/RSS sampling; if it crawls past 240 s, kill it and run
chunks=1 moe99 for contrast."""
import os, subprocess, time
os.nice(10)
LLAMA = "~/src/llama.cpp/build-hip-mgr/bin"
MODEL = "/mnt/nvme-stage/auth-work/phase2/qwen4-q8_0-baseline.gguf"
env = dict(os.environ)
env["HIP_VISIBLE_DEVICES"] = "0"
env["LD_LIBRARY_PATH"] = LLAMA + ":" + env.get("LD_LIBRARY_PATH", "")

os.system("pkill -9 -f llama-perplexity; pkill -9 -f llama-cli; "
          "pkill -9 -f llama-bench; sleep 3")
r = subprocess.run("ps -eo pid,comm | awk '$2 ~ /^llama/ {print}'; "
                   "free -g | head -2", shell=True,
                   capture_output=True, text=True)
print("clean check:", r.stdout.strip() or "(no output)", flush=True)

def child_stats():
    q = subprocess.run("ps -eo pid,comm | awk '$2 ~ /^llama/ "
                       "{print $1}'", shell=True, capture_output=True,
                       text=True)
    out = []
    for pid in q.stdout.split():
        try:
            io = dict(l.split(": ") for l in
                      open(f"/proc/{pid}/io").read().splitlines()
                      if ": " in l)
            rss = [l for l in open(f"/proc/{pid}/status")
                   if l.startswith("VmRSS")][0].split()[1]
            out.append((pid, int(io["read_bytes"]) // 2**20,
                        int(rss) // 1024))
        except Exception:
            pass
    return out

def timed_perp(tag, chunks, cap):
    p = subprocess.Popen(
        f"{LLAMA}/llama-perplexity -m {MODEL} -f "
        f"/mnt/nvme-stage/auth-work/eval_corpus.txt -c 512 "
        f"--chunks {chunks} -ngl 99 --n-cpu-moe 99",
        shell=True, env=env, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, start_new_session=True)
    t0 = time.time()
    while p.poll() is None and time.time() - t0 < cap:
        time.sleep(15)
        st = child_stats()
        print(f"  [{tag}] t={int(time.time()-t0)}s stats={st}",
              flush=True)
    if p.poll() is None:
        os.killpg(os.getpgid(p.pid), 9)
        print(f"{tag}: CRAWL (killed at {cap}s)", flush=True)
        time.sleep(3)
        os.system("pkill -9 -f llama-perplexity; sleep 2")
        return False
    out = p.stdout.read() if p.stdout else ""
    print(f"{tag}: rc={p.returncode} in {time.time()-t0:.0f}s",
          flush=True)
    for line in out.splitlines():
        if "PPL" in line or "per pass" in line:
            print("   ", line.strip()[:160], flush=True)
    return True

ok = timed_perp("chunks4", 4, 240)
if not ok:
    timed_perp("chunks1", 1, 240)
print("=== done ===")
