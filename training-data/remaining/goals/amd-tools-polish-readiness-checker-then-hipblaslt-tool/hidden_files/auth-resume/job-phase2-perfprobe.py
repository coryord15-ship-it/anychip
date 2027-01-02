#!/usr/bin/env python3
"""Probe this llama.cpp build's perf-line format (the eval parser's
regexes matched nothing) + test the steps-list activity format."""
import json, os, subprocess, time

os.nice(10)
LLAMA = "~/src/llama.cpp/build-hip-mgr/bin"
MODEL = "/mnt/nvme-stage/auth-work/phase2/qwen4-q8_0-baseline.gguf"
ACT = "~/joe-link/activity.json"

# steps-list activity format (Cory's ask, Dec 13 1:48 AM)
with open(ACT, "w") as f:
    json.dump({"device": "9070 XT (gfx1201)",
               "working_on": "spillover probe",
               "started": time.strftime("%I:%M %p"),
               "state": "running",
               "progress": "perf-format probe",
               "steps": [{"name": "perplexity", "fraction": 0.5},
                         {"name": "battery", "fraction": 0.0}]}, f)

env = dict(os.environ)
env["HIP_VISIBLE_DEVICES"] = "0"
env["LD_LIBRARY_PATH"] = LLAMA + ":" + env.get("LD_LIBRARY_PATH", "")
p = subprocess.run(f"{LLAMA}/llama-perplexity -m {MODEL} "
                   "-f /mnt/nvme-stage/auth-work/eval_corpus.txt "
                   "-c 512 --chunks 1 -ngl 99 --n-cpu-moe 30",
                   shell=True, env=env, capture_output=True, text=True,
                   timeout=1200)
print("=== perplexity stderr tail ===")
print("\n".join((p.stderr or "").splitlines()[-15:]))
print("=== perplexity stdout tail ===")
print("\n".join((p.stdout or "").splitlines()[-8:]))
p2 = subprocess.run(f"{LLAMA}/llama-cli -m {MODEL} -ngl 99 "
                    "--n-cpu-moe 30 -p 'The city of Paris is the "
                    "capital of France. The city of Berlin is the "
                    "capital of' -n 32 --temp 0 --seed 1234 --no-warmup",
                    shell=True, env=env, capture_output=True, text=True,
                    timeout=1200)
print("=== cli stderr tail ===")
print("\n".join((p2.stderr or "").splitlines()[-15:]))
print("=== done ===")
