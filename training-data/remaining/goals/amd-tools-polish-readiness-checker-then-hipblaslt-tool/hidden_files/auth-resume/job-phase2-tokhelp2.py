#!/usr/bin/env python3
import os, subprocess
os.nice(10)
LLAMA = "~/src/llama.cpp/build-hip-mgr/bin"
env = dict(os.environ)
env["LD_LIBRARY_PATH"] = LLAMA + ":" + env.get("LD_LIBRARY_PATH", "")
p = subprocess.run(f"{LLAMA}/llama-tokenize --help 2>&1 | "
                   "grep -inE 'token|detok|ids|prompt|log' | head -25",
                   shell=True, env=env, capture_output=True, text=True)
print(p.stdout + p.stderr)
print("=== done ===")
