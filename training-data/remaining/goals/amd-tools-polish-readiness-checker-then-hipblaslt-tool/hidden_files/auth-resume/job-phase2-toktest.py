#!/usr/bin/env python3
import os, subprocess
os.nice(10)
LLAMA = "~/src/llama.cpp/build-hip-mgr/bin"
MODEL = "/mnt/nvme-stage/auth-work/phase2/qwen4-q8_0-baseline.gguf"
env = dict(os.environ)
env["LD_LIBRARY_PATH"] = LLAMA + ":" + env.get("LD_LIBRARY_PATH", "")

def sh(cmd):
    p = subprocess.run(cmd, shell=True, env=env, capture_output=True,
                       text=True, timeout=300)
    return p.returncode, repr(p.stdout[:200]), (p.stderr or "")[-200:]

# tokenize a known phrase first
print("tok:", sh(f"{LLAMA}/llama-tokenize -m {MODEL} "
                 "-p 'The city of Paris is the capital of France.' "
                 "--ids --no-bos 2>/dev/null | tail -1"))
# detokenize attempts on a few ids
for tag, cmd in [
    ("detok -p spaces", f"{LLAMA}/llama-tokenize -m {MODEL} "
                        "--detokenize -p '9707 25' 2>/dev/null"),
    ("detok -p commas", f"{LLAMA}/llama-tokenize -m {MODEL} "
                        "--detokenize -p '9707,25' 2>/dev/null"),
]:
    print(tag, sh(cmd))
print("=== done ===")
