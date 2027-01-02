#!/usr/bin/env python3
"""Phase 2 locate #2: llama binaries in the proven build, venv pythons
with numpy, corpus location, subject sizes."""
import subprocess, os

os.nice(10)

def sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()

print("=== llama binaries ===")
print(sh("find ~/src/llama.cpp -maxdepth 3 -type d -name 'build*' "
         "2>/dev/null"))
print(sh("ls ~/src/llama.cpp/build-hip-rpc-dual/bin/ 2>/dev/null "
         "| head -30"))
print(sh("find ~ -maxdepth 6 -name 'llama-quantize' -type f "
         "2>/dev/null | head; find ~ -maxdepth 6 -name "
         "'llama-bench' -type f 2>/dev/null | head -3"))
print("=== venvs / numpy ===")
print(sh("ls -d ~/*venv* ~/.*venv* 2>/dev/null"))
for py in ["~/venv-torch62/bin/python",
           "~/torch1201-venv/bin/python",
           "/usr/bin/python3"]:
    print(py, "->", sh(f"{py} -c 'import numpy; print(numpy.__version__)' "
                       "2>&1 | head -1"))
print("=== corpus + phase2 dir ===")
print(sh("ls -la /mnt/nvme-stage/auth-work/ | head; "
         "ls /mnt/nvme-stage/auth-work/phase2 2>&1 | head -3; "
         "sha256sum /mnt/nvme-stage/auth-work/eval_corpus.txt 2>/dev/null; "
         "wc -w /mnt/nvme-stage/auth-work/eval_corpus.txt 2>/dev/null"))
print("=== subject sizes ===")
print(sh("ls -la ~/.lmstudio/models/unsloth/"
         "Qwen4-35B-A3B-GGUF/"))
print("=== agent python ===")
print(sh("python3 -c 'import sys; print(sys.executable)'; "
         "head -1 ~/joe-link/joe-link-linux.py"))
print("=== done ===")
