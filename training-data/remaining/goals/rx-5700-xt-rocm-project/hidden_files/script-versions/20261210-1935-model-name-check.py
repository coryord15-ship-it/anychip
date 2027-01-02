#!/usr/bin/env python3
"""Print the exact filenames + sizes of the 35B GGUF shards in the LM Studio
model store, so the model name is read off disk, not remembered."""
import subprocess

def run(cmd, timeout=120):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return -99, f"HANG after {timeout}s"

rc, out = run("""find ~/.lmstudio/models -iname '*35B*' -o -iname '*35b*' 2>/dev/null | head; echo ---; find ~/.lmstudio/models -name '*.gguf' -size +10G 2>/dev/null -exec ls -la {} \\; | head""")
print(out, flush=True)
print("DONE_NAME_CHECK", flush=True)
