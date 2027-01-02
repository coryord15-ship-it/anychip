import os, subprocess, sys
_VENV = os.path.expanduser("~/torch211-venv/bin/python")
if "torch211-venv" not in sys.executable and os.path.exists(_VENV):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)] + sys.argv[1:])
def sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()
OUT = os.path.expanduser("~/battery-out")
print("== cmake.log tail ==")
print(sh(f"tail -25 {OUT}/s5/cmake.log"))
print("== build dir ==")
print(sh("ls ~/wave4-llama/src/build-s5 2>/dev/null | head"))
sys.path.insert(0, os.path.expanduser("~/wave4-llama/src/gguf-py"))
import gguf
r = gguf.GGUFReader(os.path.expanduser("~/wave4-llama/src/models/ggml-vocab-llama-bpe.gguf"))
print("== vocab fields ==")
for k in sorted(r.fields.keys()):
    print(" ", k)
print("== tensors ==", [t.name for t in r.tensors][:5])
