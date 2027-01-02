import os, subprocess, sys
_VENV = os.path.expanduser("~/torch211-venv/bin/python")
if "torch211-venv" not in sys.executable and os.path.exists(_VENV):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)] + sys.argv[1:])
def sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()
OUT = os.path.expanduser("~/battery-out")
print("== cmake.log tail ==")
print(sh(f"tail -12 {OUT}/s5/cmake.log"))
sys.path.insert(0, os.path.expanduser("~/wave4-llama/src/gguf-py"))
import gguf
r = gguf.GGUFReader(os.path.expanduser("~/wave4-llama/src/models/ggml-vocab-llama-bpe.gguf"))
for name in ('tokenizer.ggml.tokens', 'tokenizer.ggml.token_type',
             'tokenizer.ggml.merges', 'tokenizer.ggml.pre',
             'tokenizer.ggml.bos_token_id'):
    f = r.fields[name]
    try:
        c = f.contents()
        print(name, type(c), (len(c) if hasattr(c, '__len__') else c),
              (c[:3] if isinstance(c, list) else c))
    except Exception as ex:
        print(name, "contents() failed:", ex)
