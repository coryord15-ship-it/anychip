# n9-diag6.py -- branch binary crash localization: env-var arms on
# a tiny pp512 run. ASCII only.
import os
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

EXE = (r"D:\YourProject\moe-arm2\pr32395-build\build\bin\Release"
       r"\llama-bench.exe")
MODEL = (r"~\.lmstudio\models\unsloth"
         r"\Qwen3-Coder-30B-A3B-Instruct-GGUF"
         r"\Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf")
ARGS = ["-m", MODEL, "-ngl", "99", "-fa", "1", "-ctk", "q8_0",
        "-ctv", "q8_0", "-p", "512", "-n", "0", "-r", "1",
        "-o", "json"]

ARMS = [
    ("plain-repeat", {}),
    ("no-coopmat", {"GGML_VK_DISABLE_COOPMAT": "1"}),
    ("no-coopmat2", {"GGML_VK_DISABLE_COOPMAT2": "1"}),
    ("no-coopmat-both", {"GGML_VK_DISABLE_COOPMAT": "1",
                         "GGML_VK_DISABLE_COOPMAT2": "1"}),
]
for label, extra in ARMS:
    env = dict(os.environ)
    for k in list(env):
        if k.startswith("GGML_VK"):
            del env[k]
    env.update(extra)
    try:
        r = subprocess.run([EXE] + ARGS, capture_output=True,
                           text=True, timeout=600, env=env)
        tail = ((r.stderr or "") + (r.stdout or ""))[-300:]
        print(f"{label}: rc={r.returncode} tail={tail!r}",
              flush=True)
    except Exception as e:
        print(f"{label}: EXC {e!r}", flush=True)
print("\nN9-DIAG6 DONE", flush=True)
