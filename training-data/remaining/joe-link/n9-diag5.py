# n9-diag5.py -- where does the branch llama-bench die? Small run,
# full stderr captured. ASCII only.
import os
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

EXE = (r"D:\YourProject\moe-arm2\pr32395-build\build\bin\Release"
       r"\llama-bench.exe")
MODEL = (r"~\.lmstudio\models\unsloth"
         r"\Qwen3-Coder-30B-A3B-Instruct-GGUF"
         r"\Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf")

print("== no-model device list ==", flush=True)
r = subprocess.run([EXE, "--list-devices"], capture_output=True,
                   text=True, timeout=120)
print("rc:", r.returncode, flush=True)
print(((r.stdout or "") + (r.stderr or ""))[-800:], flush=True)

print("\n== tiny run pp512 x1 ==", flush=True)
r = subprocess.run([EXE, "-m", MODEL, "-ngl", "99", "-fa", "1",
                    "-ctk", "q8_0", "-ctv", "q8_0", "-p", "512",
                    "-n", "0", "-r", "1", "-o", "json"],
                   capture_output=True, text=True, timeout=900)
print("rc:", r.returncode, flush=True)
print("stdout tail:", (r.stdout or "")[-500:], flush=True)
print("stderr tail:", (r.stderr or "")[-1500:], flush=True)
print("\nN9-DIAG5 DONE", flush=True)
