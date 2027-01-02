import subprocess

BENCH = r"D:\YourProject\moe-arm2\vulkan-official\b12843\llama-bench.exe"
MODEL = (r"~\.lmstudio\models\unsloth"
         r"\Qwen3-Coder-30B-A3B-Instruct-GGUF"
         r"\Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf")

for fmt in ("json", "csv", "md"):
    cmd = [BENCH, "-m", MODEL, "-ngl", "99", "-fa", "1",
           "-ctk", "q8_0", "-ctv", "q8_0",
           "-p", "512", "-n", "128", "-d", "0", "-r", "1", "-o", fmt]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    print(f"===== fmt={fmt} rc={r.returncode} =====", flush=True)
    print("--- STDOUT ---", flush=True)
    print(r.stdout[:6000], flush=True)
    print("--- STDERR (tail) ---", flush=True)
    print(r.stderr[-1500:], flush=True)
print("DIAG DONE", flush=True)
