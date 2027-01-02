# codekl-recon.py -- E3 code-domain KL: recon.
# Gate readings (llama procs, GPU counters, RAM)
# + inventory of candidate code files under
# D:\YourProject\gpu-driver-research and
# D:\YourProject\moe-arm2 (venv/.git/caches excluded)
# + verify model/tool inputs. Read-only. ASCII only.
import os
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOTS = [r"D:\YourProject\gpu-driver-research",
         r"D:\YourProject\moe-arm2"]
EXTS = {".py", ".cpp", ".h", ".hpp", ".c", ".cc",
        ".cxx", ".hxx", ".cu", ".cuh"}
SKIP_PARTS = {"venv", "venv-rocm10", "site-packages",
              ".git", "__pycache__", "node_modules",
              ".venv", "env"}
MAXFILE = 150000


def ps(cmd, timeout=60):
    r = subprocess.run(["powershell", "-NoProfile",
                        "-Command", cmd],
                       capture_output=True, text=True,
                       timeout=timeout)
    return (r.stdout or "").strip()


print("=== gate ===", flush=True)
print("llama procs:",
      ps("Get-Process | Where-Object { $_.ProcessName "
         "-like '*llama*' } | ForEach-Object { "
         "$_.ProcessName + ':' + $_.Id }") or "(none)",
      flush=True)
print("GPU ded/shared MB:",
      ps("$d = (Get-Counter '\\GPU Adapter Memory(*)\\"
         "Dedicated Usage').CounterSamples | "
         "Measure-Object -Property CookedValue -Sum; "
         "$s = (Get-Counter '\\GPU Adapter Memory(*)\\"
         "Shared Usage').CounterSamples | "
         "Measure-Object -Property CookedValue -Sum; "
         "'{0:N0} {1:N0}' -f ($d.Sum/1MB), ($s.Sum/1MB)",
         timeout=45), flush=True)
print("RAM free GB:",
      ps("(Get-CimInstance Win32_OperatingSystem) | "
         "ForEach-Object { '{0:N1}' -f "
         "($_.FreePhysicalMemory/1MB) }"), flush=True)

print("\n=== inputs ===", flush=True)
for p in (r"D:\YourProject\moe-arm2\fork\llama-perplexity.exe",
          r"~\.lmstudio\models\lmstudio-community"
          r"\Qwen3-Coder-30B-A3B-Instruct-GGUF"
          r"\Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf",
          r"~\.lmstudio\models\unsloth"
          r"\Qwen3-Coder-30B-A3B-Instruct-GGUF"
          r"\Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf",
          r"D:\YourProject\moe-arm2\formats"
          r"\Qwen3-Coder-30B-A3B-Instruct-UD-IQ3_XXS.gguf",
          r"D:\YourProject\moe-arm2\kl-text.txt",
          r"D:\YourProject\moe-arm2\base.kld"):
    ok = os.path.isfile(p)
    print(f"  exists={ok} size="
          f"{os.path.getsize(p) if ok else '-'}  {p}",
          flush=True)

print("\n=== code file inventory ===", flush=True)
for root in ROOTS:
    files = []
    total_all = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames
                       if d not in SKIP_PARTS]
        for fn in filenames:
            ext = os.path.splitext(fn)[1].lower()
            if ext not in EXTS:
                continue
            fp = os.path.join(dirpath, fn)
            try:
                sz = os.path.getsize(fp)
            except OSError:
                continue
            total_all += sz
            if sz <= MAXFILE:
                files.append((fp, sz))
    files.sort()
    tot = sum(s for _, s in files)
    print(f"{root}: {len(files)} files <= {MAXFILE} B, "
          f"{tot} bytes eligible; {total_all} bytes all "
          f"code exts", flush=True)
    byext = {}
    for fp, sz in files:
        e = os.path.splitext(fp)[1].lower()
        byext[e] = byext.get(e, 0) + 1
    print("  by ext:", byext, flush=True)
    for fp, sz in files[:12]:
        print(f"    {sz:>8}  {fp}", flush=True)
    if len(files) > 12:
        print(f"    ... and {len(files) - 12} more",
              flush=True)
print("CODEKL-RECON DONE", flush=True)
