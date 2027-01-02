import os, subprocess

def log(*a):
    print(*a, flush=True)

def ps(cmd, timeout=120):
    r = subprocess.run(["powershell", "-NoProfile", "-Command", cmd],
                       capture_output=True, text=True, timeout=timeout)
    return r.stdout

MODEL = (r"~\.lmstudio\models\unsloth"
         r"\Qwen3-Coder-30B-A3B-Instruct-GGUF"
         r"\Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf")
log("model exists:", os.path.exists(MODEL),
    os.path.getsize(MODEL) if os.path.exists(MODEL) else None)

VK = r"D:\YourProject\moe-arm2\vulkan-official\b12843"
log("--- b12843 dir ---")
for f in sorted(os.listdir(VK)):
    log(" VK:", f)

LEM = r"D:\YourProject\moe-arm2\lemonade-b1391"
log("--- lemonade tree: find llama-bench.exe / llama-gguf.exe ---")
for root, dirs, files in os.walk(LEM):
    for f in files:
        if f in ("llama-bench.exe", "llama-gguf.exe", "llama-server.exe",
                 "llama-cli.exe"):
            log(" LEM:", os.path.join(root, f))

VENDOR = (r"~\.lmstudio\extensions\backends\vendor"
          r"\win-llama-rocm-vendor-v6\bin")
log("--- vendor bin dir ---", VENDOR, "exists:", os.path.isdir(VENDOR))
if os.path.isdir(VENDOR):
    for f in sorted(os.listdir(VENDOR)):
        log(" VENDOR:", f)

BACKENDS = r"~\.lmstudio\extensions\backends"
log("--- backends dir tree (2 levels) ---")
if os.path.isdir(BACKENDS):
    for root, dirs, files in os.walk(BACKENDS):
        depth = root[len(BACKENDS):].count(os.sep)
        if depth <= 2:
            log(" BK:", root)
        if depth >= 2:
            dirs[:] = []

log("--- other .lmstudio top-level dirs ---")
LMS = r"~\.lmstudio"
if os.path.isdir(LMS):
    for f in sorted(os.listdir(LMS)):
        log(" LMS:", f)

VENV_PY = (r"D:\YourProject\gpu-driver-research\windows\venv-rocm10"
           r"\Scripts\python.exe")
log("venv python exists:", os.path.exists(VENV_PY))
if os.path.exists(VENV_PY):
    r = subprocess.run([VENV_PY, "-c",
                        "import gguf; print('gguf OK', gguf.__version__ "
                        "if hasattr(gguf,'__version__') else 'n/a')"],
                       capture_output=True, text=True, timeout=120)
    log("venv gguf import:", r.stdout.strip(), r.stderr.strip()[-300:])

log("--- gate snapshot ---")
out = ps("$o=Get-CimInstance Win32_OperatingSystem;"
         "Write-Output ([math]::Round($o.FreePhysicalMemory/1MB,2))")
log("free RAM GB:", out.strip())
out = ps("$d=(Get-Counter '\\GPU Adapter Memory(*)\\Dedicated Usage')"
         ".CounterSamples|Measure-Object -Property CookedValue -Sum;"
         "$s=(Get-Counter '\\GPU Adapter Memory(*)\\Shared Usage')"
         ".CounterSamples|Measure-Object -Property CookedValue -Sum;"
         "Write-Output ([math]::Round($d.Sum/1MB,1));"
         "Write-Output ([math]::Round($s.Sum/1MB,1))")
log("GPU ded/shr MB:", out.strip().replace(chr(10), " / "))
tl = subprocess.run(["tasklist"], capture_output=True, text=True,
                    timeout=60).stdout.lower()
log("llama procs:", [n for n in ("llama-bench.exe", "llama-server.exe",
                                 "llama-cli.exe") if n in tl])
log("RECON DONE")
