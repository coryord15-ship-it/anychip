# n9-control-probe.py -- read-only state probe for the N9 control
# build: clean-machine gate values + src-base/build-base state.
# Tiny and read-only; safe to run while another queue link works.
# ASCII only.
import os
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = r"D:\YourProject\moe-arm2\pr32395-build"
SRCB = os.path.join(ROOT, "src-base")
BUILDB = os.path.join(ROOT, "build-base")
SHA = "1d2e880bad3f4f2adced6c9f5a3ecf035f7f0f61"


def ps(cmd, timeout=120):
    r = subprocess.run(["powershell", "-NoProfile", "-Command", cmd],
                       capture_output=True, text=True, timeout=timeout)
    return r.stdout


def gpu_mem():
    out = ps("$d=(Get-Counter '\\GPU Adapter Memory(*)\\Dedicated "
             "Usage').CounterSamples|Measure-Object -Property "
             "CookedValue -Sum;$s=(Get-Counter '\\GPU Adapter "
             "Memory(*)\\Shared Usage').CounterSamples|"
             "Measure-Object -Property CookedValue -Sum;"
             "Write-Output ([math]::Round($d.Sum/1MB,1));"
             "Write-Output ([math]::Round($s.Sum/1MB,1))")
    lines = [x.strip() for x in out.strip().splitlines() if x.strip()]
    return float(lines[0]), float(lines[1])


def free_ram_gb():
    out = ps("$o=Get-CimInstance Win32_OperatingSystem;"
             "Write-Output ([math]::Round($o.FreePhysicalMemory/1MB,2))")
    return float(out.strip().splitlines()[-1])


def llama_procs():
    out = subprocess.run(["tasklist"], capture_output=True,
                         text=True, timeout=60).stdout.lower()
    return [n for n in ("llama-bench.exe", "llama-server.exe",
                        "llama-cli.exe") if n in out]


try:
    ram = free_ram_gb()
    ded, shr = gpu_mem()
    procs = llama_procs()
except Exception as e:
    print("PROBE ERROR:", e, flush=True)
    sys.exit(1)

ok = ram > 8.0 and shr < 400 and ded < 2500 and not procs
print(f"GATE: {'PASS' if ok else 'FAIL'} ram={ram} ded={ded} "
      f"shr={shr} procs={procs}", flush=True)

print("src-base exists:", os.path.isdir(SRCB), flush=True)
if os.path.isdir(SRCB):
    r = subprocess.run(["git", "-C", SRCB, "rev-parse", "HEAD"],
                       capture_output=True, text=True, timeout=60)
    head = (r.stdout or "").strip()
    print("src-base HEAD:", head, "match:", head == SHA, flush=True)
print("build-base cache exists:",
      os.path.isfile(os.path.join(BUILDB, "CMakeCache.txt")),
      flush=True)
for cand in (os.path.join(BUILDB, "bin", "Release",
                          "llama-bench.exe"),
             os.path.join(BUILDB, "bin", "llama-bench.exe")):
    print(cand, "exists:", os.path.isfile(cand), flush=True)
print("N9-CONTROL-PROBE DONE", flush=True)
