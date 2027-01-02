# n9-control-build.py -- N9 control: build llama-bench from the
# PR's BASE commit tree (src-base @ 1d2e880) with the identical
# portable toolchain used for the branch build. Gates first and
# aborts if the machine is not idle. ASCII only.
import os
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = r"D:\YourProject\moe-arm2\pr32395-build"
DEPS = os.path.join(ROOT, "deps")
HDR_INST = os.path.join(DEPS, "vkheaders")
LIB = os.path.join(DEPS, "vk", "lib", "vulkan-1.lib")
SHIM = os.path.join(DEPS, "glslc-shim", "glslc.exe")
SPV_DIR = os.path.join(DEPS, "SPIRV-Headers", "share", "cmake",
                       "SPIRV-Headers")
SRCB = os.path.join(ROOT, "src-base")
BUILDB = os.path.join(ROOT, "build-base")
SHA = "1d2e880bad3f4f2adced6c9f5a3ecf035f7f0f61"
LOGF = os.path.join(ROOT, "build-base-log.txt")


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


def gate(tag):
    try:
        ram = free_ram_gb()
        ded, shr = gpu_mem()
        procs = llama_procs()
    except Exception as e:
        print(f"GATE {tag}: ERROR {e}", flush=True)
        return False
    ok = ram > 8.0 and shr < 400 and ded < 2500 and not procs
    print(f"GATE {tag}: {'PASS' if ok else 'FAIL'} ram={ram} "
          f"ded={ded} shr={shr} procs={procs}", flush=True)
    return ok


if not gate("pre-build"):
    print("ABORT: machine not idle; control build not started",
          flush=True)
    sys.exit(2)

r = subprocess.run(["git", "-C", SRCB, "rev-parse", "HEAD"],
                   capture_output=True, text=True, timeout=60)
head = (r.stdout or "").strip()
print("src-base HEAD:", head, "match:", head == SHA, flush=True)
if head != SHA:
    print("ABORT: src-base is not at the base commit", flush=True)
    sys.exit(2)

if not os.path.isfile(os.path.join(BUILDB, "CMakeCache.txt")):
    print("build-base not configured; configuring now", flush=True)
    cmd = ["cmake", "-S", SRCB, "-B", BUILDB,
           "-G", "Visual Studio 17 2022", "-A", "x64",
           "-DGGML_VULKAN=ON", "-DLLAMA_CURL=OFF",
           "-DVulkan_INCLUDE_DIR=" + os.path.join(HDR_INST,
                                                  "include"),
           "-DVulkan_LIBRARY=" + LIB,
           "-DVulkan_GLSLC_EXECUTABLE=" + SHIM,
           "-DSPIRV-Headers_DIR=" + SPV_DIR]
    r = subprocess.run(cmd, timeout=1200, capture_output=True,
                       text=True)
    out = (r.stdout or "") + (r.stderr or "")
    for line in out.splitlines():
        low = line.lower()
        if any(k in low for k in ("supported", "error",
                                  "vulkan found")):
            print("   ", line, flush=True)
    print("CONFIGURE rc:", r.returncode, flush=True)
    if r.returncode != 0:
        print("ABORT: configure failed", flush=True)
        sys.exit(1)

cmd = ["cmake", "--build", BUILDB, "--config", "Release",
       "--target", "llama-bench", "--parallel"]
print("+", " ".join(cmd), flush=True)
r = subprocess.run(cmd, timeout=3300, capture_output=True,
                   text=True)
out = (r.stdout or "") + (r.stderr or "")
with open(LOGF, "w", encoding="utf-8", errors="replace") as f:
    f.write(out)
lines = out.splitlines()
for line in lines[-30:]:
    print("   ", line, flush=True)
print("BUILD rc:", r.returncode, flush=True)
errs = [ln for ln in lines if "error" in ln.lower()]
for ln in errs[:15]:
    print("ERR:", ln, flush=True)

found = None
for cand in (os.path.join(BUILDB, "bin", "Release",
                          "llama-bench.exe"),
             os.path.join(BUILDB, "bin", "llama-bench.exe")):
    print(cand, "exists:", os.path.isfile(cand), flush=True)
    if os.path.isfile(cand):
        found = cand
print("CONTROL EXE:", found, flush=True)
print("\nN9-CONTROL-BUILD DONE", flush=True)
