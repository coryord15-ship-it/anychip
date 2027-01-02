import subprocess, os, glob
def run(cmd, timeout=120):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout+p.stderr).strip()
    except Exception as e:
        return f"ERR {e}"
print("KERNEL: " + run("uname -r"), flush=True)
ko = run("find /lib/modules/$(uname -r) -name 'amdgpu.ko*' 2>/dev/null | head -1")
print("AMDGPU_KO: " + ko, flush=True)
if ko and not ko.startswith("ERR"):
    hits = run(f"zcat '{ko}' 2>/dev/null | strings | grep -aiE 'gfx[_ ]?13|13\\.0\\.[0-9]' | sort -u | head -12" if ko.endswith(".zst") or ko.endswith(".xz") or ko.endswith(".gz") else f"strings '{ko}' | grep -aiE 'gfx[_ ]?13|13\\.0\\.[0-9]' | sort -u | head -12", timeout=180)
    print("DRIVER_GFX13_STRINGS:\n" + (hits if hits else "(none found)"), flush=True)
llc = run("ls /opt/rocm*/llvm/bin/llc /opt/rocm/lib/llvm/bin/llc 2>/dev/null | head -1")
print("LLC: " + llc, flush=True)
if llc and not llc.startswith("ERR"):
    tg = run(f"'{llc}' -march=amdgpu -mcpu=help 2>&1 | grep -aiE 'gfx1[23]' | head -14", timeout=60)
    print("LLVM_AMDGPU_TARGETS:\n" + (tg if tg else "(no gfx12/13 lines)"), flush=True)
print("ROCm: " + run("cat /opt/rocm/.info/version 2>/dev/null || ls -d /opt/rocm-* 2>/dev/null | head -2"), flush=True)
print("MESA: " + run("dpkg -l 2>/dev/null | grep -iE 'libgl1-mesa-dri|mesa-vulkan-drivers' | awk '{print $2, $3}' | head -3"), flush=True)
print("DONE_GFX13_INSPECT", flush=True)
