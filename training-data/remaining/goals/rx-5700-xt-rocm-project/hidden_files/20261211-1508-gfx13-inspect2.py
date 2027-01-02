import subprocess
def run(cmd, timeout=180):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout+p.stderr).strip()
    except Exception as e:
        return f"ERR {e}"
ko = "/lib/modules/7.0.0-44-generic/kernel/drivers/gpu/drm/amd/amdgpu/amdgpu.ko.zst"
hits = run(f"zstd -dc '{ko}' 2>/dev/null | strings | grep -aiE 'gfx[_ ]?13|13\\.0\\.[0-9]' | sort -u | head -14")
print("DRIVER_GFX13_STRINGS_V2:\n" + (hits if hits else "(none)"), flush=True)
ctl = run(f"zstd -dc '{ko}' 2>/dev/null | strings | grep -acE 'gfx1201|GFX12'")
print("CONTROL gfx12 mentions in same module: " + ctl, flush=True)
llc = "/opt/rocm-7.2.4/llvm/bin/llc"
raw = run(f"'{llc}' -march=amdgpu -mcpu=help 2>&1 | head -6")
print("LLC_RAW_HEAD:\n" + raw, flush=True)
tg = run(f"'{llc}' -march=amdgpu -mcpu=help 2>&1 | grep -aoE 'gfx[0-9]+[a-z0-9]*' | sort -u | tail -12")
print("LLVM_TARGETS_TAIL:\n" + tg, flush=True)
bc = run("ls /opt/rocm-7.2.4/amdgcn/bitcode/ 2>/dev/null | head -8; ls /opt/rocm-7.2.4/lib/llvm/lib/clang/*/lib/amdgpu/ 2>/dev/null | head -8")
print("BITCODE_DIR:\n" + (bc if bc else "(none)"), flush=True)
print("DONE_GFX13_INSPECT2", flush=True)
