import subprocess

def sh(cmd, t=300):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=t)
    return (r.stdout + r.stderr).strip()

W = "~/battery-out/followup"
print("=== bundler list ===")
print(sh(f"/opt/rocm/llvm/bin/clang-offload-bundler --list --type=o --input={W}/followup_rig.o 2>&1 | head -8"))
print("=== unbundle + objdump ===")
print(sh(f"cd /tmp && rm -f fu-*.o && /opt/rocm/llvm/bin/clang-offload-bundler --unbundle --type=o --input=$HOME/battery-out/followup/followup_rig.o --output=/tmp/fu-host.o --output=/tmp/fu-dev.o --targets=hip-amdgcn-amd-amdhsa--gfx1201,host-x86_64-unknown-linux-gnu 2>&1 | head -5; ls -la /tmp/fu-*.o 2>/dev/null"))
print(sh("for f in /tmp/fu-dev.o; do if [ -f $f ]; then /opt/rocm/llvm/bin/llvm-objdump -d $f > /tmp/fu-dev.s 2>/dev/null; echo chars=$(wc -c < /tmp/fu-dev.s); echo ds_load=$(grep -c 'ds_load' /tmp/fu-dev.s); echo ds_read=$(grep -c 'ds_read' /tmp/fu-dev.s); echo v_wmma=$(grep -c 'v_wmma' /tmp/fu-dev.s); grep -o 'ds_load_[a-z0-9_]*' /tmp/fu-dev.s | sort | uniq -c; fi; done"))
