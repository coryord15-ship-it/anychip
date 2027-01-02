import subprocess

def sh(cmd, t=300):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=t)
    return (r.stdout + r.stderr).strip()

print("=== bundler list (real targets) ===")
out = sh("/opt/rocm/llvm/bin/clang-offload-bundler --list --type=o --input=$HOME/battery-out/followup/followup_rig.o 2>&1 | head -8")
print(out)
targets = [ln.strip() for ln in out.splitlines() if ln.strip() and "error" not in ln]
dev = next((t for t in targets if "gfx1201" in t), None)
host = next((t for t in targets if "host" in t), None)
print("dev target:", dev, "| host target:", host)
if dev and host:
    print(sh(f"cd /tmp && rm -f fu2-*.o && /opt/rocm/llvm/bin/clang-offload-bundler --unbundle --type=o --input=$HOME/battery-out/followup/followup_rig.o --output=/tmp/fu2-host.o --output=/tmp/fu2-dev.o --targets={host},{dev} 2>&1 | head -3; ls -la /tmp/fu2-dev.o 2>/dev/null"))
    print(sh("if [ -f /tmp/fu2-dev.o ]; then /opt/rocm/llvm/bin/llvm-objdump -d /tmp/fu2-dev.o > /tmp/fu2-dev.s 2>/dev/null; echo chars=$(wc -c < /tmp/fu2-dev.s); echo ds_load=$(grep -c 'ds_load' /tmp/fu2-dev.s); echo v_wmma=$(grep -c 'v_wmma' /tmp/fu2-dev.s); grep -o 'ds_load_[a-z0-9_]*' /tmp/fu2-dev.s | sort | uniq -c; fi"))
