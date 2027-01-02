import subprocess, os, glob, json
def run(cmd, t=60):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=t)
        return (r.stdout + r.stderr)[:6000]
    except Exception as e:
        return f"ERR {e}"

print("=== whoami / python ===")
print(run("whoami; python3 --version; echo HOME=$HOME"))
print("=== port 8080 (Q-tip must be DOWN) ===")
print(run("ss -tlnp 2>/dev/null | grep -E ':8080|:8799' ; echo ---; pgrep -af llama-server || echo NO_LLAMA_SERVER"))
print("=== GPU baseline ===")
print(run("rocm-smi --showmeminfo vram 2>/dev/null | head -30; rocm-smi 2>/dev/null | head -25"))
print("=== joe-link tabs: whitelist / OPTKEYS / buttons / pages / labels ===")
SRC = "~/joe-link/joe-link-linux.py"
src = open(SRC).read()
for i, l in enumerate(src.split("\n")):
    s = l.strip()
    if ('"qtip"' in s or '"fsr"' in s or "OPTKEYS" in s or "tabOpt" in s or "pageOpt" in s
        or ("opt-" in s and "loading" in s) or ":'FSR" in s or ":'Q-TIP" in s or "show('opt" in s):
        print(f"{i}: {s[:220]}")
print("=== phases files ===")
print(run("ls -la ~/joe-link/opt-*-phases.json 2>/dev/null; ls ~/joe-link/*.json | head -20"))
print("=== Q-tip launch assets ===")
print(run("ls -la ~/champion-profile/ 2>/dev/null; ls ~/q1/ 2>/dev/null; ls ~/src/llama.cpp/ 2>/dev/null | head; ls ~/src/llama.cpp/build-hip-mgr/bin/llama-server 2>/dev/null; ls -la ~/hipblaslt-override/library 2>/dev/null | head -3"))
print(run("grep -rl 'llama-server' ~/champion-profile/ ~/*.sh ~/q1/*.sh 2>/dev/null | head; ls ~/*.sh 2>/dev/null"))
print("=== disk free home ===")
print(run("df -h /home | tail -1"))
print("[done] qtip-hands-01-recon")
