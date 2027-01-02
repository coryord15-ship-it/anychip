import subprocess, os

def run(cmd, timeout=60):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (r.stdout + r.stderr).strip()
    except Exception as e:
        return f"ERR {e}"

print("== whoami/home ==", flush=True)
print(run("whoami; echo HOME=$HOME; pwd"))
print("== rocm ==", flush=True)
print(run("cat /opt/rocm/.info/version 2>/dev/null; ls /opt/rocm/bin | head; /opt/rocm/bin/hipcc --version 2>&1 | head -3"))
print(run("/opt/rocm/bin/rocm-smi --showproductname 2>&1 | head -20"))
print("== gpus via rocminfo ==", flush=True)
print(run("/opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Name:|Marketing' | head -20"))
print("== cpu/ram/disk ==", flush=True)
print(run("nproc; free -g | head -2; df -h ~ /mnt 2>/dev/null | head -8"))
print("== mounts ==", flush=True)
print(run("ls /mnt/ 2>/dev/null; ls /mnt/win-c 2>/dev/null | head -3; ls /mnt/win-project 2>/dev/null | head -3"))
print("== home listing ==", flush=True)
print(run("ls ~ | head -60"))
print("== python ==", flush=True)
print(run("which python3; python3 --version; python3 -c 'import torch; print(torch.__version__, torch.version.hip)' 2>&1 | head -2"))
print("== venvs with torch (bounded find) ==", flush=True)
print(run("for d in ~/*/venv ~/venvs/* ~/*venv* ~/fp8* ~/tools/*venv*; do [ -x \"$d/bin/python\" ] && echo \"$d\" && \"$d/bin/python\" -c 'import torch; print(\"  torch\", torch.__version__, torch.version.hip)' 2>/dev/null; done; true"))
print("== llama binaries ==", flush=True)
print(run("find ~ /mnt/win-project -maxdepth 5 -name 'llama-server' -o -maxdepth 5 -name 'llama-cli' 2>/dev/null | head; which llama-server llama-cli 2>/dev/null; true"))
print("== gguf models (bounded) ==", flush=True)
print(run("find ~ /mnt -maxdepth 6 -iname '*.gguf' 2>/dev/null | head -30; true", timeout=120))
print("== pip cache / wheels ==", flush=True)
print(run("ls ~/.cache/pip 2>/dev/null | head -3; du -sh ~/.cache 2>/dev/null; true"))
print("RECON_DONE", flush=True)
