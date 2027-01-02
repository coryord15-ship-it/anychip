import json, os, socket, subprocess, sys, time

def run(cmd, timeout=30):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (r.stdout + r.stderr).strip()
    except Exception as e:
        return f"ERR {e}"

print("PROGRESS label=inspect done=0 total=4 value=start", flush=True)
print("whoami:", run("whoami; hostname; uname -sr"), flush=True)
print("python3:", run("python3 --version; which python3"), flush=True)
print("--- agent process ---", flush=True)
print(run("ps aux | grep -i 'joe-link' | grep -v grep"), flush=True)
print(run("for p in $(pgrep -f joe-link-linux); do echo pid=$p cwd=$(readlink /proc/$p/cwd) cmd=$(tr '\\0' ' ' </proc/$p/cmdline); done"), flush=True)
print("PROGRESS label=inspect done=1 total=4 value=agent-found", flush=True)
print("--- how agent starts ---", flush=True)
print(run("systemctl --user list-units --all 2>/dev/null | grep -i -E 'joe|link' ; echo ---; systemctl --user list-unit-files 2>/dev/null | grep -i -E 'joe|link'; echo ---; crontab -l 2>/dev/null | grep -v '^#' | head -20; echo ---; ls ~/joe-link/ | head -30; echo ---; ls ~/.config/autostart/ 2>/dev/null; echo ---; loginctl show-user $(whoami) 2>/dev/null | grep -i linger"), flush=True)
print("PROGRESS label=inspect done=2 total=4 value=startup-checked", flush=True)
print("--- shared drive ---", flush=True)
print(run("mount | grep -E 'nvme-stage|win-c|win-project'; echo ---; df -h /mnt/nvme-stage / /mnt/win-c 2>/dev/null; echo ---; ls /mnt/nvme-stage"), flush=True)
probe = "/mnt/nvme-stage/.dlm-write-probe"
try:
    with open(probe, "w") as f:
        f.write("probe")
    os.remove(probe)
    print("NVME_STAGE_WRITABLE: YES", flush=True)
except Exception as e:
    print("NVME_STAGE_WRITABLE: NO ->", e, flush=True)
print("PROGRESS label=inspect done=3 total=4 value=drive-checked", flush=True)
print("--- net + port ---", flush=True)
s = socket.socket()
try:
    s.bind(("0.0.0.0", 8798)); print("PORT 8798: FREE", flush=True)
except Exception as e:
    print("PORT 8798: BUSY ->", e, flush=True)
s.close()
print(run("curl -sI --max-time 15 https://huggingface.co 2>&1 | head -5; echo ---; ls -la ~/joe-link-dlm 2>/dev/null || echo 'no ~/joe-link-dlm yet'"), flush=True)
print("PROGRESS label=inspect done=4 total=4 value=done", flush=True)
print("INSPECT_DONE", flush=True)
