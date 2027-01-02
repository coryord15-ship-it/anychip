import os, signal, subprocess, time, json, urllib.request

TARGET_PID = 1120577

def cmdline(pid):
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            return f.read().replace(b"\0", b" ").decode(errors="replace")
    except Exception:
        return ""

def llama_pids():
    out = []
    for pid in os.listdir("/proc"):
        if pid.isdigit() and "llama-server" in cmdline(int(pid)):
            out.append(int(pid))
    return out

def gpu0_vram():
    try:
        r = subprocess.run(["rocm-smi", "--showmeminfo", "vram", "--json"],
                           capture_output=True, text=True, timeout=30)
        d = json.loads(r.stdout)
        for card, info in d.items():
            used = info.get("VRAM Total Used Memory (B)")
            if used is not None:
                return card, int(used) / 1e9
    except Exception as e:
        return None, f"rocm-smi failed: {e}"
    return None, "no vram field"

def health_ok():
    try:
        with urllib.request.urlopen("http://127.0.0.1:8080/health", timeout=3) as r:
            return r.status == 200
    except Exception:
        return False

print("== QTIP UNLOAD ==")
before = llama_pids()
print("llama-server pids before:", before)
card, used = gpu0_vram()
print(f"GPU {card} VRAM used before: {used} GB")
print("health before:", health_ok())

# Name-assert the target pid before signalling anything
targets = set(before)
if TARGET_PID in targets:
    assert "llama-server" in cmdline(TARGET_PID), "pid 1120577 is not llama-server"
for pid in sorted(targets):
    print(f"SIGTERM -> {pid} ({cmdline(pid)[:80]})")
    os.kill(pid, signal.SIGTERM)

deadline = time.time() + 90
while time.time() < deadline:
    if not llama_pids():
        break
    time.sleep(2)

remaining = llama_pids()
print("llama-server pids after wait:", remaining)
if remaining:
    print("STILL RUNNING after SIGTERM grace period — NOT escalating to SIGKILL in this job; reporting.")
else:
    time.sleep(3)  # let VRAM release settle
    print("health after:", health_ok())
    card, used = gpu0_vram()
    print(f"GPU {card} VRAM used after: {used} GB")
    # port check
    import socket
    s = socket.socket()
    s.settimeout(3)
    rc = s.connect_ex(("127.0.0.1", 8080))
    print("port 8080 connect_ex:", rc, "(nonzero/refused = free)")
    s.close()
    print("UNLOAD VERIFIED" if (not health_ok() and rc != 0) else "UNLOAD PARTIAL — check output")
print("== DONE ==")
