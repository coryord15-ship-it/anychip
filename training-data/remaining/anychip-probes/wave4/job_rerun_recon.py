import subprocess, threading, time, os

_stop = False
def heartbeat():
    t0 = time.time()
    while not _stop:
        time.sleep(30); print(f"[hb {int(time.time()-t0)}s]", flush=True)
threading.Thread(target=heartbeat, daemon=True).start()

def sh(cmd, t=120):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=t)
        return (r.stdout + r.stderr).strip()
    except Exception as e:
        return f"ERR {e}"

print("== date ==", flush=True); print(sh('date -Is; uname -r'), flush=True)
print("== 5700 fix state (read-only) ==", flush=True)
print(sh('for f in 0000:07:00.0 0000:07:00.1; do echo "$f power/control=$(cat /sys/bus/pci/devices/$f/power/control 2>/dev/null)"; done'), flush=True)
print("== seed hipblaslt install layout ==", flush=True)
print(sh('find ~/hipblaslt-gfx1010-install -maxdepth 3 | head -60'), flush=True)
print("== seed libs ==", flush=True)
print(sh('find ~/hipblaslt-gfx1010-install -name "*.so*" | head -20'), flush=True)
print("== stage5 rocblas layout ==", flush=True)
print(sh('find ~/stage5-fp16-out2 -maxdepth 3 | head -60'), flush=True)
print("== stage5 libs ==", flush=True)
print(sh('find ~/stage5-fp16-out2 -name "librocblas*" -o -name "*.hsaco" | head -20'), flush=True)
print("== bench5700 ==", flush=True)
print(sh("find ~ -maxdepth 5 -name '*bench5700*' 2>/dev/null | head; ls ~/wave3* 2>/dev/null | head"), flush=True)
print("== hip device enumeration (recon read only) ==", flush=True)
print(sh("/opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Name:|Marketing Name:' | head -12"), flush=True)
print("RECON DONE", flush=True)
_stop = True
