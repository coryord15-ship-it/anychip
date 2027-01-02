#!/usr/bin/env python3
"""Box health sweep (coordinator, Dec 14 ~10:52 PM). Cory: 'the whole system
feels slow.' Snapshot load/top/GPU, hunt OUR pilot leftovers (scene-pilot
runner chains, stray blender/ffmpeg from the pilot run dirs), kill ONLY
those, re-snapshot, verify Q-tip answers. NEVER touch: joe-hands,
llama-server, firefox, gnome-shell/session processes."""
import json, os, re, signal, subprocess, time, urllib.request

def hb(m): print(f"[hb] {m}", flush=True)
def run(cmd, timeout=30):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.stdout
    except Exception as e:
        return f"<{cmd[0]} failed: {e}>"

def snapshot(tag):
    print(f"===== SNAPSHOT {tag} =====", flush=True)
    print(run(["uptime"]).strip(), flush=True)
    try:
        with open("/proc/loadavg") as f: print("LOADAVG " + f.read().strip(), flush=True)
    except Exception as e: print(f"loadavg read fail {e}", flush=True)
    print(run(["free", "-m"]), flush=True)
    print("--- TOP 15 BY CPU ---", flush=True)
    print(run(["bash", "-c", "ps -eo pid,ppid,pcpu,pmem,etime,comm,args --sort=-pcpu | head -16"]), flush=True)
    print("--- TOP 10 BY RAM ---", flush=True)
    print(run(["bash", "-c", "ps -eo pid,ppid,pcpu,pmem,etime,comm,args --sort=-pmem | head -11"]), flush=True)
    print("--- GPU PROCESSES (rocm-smi) ---", flush=True)
    print(run(["/opt/rocm/bin/rocm-smi", "--showpids"], timeout=30), flush=True)
    print(run(["/opt/rocm/bin/rocm-smi", "--showuse", "--showmeminfo", "vram"], timeout=30), flush=True)

def candidates():
    """Our pilot leftovers only: anything whose cmdline references the
    scene-pilot run dirs or our runner scripts, plus stray blender/ffmpeg
    processes not owned by the live desktop session tree."""
    out = run(["bash", "-c", "ps -eo pid,ppid,etime,args"])
    hits = []
    for line in out.splitlines()[1:]:
        parts = line.strip().split(None, 3)
        if len(parts) < 4: continue
        pid, ppid, etime, args = int(parts[0]), int(parts[1]), parts[2], parts[3]
        if pid == os.getpid(): continue
        if "scene-pilot" in args or "pilot_runner" in args or "desktop_runner" in args:
            hits.append((pid, ppid, etime, args))
    return hits

PROTECT = ("llama-server", "joe-hands", "firefox", "gnome-shell", "gnome-terminal-server",
           "Xorg", "Xwayland", "pipewire", "wireplumber", "submit", "joe-link")

def main():
    hb("box-sweep start")
    snapshot("BEFORE")
    hits = candidates()
    print("=== PILOT-LEFTOVER CANDIDATES ===", flush=True)
    for h in hits: print(h, flush=True)
    killed = []
    for pid, ppid, etime, args in hits:
        if any(p in args for p in PROTECT):
            print(f"SKIP protected {pid}: {args[:100]}", flush=True); continue
        try:
            os.kill(pid, signal.SIGTERM); killed.append(pid)
            print(f"SIGTERM {pid}: {args[:100]}", flush=True)
        except ProcessLookupError:
            print(f"already gone {pid}", flush=True)
        except Exception as e:
            print(f"kill {pid} failed: {e}", flush=True)
    time.sleep(5)
    for pid in killed:
        try:
            os.kill(pid, 0)
            os.kill(pid, signal.SIGKILL); print(f"SIGKILL {pid}", flush=True)
        except ProcessLookupError:
            pass
        except Exception:
            pass
    # stray blender/ffmpeg not tied to scene-pilot paths: report only, do not kill blind
    strays = run(["bash", "-c", "ps -eo pid,ppid,pcpu,etime,args | grep -E 'blender|ffmpeg' | grep -v grep"])
    print("=== BLENDER/FFMPEG PROCESSES (report) ===\n" + strays, flush=True)
    snapshot("AFTER")
    # Q-tip final verify (the health1 job owns any reload; here just verify)
    try:
        with urllib.request.urlopen("http://127.0.0.1:8080/health", timeout=5) as r:
            print(f"QTIP_HEALTH={r.status}", flush=True)
        payload = json.dumps({"prompt": "The capital of France is", "n_predict": 8,
                              "temperature": 0.0, "cache_prompt": False}).encode()
        req = urllib.request.Request("http://127.0.0.1:8080/completion", data=payload,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as r:
            j = json.loads(r.read().decode(errors="replace"))
            print(f"QTIP_COMPLETION content={(j.get('content') or '').strip()!r}", flush=True)
    except Exception as e:
        print(f"QTIP_VERIFY_FAIL {type(e).__name__}: {e}", flush=True)
    print("RESULT=SWEEP_DONE", flush=True)

if __name__ == "__main__":
    main()
