#!/usr/bin/env python3
"""Lane 4 job01: artifact inventory + tensor-class map.
- flip step0 running -> done/failed
- disk free, mounts (win-c?), auth-work tree with sizes, authkit location/state,
  llama builds, stock UD-Q4_K_M GGUF presence
- GGUF tensor list parsed from the stock file (pure-python GGUF header parser)
  and classified: attention / delta-net / shared expert / hyper-connection /
  routed experts / other; counts per class printed.
No writes except the phases json flip. No model loads."""
import json, os, struct, subprocess, time
os.nice(10); os.environ.setdefault("OMP_NUM_THREADS", "8")
PH = "~/joe-link/hunt-trunk-phases.json"
def out(s=""): print(s, flush=True)
def flip(i, state, note):
    try:
        d = json.load(open(PH)); d["items"][i]["state"] = state; d["items"][i]["note"] = note
        d["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S"); json.dump(d, open(PH, "w"), indent=1)
    except Exception as e: out(f"FLIP FAIL {e}")
def run(cmd, timeout=600):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"
flip(0, "running", "Inventory job running: disk, mounts, auth-work artifacts, authkit, stock GGUF tensor map.")
out("[hb] job01 start " + time.strftime("%H:%M:%S"))
rc, o = run("df -h / /home /mnt/nvme-stage 2>/dev/null; echo ---; ls /mnt/; echo ---; mount | grep -E 'win-c|nvme-stage' ; echo ---; ls -la ~/ | head -n 60")
out("DISK/MOUNTS/HOME:\n" + o[:4000])
rc, o = run("ls -la /mnt/nvme-stage/ 2>/dev/null; echo ===; du -sh /mnt/nvme-stage/auth-work/* 2>/dev/null; echo ===; ls -laR /mnt/nvme-stage/auth-work/phase2 2>/dev/null | head -n 120")
out("AUTH-WORK:\n" + o[:5000])
rc, o = run("find /mnt/nvme-stage ~ -maxdepth 4 -name 'authkit*' 2>/dev/null; echo ===; find /mnt/nvme-stage ~ -maxdepth 3 -type d -name 'build-hip*' 2>/dev/null; echo ===; ls /mnt/nvme-stage/auth-work/ 2>/dev/null")
out("AUTHKIT/BUILDS:\n" + o[:3000])
rc, o = run("find /mnt/win-c -maxdepth 6 -iname '*Qwen3.5-35B*' -o -maxdepth 6 -iname '*35B-A3B*' 2>/dev/null | head; echo ===; find /mnt/nvme-stage ~ -maxdepth 5 -iname '*.gguf' 2>/dev/null | head -n 40; echo ===; ls -la /mnt/win-c/ 2>/dev/null | head")
out("GGUF SEARCH:\n" + o[:4000])
out("[hb] inventory part 1 done " + time.strftime("%H:%M:%S"))
print("JOB01 PART1 DONE", flush=True)
