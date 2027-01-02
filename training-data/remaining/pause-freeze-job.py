#!/usr/bin/env python3
# PAUSE (freeze) Joe's production compute on this box. SIGSTOP only.
# Never kills/stops/cancels anything. Leaves wrappers, the agent, the
# download daemon, and ALL desktop apps untouched.
import os, sys, json, time, signal, glob
from datetime import datetime

def log(*a):
    print(*a, flush=True)

def cmdline(pid):
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            return f.read().replace(b"\x00", b" ").decode("utf-8", "replace").strip()
    except Exception:
        return ""

def comm(pid):
    try:
        with open(f"/proc/{pid}/comm") as f:
            return f.read().strip()
    except Exception:
        return ""

def pstate(pid):
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0]
    except Exception:
        return "?"

def ppid_of(pid):
    try:
        with open(f"/proc/{pid}/stat") as f:
            return int(f.read().rsplit(")", 1)[1].split()[1])
    except Exception:
        return 0

def pgid_of(pid):
    try:
        return os.getpgid(pid)
    except Exception:
        return 0

def ticks(pid):
    try:
        with open(f"/proc/{pid}/stat") as f:
            parts = f.read().rsplit(")", 1)[1].split()
        return int(parts[11]) + int(parts[12])  # utime + stime
    except Exception:
        return 0

def loadavg():
    try:
        with open("/proc/loadavg") as f:
            return f.read().strip()
    except Exception:
        return "?"

def gpu_busy():
    out = {}
    for card in sorted(glob.glob("/sys/class/drm/card[0-9]")):
        try:
            with open(os.path.join(card, "device/gpu_busy_percent")) as f:
                out[os.path.basename(card)] = int(f.read().strip())
        except Exception:
            pass
    return out

HZ = os.sysconf("SC_CLK_TCK")
MYPID = os.getpid()
# my own ancestor chain (job.py -> agent) must never be frozen
ancestors = set()
p = MYPID
while p and p > 1:
    ancestors.add(p)
    p = ppid_of(p)

log("PAUSE-FREEZE job starting", datetime.now().isoformat())
log("LOADAVG_BEFORE:", loadavg())
log("GPU_BUSY_BEFORE:", json.dumps(gpu_busy()))

# ---- enumerate all processes
procs = []
for d in glob.glob("/proc/[0-9]*"):
    pid = int(d.split("/")[-1])
    procs.append({"pid": pid, "ppid": ppid_of(pid), "pgid": pgid_of(pid),
                  "comm": comm(pid), "cmd": cmdline(pid), "state": pstate(pid)})
log("TOTAL_PROCS:", len(procs))

# ---- sample CPU of candidates before freeze (3s window)
def cpu_pct(pid, t0, dt):
    return 100.0 * (ticks(pid) - t0) / (HZ * dt)

cand = []
for pr in procs:
    c = pr["cmd"]
    cl = c.lower()
    base = pr["comm"].lower()
    prod, role = None, None
    if pr["pid"] in ancestors or pr["pid"] == MYPID:
        continue
    if "llama-server" in base or "llama-server" in cl or "llama_server" in cl:
        if "8081" in cl or "qwen3-vl" in cl or "vl" in base:
            prod, role = "qtip-eyes", "model-server"
        else:
            prod, role = "qtip", "model-server"
    elif "run-hands" in cl or "qtip-hands" in cl or "hands.py" in cl:
        prod, role = "moichido", "qtip-session-driver"
    elif base.startswith("blender"):
        if " -b " in (" " + c + " ") or "--background" in cl:
            if "moichido" in cl:
                prod, role = "moichido", "blender-render"
            elif "syophyte" in cl:
                prod, role = "syophyte", "blender-render"
        # blender without -b = Cory's GUI session -> never touched, noted below
    elif base.startswith("ffmpeg"):
        if "moichido" in cl:
            prod, role = "moichido", "encode"
        elif "syophyte" in cl:
            prod, role = "syophyte", "encode"
    elif ("moichido" in cl or "syophyte" in cl) and ("python" in base or base.startswith("bash") or base == "sh"):
        # detached production build/render scripts (e.g. M1-style detached builds)
        if "job.py" not in cl and "joe-link" not in cl:
            prod, role = ("moichido" if "moichido" in cl else "syophyte"), "production-script"
    if prod:
        cand.append({**pr, "production": prod, "role": role})

t0map = {c["pid"]: ticks(c["pid"]) for c in cand}
time.sleep(3)
for c in cand:
    c["cpu_pct_before"] = round(cpu_pct(c["pid"], t0map[c["pid"]], 3), 1)

log("CANDIDATES_TO_FREEZE:", len(cand))
for c in cand:
    log(f"  pid={c['pid']} pgid={c['pgid']} state={c['state']} cpu%={c['cpu_pct_before']} "
        f"prod={c['production']} role={c['role']} cmd={c['cmd'][:180]}")

# ---- things deliberately left running, for the record
left = []
for pr in procs:
    cl = pr["cmd"].lower()
    if pr["pid"] in ancestors:
        left.append({**pr, "reason": "agent/job-runner chain (heartbeat + watchdog live here)"})
    elif pr["comm"].lower().startswith("blender") and " -b " not in (" " + pr["cmd"] + " "):
        left.append({**pr, "reason": "Blender GUI (no -b) = Cory's desktop session - never touched"})
    elif "joe_link_dlm" in cl or "joe-link-dlm" in cl:
        left.append({**pr, "reason": "download-manager daemon - not production compute, idle"})
    elif "job.py" in cl:
        left.append({**pr, "reason": "agent job wrapper (heartbeat printer)"})
for l in left:
    log(f"LEFT_RUNNING pid={l['pid']} reason={l['reason']} cmd={l['cmd'][:140]}")

# ---- freeze
frozen = []
for c in cand:
    try:
        os.kill(c["pid"], signal.SIGSTOP)
        time.sleep(0.2)
        st = pstate(c["pid"])
        c["state_after"] = st
        c["frozen_ok"] = st in ("T", "t")
        log(f"SIGSTOP pid={c['pid']} -> state {st} ok={c['frozen_ok']}")
        frozen.append(c)
    except ProcessLookupError:
        log(f"SIGSTOP pid={c['pid']} -> process already gone, skipped")
    except Exception as e:
        log(f"SIGSTOP pid={c['pid']} -> ERROR {e}")

# ---- verify load drop over 20s
log("LOADAVG_JUST_AFTER:", loadavg())
t0map = {c["pid"]: ticks(c["pid"]) for c in frozen}
time.sleep(20)
after = {}
for c in frozen:
    after[c["pid"]] = round(cpu_pct(c["pid"], t0map[c["pid"]], 20), 2)
log("FROZEN_CPU_PCT_AFTER_20S:", json.dumps(after))
log("LOADAVG_AFTER:", loadavg())
log("GPU_BUSY_AFTER:", json.dumps(gpu_busy()))
for c in frozen:
    c["cpu_pct_after"] = after.get(c["pid"])
    c["state_final"] = pstate(c["pid"])

manifest = {
    "kind": "joe-link-pause-manifest",
    "created_at_box": datetime.now().isoformat(),
    "action": "SIGSTOP freeze (pause). Nothing killed, stopped, or unloaded.",
    "frozen": [{k: c.get(k) for k in ("pid", "pgid", "ppid", "comm", "cmd",
                                      "production", "role", "state_after",
                                      "cpu_pct_before", "cpu_pct_after")}
               for c in frozen],
    "left_running": [{"pid": l["pid"], "cmd": l["cmd"][:200], "reason": l["reason"]}
                     for l in left],
    "loadavg_before": loadavg(),
    "gpu_busy_before_note": "see job output lines GPU_BUSY_BEFORE/AFTER",
    "resume_procedure": (
        "On the box: for each pid in frozen[] (any order), run "
        "kill -CONT <pid> (or os.kill(pid, signal.SIGCONT) from python). "
        "Then verify /proc/<pid>/stat state is no longer T and the process "
        "resumes work. Q-tip's model stays loaded in VRAM throughout the "
        "pause; no reload needed. If a pid no longer exists at resume time, "
        "skip it - its parent job/session had already ended on its own."),
}
mpath = "~/PAUSE-MANIFEST.json"
try:
    with open(mpath, "w") as f:
        json.dump(manifest, f, indent=1)
    log("MANIFEST_WRITTEN:", mpath)
except Exception as e:
    log("MANIFEST_WRITE_ERROR:", e)
log("MANIFEST_JSON_BEGIN")
log(json.dumps(manifest))
log("MANIFEST_JSON_END")
log("PAUSE-FREEZE job done", datetime.now().isoformat())
