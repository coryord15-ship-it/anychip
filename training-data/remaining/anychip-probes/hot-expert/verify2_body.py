# ==== Leg-2 verification 2: placement proof from server logs.
# Dump load_tensors / buffer / offload lines from stock + pooled
# round-1 logs. No model load.
import ctypes, json, os, re

try:
    _k = ctypes.windll.kernel32
    _k.SetPriorityClass(_k.GetCurrentProcess(), 0x00004000)
except Exception:
    pass

WORK = r"D:\tools\hot-expert-leg2"


def result_line(kind, rec):
    print("RESULT " + json.dumps({"kind": kind, **rec},
                                 separators=(",", ":")), flush=True)


for arm in ("stock", "pooled", "heat-math"):
    path = os.path.join(WORK, f"leg2-{arm}-r1-server.log")
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        lines = f.read().splitlines()
    hits = [ln for ln in lines if re.search(
        r"load_tensors|buffer|offload|Vulkan0|CPU_Mapped|sched_reserve",
        ln) and "unused tensor" not in ln]
    result_line("loglines", {"arm": arm, "n_lines": len(lines),
                             "hits": hits[:30]})
print("=== HOT-EXPERT-LEG2-VERIFY2 DONE (status=done) ===", flush=True)
