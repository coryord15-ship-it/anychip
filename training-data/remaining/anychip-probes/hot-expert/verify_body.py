# ==== Leg-2 verification: read server logs on the PC.
# (a) why did the cache arm exit? (b) per-arm model buffer sizes
# (placement proof). No model load.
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


def grep_log(path, pats, tail=0):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            lines = f.read().splitlines()
    except Exception as exc:
        return [f"<unreadable: {exc}>"]
    if tail:
        return lines[-tail:]
    return [ln for ln in lines
            if any(re.search(p, ln, re.I) for p in pats)]


result_line("cache_log_tail",
            {"lines": grep_log(os.path.join(
                WORK, "leg2-cache-r1-server.log"), None, tail=25)})

PATS = [r"buffer size", r"offload", r"moe", r"tensor.*override",
        r"model size", r"allocat"]
for arm in ("stock", "pooled", "heat-coding"):
    result_line("arm_log", {"arm": arm, "lines": grep_log(
        os.path.join(WORK, f"leg2-{arm}-r1-server.log"), PATS)[:40]})
print("=== HOT-EXPERT-LEG2-VERIFY DONE (status=done) ===", flush=True)
