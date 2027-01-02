# ==== Leg-2 verification 3: read probe2 server logs verbatim.
import ctypes, json, os

try:
    _k = ctypes.windll.kernel32
    _k.SetPriorityClass(_k.GetCurrentProcess(), 0x00004000)
except Exception:
    pass

WORK = r"D:\tools\hot-expert-leg2"


def result_line(kind, rec):
    print("RESULT " + json.dumps({"kind": kind, **rec},
                                 separators=(",", ":")), flush=True)


for arm in ("stock",):
    path = os.path.join(WORK, f"probe2-{arm}-server.log")
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        lines = f.read().splitlines()
    ovr = [ln for ln in lines if "overridden" in ln]
    probes = {}
    for probe in ("blk.0.ffn_gate_exps", "blk.2.ffn_gate_exps",
                  "blk.6.ffn_gate_exps", "blk.29.ffn_gate_exps",
                  "blk.19.ffn_gate_exps", "blk.20.ffn_gate_exps"):
        hit = [ln.strip() for ln in ovr if probe in ln]
        probes[probe] = hit[0][-100:] if hit else None
    bufs = [ln.strip() for ln in lines if "model buffer size" in ln]
    off = [ln.strip() for ln in lines if "offloaded" in ln]
    result_line("v3", {"arm": arm, "n_overridden": len(ovr),
                       "sample_overridden": ovr[0].strip()[-130:]
                       if ovr else None,
                       "probes": probes,
                       "buffer_lines": bufs, "offloaded": off})
print("=== HOT-EXPERT-LEG2-VERIFY3 DONE (status=done) ===", flush=True)
