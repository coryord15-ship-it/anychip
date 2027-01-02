# ==== Fetch card 14's server logs + harness results JSON from the PC.
import glob
import json
import os
import re

AGENT_DIR = r"D:\Dropbox\Dropbox\joe-link"
JOB_DIR = os.path.join(AGENT_DIR, "jobs",
                       "20261226-101832-anychip-resident-split-qwen4")

rp = os.path.join(AGENT_DIR, "anychip-results-resident-split.json")
with open(rp, "r", encoding="utf-8") as fh:
    res = json.load(fh)
# trim bulky text fields for transport; timings stay whole
for cfg in res.get("configs", []):
    for g in cfg.get("generations", []):
        g["text"] = (g.get("text") or "")[:80]
    if "deep_context" in cfg:
        cfg["deep_context"]["text"] = \
            (cfg["deep_context"].get("text") or "")[:80]
print("HARNESS_RESULTS_JSON_BEGIN", flush=True)
print(json.dumps(res), flush=True)
print("HARNESS_RESULTS_JSON_END", flush=True)

KEYS = ("buffer size", "model size", "tensor split", "offload",
        "kv cache", "compute buffer", "graph splits", "n_cpu_moe",
        "cpu_moe", "moe", "vram", "allocat", "splits", "devices")
for logp in sorted(glob.glob(os.path.join(JOB_DIR,
                                          "resident-*-server.log"))):
    print(f"LOGFILE {os.path.basename(logp)} "
          f"SIZE {os.path.getsize(logp)}", flush=True)
    seen = set()
    with open(logp, "r", encoding="utf-8", errors="replace") as fh:
        for ln in fh:
            low = ln.lower()
            if any(k in low for k in KEYS):
                s = ln.strip()[:250]
                if s and s not in seen:
                    seen.add(s)
                    print("LOG " + s, flush=True)
print("=== FETCH-RESIDENT-LOGS DONE (status=done) ===", flush=True)
