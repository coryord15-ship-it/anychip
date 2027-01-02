# Recon 4: check the Joe Link queue ledger + agent sources for a standing
# Q-tip load template (read-only).
import json, os, re

BASE = r"D:\Dropbox\Dropbox\joe-link"
out = {}

def grep_file(path, needles, ctx=0):
    try:
        t = open(path, errors="ignore").read()
    except Exception as e:
        return f"ERR {e}"
    res = []
    for i, ln in enumerate(t.splitlines()):
        if any(n in ln for n in needles):
            res.append(ln.strip()[:500])
    return res[:20]

out["queue_json_moe"] = grep_file(os.path.join(BASE, "queue.json"),
                                  ["n-cpu-moe", "n_cpu_moe", "override-tensor"])
out["agent_moe"] = grep_file(os.path.join(BASE, "joe-link.py"),
                             ["n-cpu-moe", "n_cpu_moe", "override-tensor", "moe"])
out["resources_moe"] = grep_file(os.path.join(BASE, "resources_server.py"),
                                 ["n-cpu-moe", "n_cpu_moe", "override-tensor", "moe"])

# Any file at the joe-link root (not jobs/) whose name suggests a template
try:
    out["joe_link_root"] = sorted(os.listdir(BASE))
except Exception as e:
    out["joe_link_root"] = f"ERR {e}"

print("RESULT " + json.dumps(out))
