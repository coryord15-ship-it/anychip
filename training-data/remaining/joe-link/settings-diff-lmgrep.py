# settings-diff-lmgrep.py -- grep LM Studio's own settings
# files for load knobs LM does not log (flash, batch, mmap,
# KV cache type). Read-only. ASCII only.
import os
import re
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = r"~\.lmstudio"
PAT = re.compile(
    r"flash|batch|mmap|cachetype|cache_type|kv|offload|"
    r"thread|numa|mlock|contextlength", re.I)

count = 0
for root, dirs, files in os.walk(ROOT):
    # skip model weights and huge trees
    parts = root.split(os.sep)
    if "models" in parts or "server-logs" in parts:
        dirs[:] = []
        continue
    for f in files:
        if not f.endswith((".json", ".yaml", ".yml", ".toml")):
            continue
        p = os.path.join(root, f)
        try:
            if os.path.getsize(p) > 2_000_000:
                continue
            with open(p, "r", errors="replace") as fh:
                for ln, line in enumerate(fh, 1):
                    if PAT.search(line):
                        print(f"{p}:{ln}: {line.strip()[:220]}",
                              flush=True)
                        count += 1
                        if count > 120:
                            print("... (cap)", flush=True)
                            sys.exit(0)
        except OSError:
            continue
print(f"({count} matches)", flush=True)
print("LMGREP DONE", flush=True)
