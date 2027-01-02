# disk-check-v20: read-only probe. Reads the on-disk agent
# file (two levels up from this job's folder) and prints its
# VERSION line + sha256 + size, so the deploy can fail closed
# before any restart is attempted. Touches nothing.
import hashlib
import os
import re

JOB_DIR = os.getcwd()
AGENT_DIR = os.path.dirname(os.path.dirname(JOB_DIR))
AGENT_PY = os.path.join(AGENT_DIR, "joe-link.py")

print("=== DISK CHECK v2.0 ===", flush=True)
print("agent file: %s" % AGENT_PY, flush=True)
with open(AGENT_PY, "rb") as f:
    data = f.read()
print("size: %d bytes" % len(data), flush=True)
print("sha256: %s" % hashlib.sha256(data).hexdigest(), flush=True)
m = re.search(rb'VERSION\s*=\s*"([^"]+)"', data[:200000])
print("VERSION: %s" % (m.group(1).decode() if m else None),
      flush=True)
print("=== DISK CHECK DONE ===", flush=True)
