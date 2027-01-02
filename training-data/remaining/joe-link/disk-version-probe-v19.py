# disk-version-probe-v19: read-only probe for the v1.9
# agent deployment. Reads the agent file ON DISK beside
# the agent (not the running agent's in-memory version)
# and prints its VERSION line, size, and SHA-256 so the
# deploy can fail closed if Dropbox sync has not landed
# the new file yet. Touches nothing.
import hashlib
import os
import re
import sys

JOB_DIR = os.getcwd()
AGENT_DIR = os.path.dirname(os.path.dirname(JOB_DIR))
AGENT_PY = os.path.join(AGENT_DIR, "joe-link.py")


def main():
    print("=== DISK VERSION PROBE (deploy v1.9) ===", flush=True)
    print("agent file: %s" % AGENT_PY, flush=True)
    try:
        with open(AGENT_PY, "rb") as f:
            data = f.read()
    except OSError as e:
        print("READ FAILED: %r" % (e,), flush=True)
        return 1
    m = re.search(rb'VERSION\s*=\s*"([^"]+)"', data[:200000])
    print("disk VERSION: %s" % (m.group(1).decode() if m else None),
          flush=True)
    print("disk size: %d" % len(data), flush=True)
    print("disk sha256: %s" % hashlib.sha256(data).hexdigest(),
          flush=True)
    print("=== PROBE DONE ===", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
