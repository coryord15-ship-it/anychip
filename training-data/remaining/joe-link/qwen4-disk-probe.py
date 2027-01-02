#!/usr/bin/env python3
# qwen4-disk-probe.py -- Joe Link job (runs on Cory's PC)
# Read-only: is the Qwen4 download actually writing files?
# Lists every file under the Qwen4 model folder with sizes, plus the
# total, plus free space on C:. Changes nothing.

import os
import shutil
import sys

HOME = os.path.expanduser("~")
MODELS = os.path.join(HOME, ".lmstudio", "models")


def main():
    print("=== QWEN4 DISK PROBE ===", flush=True)
    found = []
    for root, _dirs, files in os.walk(MODELS):
        if "qwen4" in root.lower():
            for f in files:
                p = os.path.join(root, f)
                try:
                    found.append((p, os.path.getsize(p)))
                except OSError:
                    pass
    if not found:
        print("no qwen4 files on disk yet", flush=True)
    total = 0
    for p, sz in sorted(found):
        total += sz
        print("%.3f GB  %s" % (sz / 1e9, p), flush=True)
    print("total qwen4 on disk: %.3f GB" % (total / 1e9), flush=True)
    u = shutil.disk_usage("C:\\")
    print("C: free %.1f GB" % (u.free / 1e9), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
