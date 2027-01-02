#!/usr/bin/env python3
import subprocess
def run(c,t=120):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t); return (r.stdout+r.stderr).strip()
    except Exception as e: return f"ERR {e}"
print(run("cat ~/hunt-libs/canary.cpp; echo ===FLAGS===; grep -rn 'canary' ~/hunt-libs/*.log 2>/dev/null | head -3; ls -la ~/hunt-libs/canary; /opt/rocm/bin/roc-obj-ls ~/hunt-libs/canary 2>/dev/null | head; echo ===ST2===; /opt/rocm/bin/roc-obj-ls /tmp/st2 2>/dev/null | head"))
print("[done] canarysrc")
