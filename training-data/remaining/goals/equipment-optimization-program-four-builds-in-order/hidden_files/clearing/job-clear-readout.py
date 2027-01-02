import os, sys
jid = sys.argv[1] if len(sys.argv) > 1 else ""
# job scripts run with no argv from the agent; the target id is baked in below instead
TARGET = "20261214-103610-opt-clear-patch2"
p = f"~/joe-link/jobs/{TARGET}/output.txt"
print("READING", p, os.path.exists(p))
if os.path.exists(p):
    print(open(p, errors="replace").read()[-6000:])
src = open("~/joe-link/joe-link-linux.py").read()
print("SRC_LEN_NOW", len(src), "tabHip", src.count("tabHip"), "tabSurvey", src.count("tabSurvey"))
print("[done] readout")
import time; print("HOLD", flush=True); time.sleep(30)
