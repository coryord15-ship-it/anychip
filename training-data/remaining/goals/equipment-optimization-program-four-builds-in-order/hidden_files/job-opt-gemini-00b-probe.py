import subprocess, os
GEN = "~/pullback-gemini-paste"
BLENDER = "~/blender-4.0.2-linux-x64/blender"
probe = os.path.join(GEN, "cwd_probe.py")
open(probe, "w").write("import os\nprint('BLENDER_INTERNAL_CWD', os.getcwd())\n")
def go(args, label):
    p = subprocess.Popen(args, cwd=GEN, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    out = p.communicate()[0]
    keep = [ln for ln in out.splitlines() if "CWD" in ln or "OSError" in ln or "could not be opened" in ln]
    print(label, "rc", p.returncode, "|", " ;; ".join(keep) if keep else "(no marker lines)", flush=True)
go([BLENDER, "-b", "--python", "cwd_probe.py"], "RELATIVE")
go([BLENDER, "-b", "--python", probe], "ABSOLUTE")
os.remove(probe)
print("[done] gemini-blender-cwd-probe")
