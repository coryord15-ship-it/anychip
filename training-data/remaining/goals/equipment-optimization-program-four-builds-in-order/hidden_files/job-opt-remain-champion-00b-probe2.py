import subprocess
SRC="~/joe-link/joe-link-linux.py"
src=open(SRC).read(); lines=src.splitlines()
print("SRC_LEN",len(src))
for i,l in enumerate(lines):
    if "if key not in" in l: print(f"KEYLINE {i}: {l[:600]}")
    if 'id="tabOpt' in l: print(f"TABBAR {i}: {l[:2500]}")
    if "OPTKEYS" in l or "OPTLABELS" in l: print(f"OPT {i}: {l[:800]}")
    if "tabOptMigraphx" in l or "pageOptMigraphx" in l or "optmigraphx" in l: print(f"MGX {i}: {l[:500]}")
def run(c,t=60):
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t); return (r.stdout+r.stderr).strip()
print(run("ls -la ~/src/llama.cpp/build-hip-mgr/bin/llama-bench ~/src/llama.cpp/build-hip-mgr/bin/llama-cli; ls ~/joe-link/opt-migraphx-phases.json; md5sum ~/joe-link/opt-migraphx-phases.json"))
print("[done] probe2")
import time; print("HOLD",flush=True); time.sleep(15)
