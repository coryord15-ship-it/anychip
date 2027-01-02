import subprocess
SRC="~/joe-link/joe-link-linux.py"
src=open(SRC).read(); lines=src.splitlines()
print("SRC_LEN",len(src),"LINES",len(lines))
NEEDLES=["if key not in","tabOpt","pageOpt","OPTKEYS","OPTLABELS","champion","vulkan","tabJobs","tabMon"]
for i,l in enumerate(lines):
    for n in NEEDLES:
        if n in l: print(f"LINE {i}: {l[:900]}"); break
for i,l in enumerate(lines):
    if 'id="tabOpt' in l or 'id="tabJobs"' in l: print(f"TABBAR {i}: {l[:3000]}")
for i,l in enumerate(lines):
    if "function show(" in l:
        for j in range(i,min(i+70,len(lines))): print(f"SHOW {j}: {lines[j][:700]}")
        break
def run(c,t=300):
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t); return (r.stdout+r.stderr).strip()
print("=== phases ==="); print(run("ls -la ~/joe-link/opt-*-phases.json"))
print("=== ping ==="); print(run("curl -s http://127.0.0.1:8799/ping; echo"))
print("=== llama source ==="); print(run("cd ~/src/llama.cpp && git log --oneline -1; git status --porcelain | head; ls -d build*/ 2>/dev/null; for d in build*/; do echo $d; ls $d/bin 2>/dev/null | grep -E 'llama-(bench|cli)' | head -4; done"))
print("=== models 0.5B / 3B ==="); print(run("find ~ ~/.lmstudio/models -iname '*qwen2.5*0.5b*' -o -iname '*qwen2.5*3b*' 2>/dev/null | head -30; echo ---; ls ~/models 2>/dev/null; find ~ -maxdepth 4 -iname '*.gguf' 2>/dev/null | grep -iE '0\\.5b|3b' | head -20"))
print("=== vulkan stack ==="); print(run("which vulkaninfo glslc glslangValidator cmake ninja g++ 2>&1; vulkaninfo --summary 2>&1 | head -60"))
print("=== mesa ==="); print(run("dpkg -l | grep -iE 'mesa|vulkan' | head -20; ls /usr/share/vulkan/icd.d/ 2>/dev/null; cat /usr/share/vulkan/icd.d/*radeon* 2>/dev/null | head -5; glxinfo -B 2>/dev/null | head; ls /usr/lib/x86_64-linux-gnu/libvulkan* 2>/dev/null"))
print("=== gpu pci / power ==="); print(run("lspci | grep -iE 'vga|display'; for d in /sys/bus/pci/devices/0000:07:00.0 /sys/bus/pci/devices/0000:07:00.1; do echo $d $(cat $d/power/control 2>/dev/null); done; pgrep -af llama | head"))
print("[done] vulkan-probe")
import time; print("HOLD",flush=True); time.sleep(20)
