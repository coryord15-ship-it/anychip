import subprocess, os
OUT="~/vulkan-compare"; os.makedirs(OUT, exist_ok=True)
SRC="~/joe-link/joe-link-linux.py"
src=open(SRC).read(); lines=src.splitlines()
buf=[]
buf.append(f"SRC_LEN {len(src)} LINES {len(lines)}")
NEEDLES=["if key not in","tabOpt","pageOpt","OPTKEYS","OPTLABELS","champion","tabJobs","tabMon"]
for i,l in enumerate(lines):
    for n in NEEDLES:
        if n in l: buf.append(f"LINE {i}: {l[:900]}"); break
for i,l in enumerate(lines):
    if 'id="tabOpt' in l or 'id="tabJobs"' in l: buf.append(f"TABBAR {i}: {l[:3000]}")
for i,l in enumerate(lines):
    if "function show(" in l:
        for j in range(i,min(i+70,len(lines))): buf.append(f"SHOW {j}: {lines[j][:700]}")
        break
def run(c,t=300):
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t); return (r.stdout+r.stderr).strip()
for title,cmd in [
 ("phases","ls -la ~/joe-link/opt-*-phases.json"),
 ("llama","cd ~/src/llama.cpp && git log --oneline -1; git status --porcelain | head; ls -d build*/ 2>/dev/null; for d in build*/; do echo $d; ls $d/bin 2>/dev/null | grep -E 'llama-(bench|cli)' | head -4; done"),
 ("models","find ~ -iname '*.gguf' 2>/dev/null | grep -iE '0\\.5b|3b|qwen2' | head -30"),
 ("vulkan","which vulkaninfo glslc glslangValidator cmake ninja g++; vulkaninfo --summary 2>&1 | head -80"),
 ("mesa","dpkg -l | grep -iE 'mesa-vulkan|libvulkan|vulkan-tools' | head; ls /usr/share/vulkan/icd.d/; ls /usr/lib/x86_64-linux-gnu/libvulkan* 2>/dev/null; apt list --installed 2>/dev/null | grep -i mesa | head"),
 ("pci","lspci | grep -iE 'vga|display|3d'"),
]:
    buf.append(f"=== {title} ==="); buf.append(run(cmd))
open(OUT+"/probe.txt","w").write("\n".join(buf))
print("WROTE probe.txt chars", len("\n".join(buf)))
print("[done] probe2")
import time; print("HOLD",flush=True); time.sleep(15)
