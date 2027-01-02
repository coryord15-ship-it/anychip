import os, subprocess, glob, sys, time
def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=120).stdout.strip()
    except Exception as e:
        return f"ERR {e}"
print("== mounts ==", flush=True)
print(sh("mount | grep -E 'ntfs|fuse' | head -20"), flush=True)
print(sh("ls /mnt/ 2>/dev/null"), flush=True)
print("== find models ==", flush=True)
print(sh("ls -d /mnt/*/models 2>/dev/null; ls /mnt/win-c/models 2>/dev/null; ls /mnt/win-project/models 2>/dev/null"), flush=True)
for pat in ["glimmer-1.5-hf", "*Glimmer*", "*Qwen4*", "*qwen*"]:
    print(pat, "->", sh(f"find /mnt -maxdepth 4 -iname '{pat}' 2>/dev/null | head -5"), flush=True)
print("== home dirs ==", flush=True)
print(sh("ls ~ | head -50"), flush=True)
print("== activation data search ==", flush=True)
print(sh("find ~ /mnt/win-project -maxdepth 3 \\( -iname '*activ*' -o -iname '*actdump*' -o -iname '*hidden*states*' \\) 2>/dev/null | head -20"), flush=True)
print("== venvs / tools ==", flush=True)
print(sh("ls -d ~/torch211-venv ~/wave4-llama-vk ~/wave4-llama* ~/hipblaslt-override ~/top5pick 2>/dev/null"), flush=True)
print(sh("python3 --version; ~/torch211-venv/bin/python -c 'import torch; print(torch.__version__)' 2>&1 | tail -1"), flush=True)
print(sh("which vulkaninfo glslangValidator 2>/dev/null; ls ~/wave4-llama-vk/build/bin 2>/dev/null | head"), flush=True)
print("RECON2 DONE", flush=True)
