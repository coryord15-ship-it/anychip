import os, subprocess, sys, glob, json

def sh(cmd, t=30):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=t).stdout.strip()
    except Exception as e:
        return f"ERR {e}"

def p(*a):
    print(*a, flush=True)

p("== uname ==", sh("uname -a"))
p("== mounts ==", sh("mount | grep -E 'win|ntfs' || echo none"))
p("== ls /mnt ==", sh("ls /mnt/ 2>/dev/null"))
for d in ["/mnt/win-c", "/mnt/win-project"]:
    p(f"== {d} ==", sh(f"ls {d}/ 2>/dev/null | head -30"))
p("== models win-c ==", sh("ls /mnt/win-c/models/llm/ 2>/dev/null; ls /mnt/win-c/models/ 2>/dev/null | head"))
p("== glimmer hf ==", sh("ls /mnt/win-c/models/glimmer-1.5-hf/ 2>/dev/null | head -30"))
p("== home dirs ==", sh("ls ~/ | head -40"))
p("== rocm validation dir ==", sh("ls ~/rocm-pr16616-nt-validation-20261230/ 2>/dev/null | head -40"))
p("== llama builds ==", sh("ls -d ~/llama.cpp* /opt/llama* ~/builds/* 2>/dev/null; find ~ -maxdepth 3 -name 'llama-server' -o -maxdepth 3 -name 'llama-bench' -o -maxdepth 3 -name 'llama-perplexity' 2>/dev/null | head"))
p("== gguf find ==", sh("find /mnt/win-c/models ~/ -maxdepth 4 -name '*.gguf' 2>/dev/null | head -30", 60))
p("== glimmer/shard dirs ==", sh("find ~ /mnt/win-c -maxdepth 4 -iname '*glimmer*' -o -maxdepth 4 -iname '*shard*' 2>/dev/null | grep -v Permission | head -40", 60))
p("== torch venv ==", sh("~/torch211-venv/bin/python -c 'import torch; print(torch.__version__)' 2>&1 | head -2", 60))
p("== rocm ==", sh("ls /opt/rocm/bin/ | head; /opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Name:|Marketing' | head -12", 60))
p("== stacks ==", sh("ls ~/rocm-pr16616-nt-validation-20261230/install-base2 ~/rocm-pr16616-nt-validation-20261230/install-pr2 2>/dev/null | head"))
p("== mem ==", sh("free -g | head -2; df -h ~ /mnt/win-c 2>/dev/null | tail -3"))
p("== vulkan ==", sh("which vulkaninfo glslangValidator 2>/dev/null; ls /usr/share/vulkan/icd.d/ 2>/dev/null"))
p("== sudo ==", sh("sudo -n true 2>&1 && echo sudo-nopass-ok || echo sudo-needs-pass"))
p("RECON_DONE")
