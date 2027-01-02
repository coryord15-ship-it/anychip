import subprocess

def sh(cmd, t=90):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=t).stdout.strip()
    except Exception as e:
        return f"ERR {e}"

def p(*a):
    print(*a, flush=True)

D = "/mnt/nvme-stage"
for t in ["llama-loyal", "llamacpp-vulkan-current", "llama-28867", "bisect30039"]:
    p(f"== {t} ==", sh(f"ls {D}/tools/{t}/ 2>/dev/null | head -15; ls {D}/tools/{t}/build/bin 2>/dev/null | head -20"))
p("== glimmer shadow dir ==", sh(f"ls -la {D}/our-exl3/doors/glimmer/shadow/ | head -40"))
p("== door3 parts ==", sh(f"ls {D}/our-exl3/doors/shadow/parts/ | head -10; ls {D}/our-exl3/doors/shadow/parts/ | wc -l"))
p("== build tools ==", sh("which cmake ninja git gcc g++ 2>/dev/null; cmake --version 2>/dev/null | head -1"))
p("== net ==", sh("curl -sI --max-time 10 https://github.com 2>&1 | head -2", 30))
p("== home llama ==", sh("find ~ -maxdepth 5 -iname '*llama*' -not -path '*venv*' 2>/dev/null | head -15", 60))
p("== pip gguf ==", sh("~/torch211-venv/bin/pip list 2>/dev/null | grep -iE 'gguf|safetensors|numpy' ", 60))
p("RECON4_DONE")
