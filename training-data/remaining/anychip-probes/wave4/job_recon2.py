import subprocess

def sh(cmd, t=60):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=t).stdout.strip()
    except Exception as e:
        return f"ERR {e}"

def p(*a):
    print(*a, flush=True)

for d in ["/mnt/nvme-stage", "/mnt/q1-project", "/mnt/q1-win", "/mnt/windows", "/mnt/d", "/media/cory/Content"]:
    p(f"== {d} ==", sh(f"ls {d}/ 2>/dev/null | head -25"))
p("== find models dirs ==", sh("find /mnt /media/cory -maxdepth 3 -type d -name models 2>/dev/null | head", 90))
p("== find llama-server ==", sh("find ~ /mnt /media/cory -maxdepth 6 -name 'llama-server' -type f 2>/dev/null | head", 120))
p("== find llama.cpp dirs ==", sh("find ~ /mnt /media/cory -maxdepth 4 -type d -name 'llama.cpp*' 2>/dev/null | head", 120))
p("== find gguf deep ==", sh("find /mnt /media/cory -maxdepth 5 -name '*.gguf' 2>/dev/null | head -40", 120))
p("RECON2_DONE")
