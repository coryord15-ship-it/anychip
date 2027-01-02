import subprocess

def sh(cmd, t=90):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=t).stdout.strip()
    except Exception as e:
        return f"ERR {e}"

def p(*a):
    print(*a, flush=True)

D = "/mnt/nvme-stage"
p("== models ==", sh(f"ls {D}/models/ {D}/models/llm/ 2>/dev/null"))
p("== models/llm deep ==", sh(f"find {D}/models/llm -maxdepth 3 2>/dev/null | head -30"))
p("== doors ==", sh(f"ls -la {D}/our-exl3/doors/ {D}/our-exl3/doors/glimmer/ {D}/our-exl3/doors/shadow/ 2>/dev/null"))
p("== codebook ==", sh(f"find {D}/our-exl3 -maxdepth 4 \\( -iname '*codebook*' -o -iname '*trellis*' -o -iname '*.npz' \\) 2>/dev/null | head -20"))
p("== glimmer hf ==", sh(f"ls {D}/models/glimmer-1.5-hf 2>/dev/null | head; find {D}/models -maxdepth 2 -iname '*glimmer*' 2>/dev/null"))
p("== tools ==", sh(f"ls {D}/tools/ | head -40"))
p("== llama bins ==", sh("find /mnt/nvme-stage/tools ~ -maxdepth 6 -type f \\( -name 'llama-server' -o -name 'llama-bench' -o -name 'llama-perplexity' -o -name 'llama-cli' \\) 2>/dev/null | head -20", 120))
p("== hot-expert ==", sh(f"ls {D}/tools/hot-expert-run/ 2>/dev/null | head -20"))
p("RECON3_DONE")
