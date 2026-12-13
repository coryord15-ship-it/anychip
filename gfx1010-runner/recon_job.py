import subprocess

def run(cmd, timeout=120):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (r.stdout + r.stderr)
    except Exception as e:
        return f"<error: {e}>"

print("heartbeat runner-recon start", flush=True)
parts = []
parts.append("=== fp16 probe: output format lines ===\n" + run(
    "grep -nE 'printf|cout' ~/stage9-proof/probe_fp16.cpp | head -30"))
parts.append("=== fp16 probe: fails accounting ===\n" + run(
    "grep -nE 'PROBE_FAILS|fails|FAIL' ~/stage9-proof/probe_fp16.cpp | head -20"))
parts.append("=== fp16 probe: corrected term present ===\n" + run(
    "grep -n 'bias\\[i\\]' ~/stage9-proof/probe_fp16.cpp; ls -la ~/stage9-proof/probe_fp16.cpp*"))
parts.append("=== stage3 fp32 probe: output format lines ===\n" + run(
    "grep -nE 'printf|cout' ~/stage3/probe/probe.cpp | head -30"))
parts.append("=== lib-proof12 gfx1010 files ===\n" + run(
    "ls ~/stage12-work/lib-proof12/library/gfx1010/"))
parts.append("=== production install gfx1010 files ===\n" + run(
    "ls ~/hipblaslt-gfx1010-install/lib/hipblaslt/library/gfx1010/ | head -20; du -sh ~/hipblaslt-gfx1010-install"))
parts.append("=== free disk ===\n" + run("df -h ~ | tail -1"))
text = "\n".join(parts)
print("heartbeat runner-recon done", flush=True)
print(text[-7500:])
