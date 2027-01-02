import subprocess, os, json, glob
def run(c, t=60):
    try:
        r=subprocess.run(c, shell=True, capture_output=True, text=True, timeout=t)
        return (r.stdout+r.stderr).strip()
    except Exception as e: return "ERR "+str(e)
print("[hb] probe start")
print("PING_SELF", run("curl -s http://127.0.0.1:8799/ping | head -c 300"))
src=open("~/joe-link/joe-link-linux.py").read()
for needle in ["tabOptVulkan","pageOptVulkan","optvulkan","opt-vulkan","VULKAN COMPARISON","OPTKEYS","OPTLABELS","tabOptChampion","qtip","opt-qtip"]:
    print("PAGE_SRC", needle, src.count(needle))
i=src.find("OPTKEYS"); print("OPTKEYS_CTX", src[i-50:i+200] if i>=0 else "none")
i=src.find("if key not in"); print("KEYWL_CTX", src[i-20:i+260] if i>=0 else "none")
print("BINARIES", run("ls -la ~/src/llama.cpp/build-hip-mgr/bin/ | grep -E 'server|bench|cli'"))
print("MODEL", run("ls -la ~/q1/models/qwen4-35b-a3b/"))
print("OVERRIDE", run("ls ~/hipblaslt-override/ ; ls ~/hipblaslt-override/library | head"))
print("LLAMA_PROCS", run("pgrep -af llama || echo none"))
print("PORT8080", run("ss -tlnp 2>/dev/null | grep -E ':8080|:8081' || echo free"))
print("PHASES_FILES", run("ls -la ~/joe-link/opt-*-phases.json"))
print("GPU", run("rocm-smi --showproductname 2>/dev/null | head -20; cat /sys/class/drm/card*/device/power/control 2>/dev/null"))
print("[hb] probe done")
