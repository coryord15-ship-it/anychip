import subprocess
def run(c, t=60):
    try:
        r = subprocess.run(c, shell=True, capture_output=True, text=True, timeout=t)
        return (r.stdout + r.stderr).strip()
    except Exception as e:
        return "ERR " + str(e)
print("[hb] locate start")
print("GGUF_IN_VULKAN_COMPARE\n" + run("grep -rhoE '[^ \\\"]*\\.gguf' ~/vulkan-compare/ 2>/dev/null | sort -u | head -20"))
print("GGUF_HOME_MAXDEPTH5\n" + run("find ~ -maxdepth 5 -iname '*.gguf' 2>/dev/null | head -30", 120))
print("NVME_STAGE", run("ls /mnt/nvme-stage/ 2>/dev/null | head; find /mnt/nvme-stage -maxdepth 3 -iname '*.gguf' 2>/dev/null | head", 60))
print("[hb] locate done")
