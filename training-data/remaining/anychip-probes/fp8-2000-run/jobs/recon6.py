import subprocess
def sh(cmd, t=120):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=t)
        return (r.stdout + r.stderr).strip()
    except Exception as e:
        return f"ERR {e}"
print("== llama.cpp source trees ==", flush=True)
print(sh("find ~ /mnt/nvme-stage/Joe -maxdepth 3 -name 'llama.cpp' -o -maxdepth 3 -name 'ggml.h' 2>/dev/null | head; ls ~/wave4-llama/ | head -20"), flush=True)
print(sh("find ~/wave4-llama ~/wave4-llama-vk -maxdepth 2 -type d 2>/dev/null | head -20"), flush=True)
print("== glimmer config ==", flush=True)
print(sh("cat /mnt/nvme-stage/models/glimmer-1.5-hf/config.json"), flush=True)
print("RECON6 DONE", flush=True)
