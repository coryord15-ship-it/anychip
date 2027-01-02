import subprocess
def sh(cmd, t=120):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=t).stdout.strip()
    except Exception as e:
        return f"ERR {e}"
print("== glimmer shards ==", flush=True)
print(sh("ls -la /mnt/nvme-stage/models/glimmer-1.5-hf/ | head -30"), flush=True)
print("== qwen4 files ==", flush=True)
print(sh("ls -la /mnt/nvme-stage/models/llm/unsloth/Qwen4-35B-A3B-GGUF/ /mnt/nvme-stage/models/work/auth-phase2/ 2>/dev/null"), flush=True)
print("== wave4-llama build ==", flush=True)
print(sh("ls ~/wave4-llama/build/bin 2>/dev/null | head -20; ls ~/wave4-llama/gguf-py 2>/dev/null | head -3"), flush=True)
print("== python pkgs ==", flush=True)
print(sh("~/torch211-venv/bin/pip list 2>/dev/null | grep -iE 'transformers|safetensors|exllama|triton|numpy|gguf'"), flush=True)
print(sh("ls -d ~/exllamav2* ~/*/exllamav2 2>/dev/null; find ~ -maxdepth 2 -iname '*exllama*' 2>/dev/null | head -3"), flush=True)
print("== vulkan fp8 ext ==", flush=True)
print(sh("vulkaninfo 2>/dev/null | grep -iE 'float8|shader_float' | head -10"), flush=True)
print("== disk/ram ==", flush=True)
print(sh("df -h /mnt/nvme-stage ~ | tail -3; free -g | head -2; nproc"), flush=True)
print("RECON4 DONE", flush=True)
