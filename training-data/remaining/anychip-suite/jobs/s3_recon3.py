import subprocess
def sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=60)
    return r.stdout + r.stderr
print(sh("ls ~/fp8-2000-run-zb/; echo ---C1---; ls ~/fp8-2000-run-zb/c1_vulkan/; echo ---C7---; ls ~/fp8-2000-run-zb/c7_igpu/; echo ---GGUF2---; ls /mnt/nvme-stage/models/llm/unsloth/Qwen4-35B-A3B-GGUF/"), flush=True)
