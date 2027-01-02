import os, subprocess
q="/mnt/nvme-stage/auth-work/phase2/qwen4-q8_0-F4-X1.gguf"
if os.path.exists(q): os.remove(q); print("deleted F4-X1 Q8_0")
print(subprocess.run("df -h /mnt/nvme-stage | tail -1", shell=True, capture_output=True, text=True).stdout)
print("=== done ===")
