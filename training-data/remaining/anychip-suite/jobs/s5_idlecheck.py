import subprocess
def sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()
print("llama/qtip processes:")
print(sh("pgrep -af 'llama|lm-studio|LM Studio' | head -5; echo ---"))
print("gpu processes:")
print(sh("rocm-smi --showpids 2>/dev/null | tail -4"))
print("gpu use:")
print(sh("rocm-smi --showuse 2>/dev/null | grep -i 'gpu use' | head -3"))
print("power cap hwmon7 (340 = restored):")
print(sh("cat /sys/class/hwmon/hwmon7/power1_cap"))
