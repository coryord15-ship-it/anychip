import subprocess
def sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()
print(sh("grep -rn '1000141000' /usr/include /opt/rocm-7.2.4/include ~/wave4-llama/src --include='*.h' 2>/dev/null | head -5"))
print(sh("grep -rn 'FLOAT8_E4M3' /usr/include/vulkan/vulkan_core.h ~/wave4-llama/src/third-party 2>/dev/null -r --include='*.h' | head -8"))
print(sh("find / -name 'vk.xml' 2>/dev/null | head -3"))
print(sh("grep -rn 'COMPONENT_TYPE.*= 1000' ~/wave4-llama/src --include='*.h' 2>/dev/null | head -8"))
