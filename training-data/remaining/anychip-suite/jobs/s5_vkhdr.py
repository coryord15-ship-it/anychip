import subprocess
def sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()
print(sh("grep -rn 'VkCooperativeMatrixPropertiesKHR' /usr/include/vulkan/*.h | head -5"))
print(sh("awk '/typedef struct VkCooperativeMatrixPropertiesKHR/,/VkCooperativeMatrixPropertiesKHR;/' /usr/include/vulkan/vulkan_core.h | head -20"))
print(sh("grep -n 'VK_COMPONENT_TYPE' /usr/include/vulkan/vulkan_core.h | head -20"))
print(sh("grep -n 'VK_KHR_COOPERATIVE_MATRIX_SPEC_VERSION\\|VK_HEADER_VERSION ' /usr/include/vulkan/vulkan_core.h | head -3"))
