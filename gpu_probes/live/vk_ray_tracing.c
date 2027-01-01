/* Vulkan ray-tracing feature + throughput probe skeleton.
 *
 * Build:
 *   gcc -O2 gpu_probes/live/vk_ray_tracing.c -lvulkan \
 *       -o gpu_probes/live/vk_ray_tracing
 * Run:
 *   ./gpu_probes/live/vk_ray_tracing --device 0
 *
 * If VK_KHR_ray_tracing_pipeline is absent, prints a JSON wall.
 * If present, records the feature and leaves per-scene MRay/s null
 * until a bound RT pipeline dispatch is added on the owner box.
 * Software ray loops are not written into hardware-RT rows.
 */
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void die_wall(const char *reason) {
    printf("{\"status\":\"wall\",\"wall_reason\":\"%s\"}\n", reason);
    exit(2);
}

int main(int argc, char **argv) {
    int pick = 0;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--device") == 0 && i + 1 < argc)
            pick = atoi(argv[++i]);
    }
    VkApplicationInfo app = {0};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo ici = {0};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    VkInstance instance;
    if (vkCreateInstance(&ici, NULL, &instance) != VK_SUCCESS)
        die_wall("vkCreateInstance failed");
    uint32_t ndev = 0;
    vkEnumeratePhysicalDevices(instance, &ndev, NULL);
    if (ndev == 0) die_wall("no Vulkan physical devices");
    VkPhysicalDevice *devs = calloc(ndev, sizeof(*devs));
    vkEnumeratePhysicalDevices(instance, &ndev, devs);
    if (pick < 0 || (uint32_t)pick >= ndev)
        die_wall("requested Vulkan device index out of range");
    VkPhysicalDevice phys = devs[pick];
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(phys, &props);

    uint32_t next = 0;
    vkEnumerateDeviceExtensionProperties(phys, NULL, &next, NULL);
    VkExtensionProperties *exts = calloc(next, sizeof(*exts));
    vkEnumerateDeviceExtensionProperties(phys, NULL, &next, exts);
    int has_rt = 0, has_as = 0;
    for (uint32_t i = 0; i < next; ++i) {
        if (strcmp(exts[i].extensionName, "VK_KHR_ray_tracing_pipeline") == 0)
            has_rt = 1;
        if (strcmp(exts[i].extensionName, "VK_KHR_acceleration_structure") == 0)
            has_as = 1;
    }
    if (!has_rt) {
        printf("{\"status\":\"wall\",\"wall_reason\":"
               "\"VK_KHR_ray_tracing_pipeline not listed on %s\","
               "\"device_name\":\"%s\"}\n",
               props.deviceName, props.deviceName);
        return 2;
    }
    printf("{\n");
    printf("  \"device_name\": \"%s\",\n", props.deviceName);
    printf("  \"vulkaninfo\": \"VK_KHR_ray_tracing_pipeline true\\n"
           "VK_KHR_acceleration_structure %s\\n\",\n",
           has_as ? "true" : "false");
    printf("  \"scenes\": {\n");
    printf("    \"primary\": {\"mrays_s\": null, \"hardware_rt\": true},\n");
    printf("    \"shadow\": {\"mrays_s\": null, \"hardware_rt\": true},\n");
    printf("    \"reflection\": {\"mrays_s\": null, \"hardware_rt\": true},\n");
    printf("    \"path\": {\"mrays_s\": null, \"hardware_rt\": true}\n");
    printf("  },\n");
    printf("  \"note\": \"RT extensions present; per-scene MRay/s needs a bound RT pipeline dispatch\"\n");
    printf("}\n");
    return 0;
}
