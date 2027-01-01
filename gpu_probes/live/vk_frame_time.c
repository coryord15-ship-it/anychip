/* Frame-time series from repeated Vulkan queue submits.
 *
 * Build:
 *   gcc -O2 gpu_probes/live/vk_frame_time.c -lvulkan \
 *       -o gpu_probes/live/vk_frame_time
 * Run:
 *   ./gpu_probes/live/vk_frame_time --device 0 --frames 1000
 *
 * Prints JSON with per-cause series in milliseconds. The Python
 * harness scores nearest-rank p50/p99/p99.9. First-frame cost is
 * recorded under shader_compile; later frames under steady.
 */
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

static void die_wall(const char *reason) {
    printf("{\"status\":\"wall\",\"wall_reason\":\"%s\"}\n", reason);
    exit(2);
}

int main(int argc, char **argv) {
    int pick = 0;
    int frames = 1000;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--device") == 0 && i + 1 < argc)
            pick = atoi(argv[++i]);
        else if (strcmp(argv[i], "--frames") == 0 && i + 1 < argc)
            frames = atoi(argv[++i]);
    }
    if (frames < 10) frames = 10;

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

    uint32_t nq = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, NULL);
    VkQueueFamilyProperties *qprops = calloc(nq, sizeof(*qprops));
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, qprops);
    int qfam = -1;
    for (uint32_t i = 0; i < nq; ++i) {
        if (qprops[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) { qfam = (int)i; break; }
    }
    if (qfam < 0) die_wall("no graphics queue family");

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {0};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = (uint32_t)qfam;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci = {0};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    VkDevice device;
    if (vkCreateDevice(phys, &dci, NULL, &device) != VK_SUCCESS)
        die_wall("vkCreateDevice failed");
    VkQueue queue;
    vkGetDeviceQueue(device, (uint32_t)qfam, 0, &queue);

    VkQueryPoolCreateInfo qpci = {0};
    qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpci.queryCount = 2;
    VkQueryPool pool;
    if (vkCreateQueryPool(device, &qpci, NULL, &pool) != VK_SUCCESS)
        die_wall("timestamp query pool not available");

    VkCommandPoolCreateInfo cpci = {0};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.queueFamilyIndex = (uint32_t)qfam;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VkCommandPool cmdpool;
    vkCreateCommandPool(device, &cpci, NULL, &cmdpool);
    VkCommandBufferAllocateInfo cbai = {0};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = cmdpool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cmd;
    vkAllocateCommandBuffers(device, &cbai, &cmd);

    double *steady = calloc((size_t)frames, sizeof(double));
    double first_ms = 0.0;
    double period_ns = (double)props.limits.timestampPeriod;

    for (int f = 0; f < frames; ++f) {
        VkCommandBufferBeginInfo begin = {0};
        begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        vkResetCommandBuffer(cmd, 0);
        vkBeginCommandBuffer(cmd, &begin);
        vkCmdResetQueryPool(cmd, pool, 0, 2);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, pool, 0);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, pool, 1);
        vkEndCommandBuffer(cmd);
        VkSubmitInfo si = {0};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        if (vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS)
            die_wall("vkQueueSubmit failed");
        vkQueueWaitIdle(queue);
        uint64_t ts[2] = {0, 0};
        if (vkGetQueryPoolResults(device, pool, 0, 2, sizeof(ts), ts,
                                  sizeof(uint64_t),
                                  VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT)
            != VK_SUCCESS)
            die_wall("timestamp query readback failed");
        double ms = ((double)(ts[1] - ts[0]) * period_ns) / 1.0e6;
        if (f == 0) first_ms = ms;
        else steady[f - 1] = ms;
    }

    printf("{\n  \"device_name\": \"%s\",\n", props.deviceName);
    printf("  \"series\": {\n");
    printf("    \"shader_compile\": [%.17g],\n", first_ms);
    printf("    \"steady\": [");
    for (int i = 0; i < frames - 1; ++i) {
        printf("%.17g%s", steady[i], (i + 1 == frames - 1) ? "" : ",");
    }
    printf("],\n");
    /* Paging and clock-change series need an explicit working-set /
     * clock-step run on the owner box; empty arrays stay unmeasured. */
    printf("    \"paging\": [],\n");
    printf("    \"clock_change\": []\n");
    printf("  }\n}\n");
    free(steady);
    return 0;
}
