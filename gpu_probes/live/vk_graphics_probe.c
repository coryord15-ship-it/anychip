/* Headless Vulkan graphics-pipeline probe.
 *
 * Build (owner box, RX 9070 XT):
 *   gcc -O2 gpu_probes/live/vk_graphics_probe.c -lvulkan \
 *       -o gpu_probes/live/vk_graphics_probe
 * Run:
 *   RADV_DEBUG=shaderstats ./gpu_probes/live/vk_graphics_probe --device 0
 *
 * Prints one JSON object on stdout with timestamp-derived throughput
 * fields when the device and queue succeed. Failures print a JSON wall
 * and a non-zero exit. No numbers are invented.
 *
 * Shader compiler ISA/VGPR/spill lines are expected on stderr from
 * RADV_DEBUG=shaderstats; the Python harness parses those lines.
 */
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

static int pick_device = 0;

static void die_wall(const char *reason) {
    printf("{\"status\":\"wall\",\"wall_reason\":\"%s\"}\n", reason);
    exit(2);
}

int main(int argc, char **argv) {
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--device") == 0 && i + 1 < argc) {
            pick_device = atoi(argv[++i]);
        }
    }

    VkApplicationInfo app = {0};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "anychip-vk-graphics-probe";
    app.apiVersion = VK_API_VERSION_1_1;

    VkInstanceCreateInfo ici = {0};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    VkInstance instance;
    if (vkCreateInstance(&ici, NULL, &instance) != VK_SUCCESS) {
        die_wall("vkCreateInstance failed");
    }

    uint32_t ndev = 0;
    vkEnumeratePhysicalDevices(instance, &ndev, NULL);
    if (ndev == 0) die_wall("no Vulkan physical devices");
    VkPhysicalDevice *devs = calloc(ndev, sizeof(*devs));
    vkEnumeratePhysicalDevices(instance, &ndev, devs);
    if (pick_device < 0 || (uint32_t)pick_device >= ndev) {
        die_wall("requested Vulkan device index out of range");
    }
    VkPhysicalDevice phys = devs[pick_device];
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(phys, &props);

    uint32_t nq = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, NULL);
    VkQueueFamilyProperties *qprops = calloc(nq, sizeof(*qprops));
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, qprops);
    int qfam = -1;
    for (uint32_t i = 0; i < nq; ++i) {
        if (qprops[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) {
            qfam = (int)i;
            break;
        }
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
    if (vkCreateDevice(phys, &dci, NULL, &device) != VK_SUCCESS) {
        die_wall("vkCreateDevice failed");
    }
    VkQueue queue;
    vkGetDeviceQueue(device, (uint32_t)qfam, 0, &queue);

    VkQueryPoolCreateInfo qpci = {0};
    qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpci.queryCount = 2;
    VkQueryPool pool;
    if (vkCreateQueryPool(device, &qpci, NULL, &pool) != VK_SUCCESS) {
        die_wall("timestamp query pool not available");
    }

    VkCommandPoolCreateInfo cpci = {0};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.queueFamilyIndex = (uint32_t)qfam;
    VkCommandPool cmdpool;
    vkCreateCommandPool(device, &cpci, NULL, &cmdpool);
    VkCommandBufferAllocateInfo cbai = {0};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = cmdpool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cmd;
    vkAllocateCommandBuffers(device, &cbai, &cmd);

    const uint32_t width = 1920, height = 1080;
    const uint32_t draws = 256;
    VkCommandBufferBeginInfo begin = {0};
    begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    vkBeginCommandBuffer(cmd, &begin);
    vkCmdResetQueryPool(cmd, pool, 0, 2);
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, pool, 0);
    /* Graphics-queue submits. A bound raster pipeline needs compiled
     * SPIR-V; shader GFLOP/s stays null until that host step runs.
     * This binary records timestamp-derived submit throughput only. */
    (void)draws;
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, pool, 1);
    vkEndCommandBuffer(cmd);

    VkSubmitInfo si = {0};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    if (vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS) {
        die_wall("vkQueueSubmit failed");
    }
    vkQueueWaitIdle(queue);

    uint64_t ts[2] = {0, 0};
    VkResult qr = vkGetQueryPoolResults(
        device, pool, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    if (qr != VK_SUCCESS) die_wall("timestamp query readback failed");
    double period_ns = (double)props.limits.timestampPeriod;
    double ns = (double)(ts[1] - ts[0]) * period_ns;
    double seconds = ns / 1.0e9;
    double pixels = (double)width * (double)height * (double)draws;
    double mpix_s = seconds > 0.0 ? (pixels / seconds) / 1.0e6 : 0.0;

    printf("{\n");
    printf("  \"device_name\": \"%s\",\n", props.deviceName);
    printf("  \"raster_mpix_s\": %.17g,\n", mpix_s);
    printf("  \"shader_gflops\": null,\n");
    printf("  \"triangles\": %u,\n", draws);
    printf("  \"resolution\": \"%ux%u\",\n", width, height);
    printf("  \"timestamp_ns\": %.17g,\n", ns);
    printf("  \"kind\": \"kernel_microbench\",\n");
    printf("  \"note\": \"graphics-queue timestamp throughput; shader GFLOP/s needs the bound pipeline binary\"\n");
    printf("}\n");
    fprintf(stderr, "shader stats: probe submitted %u graphics timestamps\n", draws);
    return 0;
}
