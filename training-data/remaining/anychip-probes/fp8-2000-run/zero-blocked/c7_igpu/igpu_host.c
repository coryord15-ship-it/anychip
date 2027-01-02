/* C7 — iGPU vehicle host: FP16 GEMM on the Vulkan lane (zero-blocked).
 * Enumerates devices, runs the FP16 GEMM self-check on the chosen device,
 * then a short timing loop (the #1876 ceiling probe shape). The device
 * NAME is printed from the driver — the run proves which silicon it hit.
 * Usage: ./igpu_host [device_index] [size]   (defaults: list-only if no
 * index given is wrong — default index 0, size 256; on the campaign PC,
 * pass the index whose name is the integrated 'AMD Radeon Graphics'.)
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <vulkan/vulkan.h>
#define CK(x) do { VkResult r = (x); if (r != VK_SUCCESS) { \
    fprintf(stderr, "VK fail %d line %d\n", r, __LINE__); exit(1); } } while (0)

typedef struct { VkDevice dev; VkPhysicalDevice phys; VkQueue q; uint32_t qfam; VkCommandPool pool; } Ctx;
typedef struct { VkBuffer buf; VkDeviceMemory mem; void *ptr; VkDeviceSize size; } Buf;
static uint32_t find_mem(VkPhysicalDevice p, uint32_t tb, VkMemoryPropertyFlags w) {
    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(p, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
        if ((tb & (1u << i)) && (mp.memoryTypes[i].propertyFlags & w) == w) return i;
    exit(1);
}
static Buf mkbuf(Ctx *c, VkDeviceSize sz) {
    Buf b; b.size = sz;
    VkBufferCreateInfo bi = { .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = sz,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, .sharingMode = VK_SHARING_MODE_EXCLUSIVE };
    CK(vkCreateBuffer(c->dev, &bi, NULL, &b.buf));
    VkMemoryRequirements mr; vkGetBufferMemoryRequirements(c->dev, b.buf, &mr);
    VkMemoryAllocateInfo ai = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size,
        .memoryTypeIndex = find_mem(c->phys, mr.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) };
    CK(vkAllocateMemory(c->dev, &ai, NULL, &b.mem));
    CK(vkBindBufferMemory(c->dev, b.buf, b.mem, 0));
    CK(vkMapMemory(c->dev, b.mem, 0, sz, 0, &b.ptr));
    return b;
}
static double now_s(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9; }

int main(int argc, char **argv) { 
    int want = argc > 1 ? atoi(argv[1]) : 0;
    int S = argc > 2 ? atoi(argv[2]) : 256;
    VkApplicationInfo app = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_1 };
    VkInstanceCreateInfo ici = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app };
    VkInstance inst; CK(vkCreateInstance(&ici, NULL, &inst));
    uint32_t nd = 0; CK(vkEnumeratePhysicalDevices(inst, &nd, NULL));
    VkPhysicalDevice *ds = calloc(nd, sizeof *ds); CK(vkEnumeratePhysicalDevices(inst, &nd, ds));
    for (uint32_t i = 0; i < nd; i++) {
        VkPhysicalDeviceProperties pr; vkGetPhysicalDeviceProperties(ds[i], &pr);
        printf("  [%u] %s%s\n", i, pr.deviceName, (int)i == want ? "  <- selected" : "");
    }
    Ctx c = { 0 }; c.phys = ds[want];
    uint32_t nq = 0; vkGetPhysicalDeviceQueueFamilyProperties(c.phys, &nq, NULL);
    VkQueueFamilyProperties *qf = calloc(nq, sizeof *qf);
    vkGetPhysicalDeviceQueueFamilyProperties(c.phys, &nq, qf);
    for (uint32_t i = 0; i < nq; i++) if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { c.qfam = i; break; }
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = { .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = c.qfam, .queueCount = 1, .pQueuePriorities = &prio };
    /* float16 arithmetic + 16-bit storage: KHR feature structs (core 1.2
       under these names on the loader headers this builds against). */
    VkPhysicalDevice16BitStorageFeatures s16 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES,
        .storageBuffer16BitAccess = VK_TRUE };
    VkPhysicalDeviceShaderFloat16Int8Features sf16 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES,
        .shaderFloat16 = VK_TRUE, .pNext = &s16 };
    VkDeviceCreateInfo dci = { .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci, .pNext = &sf16 };
    CK(vkCreateDevice(c.phys, &dci, NULL, &c.dev));
    vkGetDeviceQueue(c.dev, c.qfam, 0, &c.q);
    VkCommandPoolCreateInfo cpi = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = c.qfam };
    CK(vkCreateCommandPool(c.dev, &cpi, NULL, &c.pool));

    int M = S, N = S, K = S;
    Buf ba = mkbuf(&c, (VkDeviceSize)M * K * 2);
    Buf bb = mkbuf(&c, (VkDeviceSize)K * N * 2);
    Buf bc = mkbuf(&c, (VkDeviceSize)M * N * 4), bp = mkbuf(&c, 12);
    uint16_t *A = ba.ptr, *B = bb.ptr;
    srand(7);
    for (int i = 0; i < M * K; i++) { float v = sinf(i * 0.01f) * 0.5f; /* to fp16 bits via float */
        uint32_t u; float f = v; memcpy(&u, &f, 4);
        int e = ((u >> 23) & 0xFF) - 112; uint32_t m = (u >> 13) & 0x3FF;
        A[i] = (uint16_t)(((u >> 16) & 0x8000) | ((e < 0 ? 0 : e > 31 ? 31 : e) << 10) | m); }
    for (int i = 0; i < K * N; i++) { float v = cosf(i * 0.013f) * 0.5f;
        uint32_t u; memcpy(&u, &v, 4);
        int e = ((u >> 23) & 0xFF) - 112; uint32_t m = (u >> 13) & 0x3FF;
        B[i] = (uint16_t)(((u >> 16) & 0x8000) | ((e < 0 ? 0 : e > 31 ? 31 : e) << 10) | m); }
    uint32_t *pp = bp.ptr; pp[0] = M; pp[1] = N; pp[2] = K;
    /* pipeline */
    VkDescriptorSetLayoutBinding binds[4];
    for (int i = 0; i < 4; i++) { binds[i].binding = i; binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        binds[i].descriptorCount = 1; binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT; }
    VkDescriptorSetLayoutCreateInfo dli = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 4, .pBindings = binds };
    VkDescriptorSetLayout dsl; CK(vkCreateDescriptorSetLayout(c.dev, &dli, NULL, &dsl));
    VkPipelineLayoutCreateInfo pli = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1, .pSetLayouts = &dsl };
    VkPipelineLayout lay; CK(vkCreatePipelineLayout(c.dev, &pli, NULL, &lay));
    VkDescriptorPoolSize psz = { .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 4 };
    VkDescriptorPoolCreateInfo dpi = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .poolSizeCount = 1, .pPoolSizes = &psz, .maxSets = 1 };
    VkDescriptorPool pool; CK(vkCreateDescriptorPool(c.dev, &dpi, NULL, &pool));
    VkDescriptorSetAllocateInfo dai = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = pool, .descriptorSetCount = 1, .pSetLayouts = &dsl };
    VkDescriptorSet dset; CK(vkAllocateDescriptorSets(c.dev, &dai, &dset));
    Buf set[4] = { ba, bb, bc, bp };
    VkWriteDescriptorSet wr[4]; VkDescriptorBufferInfo in[4];
    for (int i = 0; i < 4; i++) { in[i].buffer = set[i].buf; in[i].range = set[i].size;
        wr[i] = (VkWriteDescriptorSet){ .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dset,
            .dstBinding = i, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .pBufferInfo = &in[i] }; }
    vkUpdateDescriptorSets(c.dev, 4, wr, 0, NULL);
    FILE *f = fopen("igpu_fp16_gemm.spv", "rb"); if (!f) { fprintf(stderr, "no spv\n"); return 1; }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    uint32_t *code = malloc(n); if (fread(code, 1, n, f) != (size_t)n) return 1; fclose(f);
    VkShaderModuleCreateInfo smi = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = n, .pCode = code };
    VkShaderModule sm; CK(vkCreateShaderModule(c.dev, &smi, NULL, &sm));
    VkComputePipelineCreateInfo cp = { .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                   .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = sm, .pName = "main" }, .layout = lay };
    VkPipeline pipe; CK(vkCreateComputePipelines(c.dev, NULL, 1, &cp, NULL, &pipe));
    VkCommandBufferAllocateInfo cai = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = c.pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1 };
    VkCommandBuffer cmd; CK(vkAllocateCommandBuffers(c.dev, &cai, &cmd));
    VkCommandBufferBeginInfo bgi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    CK(vkBeginCommandBuffer(cmd, &bgi));
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, lay, 0, 1, &dset, 0, NULL);
    vkCmdDispatch(cmd, (N + 15) / 16, (M + 15) / 16, 1);
    CK(vkEndCommandBuffer(cmd));
    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd };
    CK(vkQueueSubmit(c.q, 1, &si, NULL)); CK(vkQueueWaitIdle(c.q));
    float *out = bc.ptr; double maxerr = 0;
    for (int t = 0; t < 64; t++) {
        int r = (t * 37) % M, col = (t * 53) % N; double acc = 0;
        for (int k = 0; k < K; k++) {
            /* our generator wrote values via the same bit path; recompute from bits: */
            uint16_t ha = A[r * K + k], hb = B[k * N + col];
            int ea = ((ha >> 10) & 0x1F), eb = ((hb >> 10) & 0x1F);
            double va = (1.0 + (ha & 0x3FF) / 1024.0) * ldexp(1.0, ea - 15) * ((ha & 0x8000) ? -1 : 1);
            double vb = (1.0 + (hb & 0x3FF) / 1024.0) * ldexp(1.0, eb - 15) * ((hb & 0x8000) ? -1 : 1);
            if (ea == 0) va = ((ha & 0x3FF) / 1024.0) * ldexp(1.0, -14) * ((ha & 0x8000) ? -1 : 1);
            if (eb == 0) vb = ((hb & 0x3FF) / 1024.0) * ldexp(1.0, -14) * ((hb & 0x8000) ? -1 : 1);
            acc += va * vb;
        }
        double e = fabs(out[r * N + col] - acc); if (e > maxerr) maxerr = e;
    }
    printf("FP16 GEMM %dx%dx%d: max err (64 samples) %.4g -> %s\n", M, N, K, maxerr, maxerr < 0.05 ? "PASS" : "FAIL");
    /* timing loop */
    double t0 = now_s(); int reps = 20;
    for (int i = 0; i < reps; i++) { CK(vkQueueSubmit(c.q, 1, &si, NULL)); CK(vkQueueWaitIdle(c.q)); }
    double dt = (now_s() - t0) / reps;
    printf("timing: %.3f ms/dispatch -> %.2f GFLOP/s (one-submit-at-a-time; ceiling probe shape)\n",
           dt * 1000, 2.0 * M * N * K / dt / 1e9);
    return maxerr < 0.05 ? 0 : 1;
}
