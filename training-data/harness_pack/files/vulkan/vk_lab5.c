/* vk_lab.c - battery session 3 C1 lab host (Vulkan FP8 directed variants).
 * Modes:
 *   gemm <spv> <M> <N> <K> <reps> <push:0|1> <dump|-> [combine] [misalign B]
 *        [reqsub N]
 *     bindings: 0 A codes(packed), 1 B codes(packed), 2 LUT float[256],
 *     3 C out float[M*N], 4 params {M,N,K,sA,sB} (or push constants).
 *     Codes are generated deterministically (LCG) host-side.
 *     Prints one "DISP ms" line per timed dispatch (after 3 warmups),
 *     plus SETUP lines. combine: all buffers carved from one allocation
 *     at minStorageBufferOffsetAlignment-aligned offsets. misalign:
 *     add B extra bytes to binding-1's offset (usage-error probe).
 *   convert <spv> <in.bin f32[]> <out.bin>
 *     fp8_convert.comp bindings (7). out.bin: codes packed u32[],
 *     then roundtrip f32[], then abserr f32[].
 *   cold <spv> <cachefile|-> <prewarm:0|1>
 *     phase timings for a 256^3 gemm pipeline: instance, device,
 *     module, pipeline create, first dispatch, second, steady median.
 * Device: first whose name contains "9070" (argv override DEVNAME env).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <vulkan/vulkan.h>
#define CK(x) do { VkResult r = (x); if (r != VK_SUCCESS) { \
    fprintf(stderr, "VKFAIL %d line %d\n", r, __LINE__); exit(2); } } while (0)

static double now_ms(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec * 1e-6; }

typedef struct { VkDevice dev; VkPhysicalDevice phys; VkQueue q; uint32_t qfam;
                 VkCommandPool pool; } Ctx;
typedef struct { VkBuffer buf; VkDeviceMemory mem; void *ptr; VkDeviceSize size, off; } Buf;

static uint32_t find_mem(VkPhysicalDevice p, uint32_t tb, VkMemoryPropertyFlags w) {
    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(p, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
        if ((tb & (1u << i)) && (mp.memoryTypes[i].propertyFlags & w) == w) return i;
    fprintf(stderr, "no memory type\n"); exit(2);
}
static Ctx mkctx(const char **exts, int nexts, void *dev_pnext) {
    Ctx c; memset(&c, 0, sizeof c);
    VkApplicationInfo app = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .apiVersion = VK_API_VERSION_1_3 };
    VkInstanceCreateInfo ici = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app };
    VkInstance inst; CK(vkCreateInstance(&ici, NULL, &inst));
    uint32_t nd = 0; CK(vkEnumeratePhysicalDevices(inst, &nd, NULL));
    VkPhysicalDevice *ds = calloc(nd, sizeof *ds);
    CK(vkEnumeratePhysicalDevices(inst, &nd, ds));
    const char *want = getenv("DEVNAME"); if (!want) want = "9070";
    c.phys = ds[0];
    for (uint32_t i = 0; i < nd; i++) {
        VkPhysicalDeviceProperties pr; vkGetPhysicalDeviceProperties(ds[i], &pr);
        printf("DEV %u %s\n", i, pr.deviceName);
        if (strstr(pr.deviceName, want)) c.phys = ds[i];
    }
    VkPhysicalDeviceProperties pr; vkGetPhysicalDeviceProperties(c.phys, &pr);
    printf("USING %s\n", pr.deviceName);
    uint32_t nq = 0; vkGetPhysicalDeviceQueueFamilyProperties(c.phys, &nq, NULL);
    VkQueueFamilyProperties *qf = calloc(nq, sizeof *qf);
    vkGetPhysicalDeviceQueueFamilyProperties(c.phys, &nq, qf);
    for (uint32_t i = 0; i < nq; i++)
        if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { c.qfam = i; break; }
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = { .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = c.qfam, .queueCount = 1, .pQueuePriorities = &prio };
    VkDeviceCreateInfo dci = { .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci,
        .enabledExtensionCount = nexts, .ppEnabledExtensionNames = exts,
        .pNext = dev_pnext };
    CK(vkCreateDevice(c.phys, &dci, NULL, &c.dev));
    vkGetDeviceQueue(c.dev, c.qfam, 0, &c.q);
    VkCommandPoolCreateInfo cpi = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .queueFamilyIndex = c.qfam };
    CK(vkCreateCommandPool(c.dev, &cpi, NULL, &c.pool));
    return c;
}
static Buf mkbuf(Ctx *c, VkDeviceSize sz) {
    Buf b; b.size = sz; b.off = 0;
    VkBufferCreateInfo bi = { .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = sz,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, .sharingMode = VK_SHARING_MODE_EXCLUSIVE };
    CK(vkCreateBuffer(c->dev, &bi, NULL, &b.buf));
    VkMemoryRequirements mr; vkGetBufferMemoryRequirements(c->dev, b.buf, &mr);
    VkMemoryAllocateInfo ai = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = mr.size, .memoryTypeIndex = find_mem(c->phys, mr.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) };
    CK(vkAllocateMemory(c->dev, &ai, NULL, &b.mem));
    CK(vkBindBufferMemory(c->dev, b.buf, b.mem, 0));
    CK(vkMapMemory(c->dev, b.mem, 0, sz, 0, &b.ptr));
    memset(b.ptr, 0, sz);
    return b;
}
static uint32_t *load_spv(const char *path, long *n) {
    FILE *f = fopen(path, "rb"); if (!f) { fprintf(stderr, "no spv %s\n", path); exit(2); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    uint32_t *code = malloc(*n);
    if (fread(code, 1, *n, f) != (size_t)*n) exit(2);
    fclose(f); return code;
}
static float e4m3fn_decode(int code) {
    int s = (code & 0x80) ? -1 : 1, e = (code >> 3) & 0xF, m = code & 0x7;
    if (e == 0xF && m == 0x7) return NAN;
    if (e == 0) return s * (m / 8.0f) * powf(2, -6);
    return s * (1.0f + m / 8.0f) * powf(2, e - 7);
}
static VkPipeline mkpipe(Ctx *c, const char *spv, VkPipelineLayout lay,
                         VkPipelineCache cache, int reqsub) {
    long n; uint32_t *code = load_spv(spv, &n);
    VkShaderModuleCreateInfo smi = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = n, .pCode = code };
    VkShaderModule sm; CK(vkCreateShaderModule(c->dev, &smi, NULL, &sm));
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rsz = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
        .requiredSubgroupSize = (uint32_t)reqsub };
    VkComputePipelineCreateInfo cp = { .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                   .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = sm, .pName = "main",
                   .pNext = reqsub ? &rsz : NULL },
        .layout = lay };
    VkPipeline pipe;
    VkResult r = vkCreateComputePipelines(c->dev, cache, 1, &cp, NULL, &pipe);
    if (r != VK_SUCCESS) { printf("PIPEFAIL %d\n", r); exit(3); }
    return pipe;
}
/* record + submit + wait one dispatch; returns wall ms */
static double dispatch(Ctx *c, VkPipeline pipe, VkPipelineLayout lay,
                       VkDescriptorSet ds, uint32_t gx, uint32_t gy,
                       const void *push, uint32_t pushsz) {
    VkCommandBufferAllocateInfo cai = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = c->pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1 };
    VkCommandBuffer cmd; CK(vkAllocateCommandBuffers(c->dev, &cai, &cmd));
    VkCommandBufferBeginInfo bgi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    CK(vkBeginCommandBuffer(cmd, &bgi));
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    if (ds) vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, lay, 0, 1, &ds, 0, NULL);
    if (push) vkCmdPushConstants(cmd, lay, VK_SHADER_STAGE_COMPUTE_BIT, 0, pushsz, push);
    vkCmdDispatch(cmd, gx, gy, 1);
    CK(vkEndCommandBuffer(cmd));
    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1, .pCommandBuffers = &cmd };
    double t0 = now_ms();
    CK(vkQueueSubmit(c->q, 1, &si, NULL)); CK(vkQueueWaitIdle(c->q));
    double dt = now_ms() - t0;
    vkFreeCommandBuffers(c->dev, c->pool, 1, &cmd);
    return dt;
}
static VkDescriptorSetLayout mklayout(Ctx *c, int nb, int push) {
    VkDescriptorSetLayoutBinding *binds = calloc(nb, sizeof *binds);
    for (int i = 0; i < nb; i++) { binds[i].binding = i;
        binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        binds[i].descriptorCount = 1; binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT; }
    VkDescriptorSetLayoutCreateInfo dli = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = nb, .pBindings = binds };
    VkDescriptorSetLayout dsl; CK(vkCreateDescriptorSetLayout(c->dev, &dli, NULL, &dsl));
    return dsl;
}
static VkPipelineLayout mklay(Ctx *c, VkDescriptorSetLayout dsl, int push, uint32_t pushsz) {
    VkPushConstantRange pcr = { .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        .offset = 0, .size = pushsz };
    VkPipelineLayoutCreateInfo pli = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1, .pSetLayouts = &dsl,
        .pushConstantRangeCount = push ? 1u : 0u, .pPushConstantRanges = push ? &pcr : NULL };
    VkPipelineLayout lay; CK(vkCreatePipelineLayout(c->dev, &pli, NULL, &lay));
    return lay;
}
static VkDescriptorSet mkset(Ctx *c, VkDescriptorSetLayout dsl, Buf *bufs, int nb) {
    VkDescriptorPoolSize psz = { .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .descriptorCount = (uint32_t)nb };
    VkDescriptorPoolCreateInfo dpi = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .poolSizeCount = 1, .pPoolSizes = &psz, .maxSets = 1 };
    VkDescriptorPool pool; CK(vkCreateDescriptorPool(c->dev, &dpi, NULL, &pool));
    VkDescriptorSetAllocateInfo dai = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = pool, .descriptorSetCount = 1, .pSetLayouts = &dsl };
    VkDescriptorSet dset; CK(vkAllocateDescriptorSets(c->dev, &dai, &dset));
    VkWriteDescriptorSet *wr = calloc(nb, sizeof *wr);
    VkDescriptorBufferInfo *in = calloc(nb, sizeof *in);
    for (int i = 0; i < nb; i++) { in[i].buffer = bufs[i].buf; in[i].offset = bufs[i].off;
        in[i].range = bufs[i].size;
        wr[i] = (VkWriteDescriptorSet){ .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = dset, .dstBinding = i, .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &in[i] }; }
    vkUpdateDescriptorSets(c->dev, nb, wr, 0, NULL);
    return dset;
}

static int mode_gemm(int argc, char **argv) {
    /* gemm spv M N K reps push dump [combine] [misalign] [reqsub] */
    const char *spv = argv[2];
    int M = atoi(argv[3]), N = atoi(argv[4]), K = atoi(argv[5]);
    int reps = atoi(argv[6]), push = atoi(argv[7]);
    const char *dump = argv[8];
    int combine = argc > 9 ? atoi(argv[9]) : 0;
    int misalign = argc > 10 ? atoi(argv[10]) : 0;
    int reqsub = argc > 11 ? atoi(argv[11]) : 0;
    const char *exts[1]; int nexts = 0; void *pnext = NULL;
    VkPhysicalDeviceSubgroupSizeControlFeatures sscf = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES,
        .subgroupSizeControl = VK_TRUE, .computeFullSubgroups = VK_TRUE };
    if (reqsub) { exts[0] = "VK_EXT_subgroup_size_control"; nexts = 1; pnext = &sscf; }
    Ctx c = mkctx(exts, nexts, pnext);
    VkPhysicalDeviceProperties pr; vkGetPhysicalDeviceProperties(c.phys, &pr);
    printf("LIMITS minStorageBufferOffsetAlignment=%llu maxPushConstantsSize=%u\n",
           (unsigned long long)pr.limits.minStorageBufferOffsetAlignment,
           pr.limits.maxPushConstantsSize);
    int nb = push ? 4 : 5;
    VkDeviceSize szs[5] = { (VkDeviceSize)M * K / 4 * 4 + 4, (VkDeviceSize)K * N / 4 * 4 + 4,
        256 * 4, (VkDeviceSize)M * N * 4, 20 };
    szs[0] = ((VkDeviceSize)M * K + 3) / 4 * 4;
    szs[1] = ((VkDeviceSize)K * N + 3) / 4 * 4;
    Buf bufs[5];
    VkDeviceMemory combmem = VK_NULL_HANDLE; char *combptr = NULL;
    if (combine) {
        VkDeviceSize align = pr.limits.minStorageBufferOffsetAlignment;
        VkDeviceSize tot = 0; VkDeviceSize offs[5];
        for (int i = 0; i < nb; i++) { offs[i] = tot; tot += (szs[i] + align - 1) / align * align; }
        /* one buffer object per binding, all bound into ONE allocation */
        VkBufferCreateInfo bi = { .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = tot,
            .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, .sharingMode = VK_SHARING_MODE_EXCLUSIVE };
        VkBuffer big; CK(vkCreateBuffer(c.dev, &bi, NULL, &big));
        VkMemoryRequirements mr; vkGetBufferMemoryRequirements(c.dev, big, &mr);
        VkMemoryAllocateInfo ai = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .allocationSize = mr.size, .memoryTypeIndex = find_mem(c.phys, mr.memoryTypeBits,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) };
        CK(vkAllocateMemory(c.dev, &ai, NULL, &combmem));
        CK(vkBindBufferMemory(c.dev, big, combmem, 0));
        CK(vkMapMemory(c.dev, combmem, 0, tot, 0, (void **)&combptr));
        memset(combptr, 0, tot);
        for (int i = 0; i < nb; i++) { bufs[i].buf = big; bufs[i].mem = combmem;
            bufs[i].off = offs[i]; bufs[i].size = szs[i];
            bufs[i].ptr = combptr + offs[i]; }
        if (misalign) bufs[1].off += misalign;
        printf("COMBINE offsets ok (align %llu), misalign=%d\n",
               (unsigned long long)align, misalign);
    } else {
        for (int i = 0; i < nb; i++) bufs[i] = mkbuf(&c, szs[i]);
    }
    /* fill codes deterministically */
    uint32_t st = 12345;
    for (int i = 0; i < 2; i++) {
        uint8_t *p = bufs[i].ptr;
        VkDeviceSize bytes = (i == 0 ? (VkDeviceSize)M * K : (VkDeviceSize)K * N);
        for (VkDeviceSize j = 0; j < bytes; j++) {
            st = st * 1664525u + 1013904223u;
            p[j] = (uint8_t)((st >> 24) & 0x7F); /* finite codes only */
        }
    }
    float *lut = bufs[2].ptr;
    for (int i = 0; i < 256; i++) lut[i] = e4m3fn_decode(i);
    struct { uint32_t M, N, K; float sA, sB; } params = { M, N, K, 0.013f, 0.017f };
    if (!push) memcpy(bufs[4].ptr, &params, 20);
    VkDescriptorSetLayout dsl = mklayout(&c, nb, push);
    VkPipelineLayout lay = mklay(&c, dsl, push, 20);
    VkDescriptorSet ds = mkset(&c, dsl, bufs, nb);
    double t0 = now_ms();
    VkPipeline pipe = mkpipe(&c, spv, lay, NULL, reqsub);
    printf("PIPECREATE ms %.3f\n", now_ms() - t0);
    /* dispatch geometry: default 16x16 tiles over (N,M); shaders with
       2x2 register tiles are compiled for half extents - the python
       driver passes geometry through env GEMM_GX/GY divisors */
    int dvx = getenv("GEMM_DVX") ? atoi(getenv("GEMM_DVX")) : 1;
    int dvy = getenv("GEMM_DVY") ? atoi(getenv("GEMM_DVY")) : 1;
    int lx = getenv("GEMM_LX") ? atoi(getenv("GEMM_LX")) : 16;
    int ly = getenv("GEMM_LY") ? atoi(getenv("GEMM_LY")) : 16;
    uint32_t gx = (N / dvx + lx - 1) / lx, gy = (M / dvy + ly - 1) / ly;
    for (int i = 0; i < 3; i++)
        dispatch(&c, pipe, lay, ds, gx, gy, push ? &params : NULL, 20);
    printf("WARM done\n");
    for (int i = 0; i < reps; i++) {
        double dt = dispatch(&c, pipe, lay, ds, gx, gy, push ? &params : NULL, 20);
        printf("DISP %.4f\n", dt);
    }
    if (strcmp(dump, "-") != 0) {
        FILE *f = fopen(dump, "wb");
        fwrite(bufs[3].ptr, 4, (size_t)M * N, f); fclose(f);
        printf("DUMPED %s\n", dump);
    }
    printf("GEMMDONE\n");
    return 0;
}

static int mode_convert(int argc, char **argv) {
    /* convert spv in.bin out.bin */
    const char *spv = argv[2];
    FILE *f = fopen(argv[3], "rb"); fseek(f, 0, SEEK_END);
    long nbytes = ftell(f); fseek(f, 0, SEEK_SET);
    int n = nbytes / 4;
    float *xs = malloc(nbytes);
    if (fread(xs, 1, nbytes, f) != (size_t)nbytes) return 2;
    fclose(f);
    Ctx c = mkctx(NULL, 0, NULL);
    Buf bx = mkbuf(&c, n * 4), bl = mkbuf(&c, 256 * 4), blp = mkbuf(&c, 128 * 4);
    Buf bcodes = mkbuf(&c, ((n + 3) / 4) * 4), brt = mkbuf(&c, n * 4),
        bae = mkbuf(&c, n * 4), bp = mkbuf(&c, 4);
    memcpy(bx.ptr, xs, n * 4);
    float *lut = bl.ptr, *lp = blp.ptr;
    for (int i = 0; i < 256; i++) lut[i] = e4m3fn_decode(i);
    for (int i = 0; i < 128; i++) { float v = e4m3fn_decode(i); lp[i] = isnan(v) ? 448.0f : v; }
    *(uint32_t *)bp.ptr = n;
    Buf all[7] = { bx, bl, blp, bcodes, brt, bae, bp };
    VkDescriptorSetLayout dsl = mklayout(&c, 7, 0);
    VkPipelineLayout lay = mklay(&c, dsl, 0, 0);
    VkDescriptorSet ds = mkset(&c, dsl, all, 7);
    VkPipeline pipe = mkpipe(&c, spv, lay, NULL, 0);
    dispatch(&c, pipe, lay, ds, (n + 255) / 256, 1, NULL, 0);
    FILE *o = fopen(argv[4], "wb");
    fwrite(bcodes.ptr, 1, ((n + 3) / 4) * 4, o);
    fwrite(brt.ptr, 4, n, o);
    fwrite(bae.ptr, 4, n, o);
    fclose(o);
    printf("CONVERTDONE n=%d\n", n);
    return 0;
}

static int mode_cold(int argc, char **argv) {
    /* cold spv cachefile|- prewarm */
    const char *spv = argv[2], *cachepath = argv[3];
    int prewarm = atoi(argv[4]);
    double tA = now_ms();
    Ctx c = mkctx(NULL, 0, NULL);
    printf("CTX ms %.3f\n", now_ms() - tA);
    int M = 256, N = 256, K = 256;
    Buf bufs[5];
    VkDeviceSize szs[5] = { ((VkDeviceSize)M * K + 3) / 4 * 4, ((VkDeviceSize)K * N + 3) / 4 * 4,
        256 * 4, (VkDeviceSize)M * N * 4, 20 };
    for (int i = 0; i < 5; i++) bufs[i] = mkbuf(&c, szs[i]);
    float *lut = bufs[2].ptr;
    for (int i = 0; i < 256; i++) lut[i] = e4m3fn_decode(i);
    struct { uint32_t M, N, K; float sA, sB; } params = { M, N, K, 0.01f, 0.01f };
    memcpy(bufs[4].ptr, &params, 20);
    VkDescriptorSetLayout dsl = mklayout(&c, 5, 0);
    VkPipelineLayout lay = mklay(&c, dsl, 0, 0);
    VkDescriptorSet ds = mkset(&c, dsl, bufs, 5);
    VkPipelineCache cache = VK_NULL_HANDLE;
    size_t csz = 0; void *cdata = NULL;
    int have_cache = 0;
    if (strcmp(cachepath, "-") != 0) {
        FILE *f = fopen(cachepath, "rb");
        if (f) { fseek(f, 0, SEEK_END); csz = ftell(f); fseek(f, 0, SEEK_SET);
            cdata = malloc(csz); if (fread(cdata, 1, csz, f) != csz) return 2;
            fclose(f); have_cache = 1; }
    }
    VkPipelineCacheCreateInfo cci = { .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
        .initialDataSize = csz, .pInitialData = cdata };
    CK(vkCreatePipelineCache(c.dev, &cci, NULL, &cache));
    printf("CACHE loaded=%d bytes=%zu\n", have_cache, csz);
    if (prewarm) {
        /* a different, trivial pipeline's first dispatch warms the GPU */
        VkPipeline warm = mkpipe(&c, "trivial.spv", lay, cache, 0);
        double tw = dispatch(&c, warm, lay, ds, 1, 1, NULL, 0);
        printf("PREWARM disp ms %.4f\n", tw);
    }
    double t0 = now_ms();
    VkPipeline pipe = mkpipe(&c, spv, lay, cache, 0);
    printf("PIPECREATE ms %.3f\n", now_ms() - t0);
    if (strcmp(cachepath, "-") != 0) {
        size_t out = 0; CK(vkGetPipelineCacheData(c.dev, cache, &out, NULL));
        void *buf = malloc(out); CK(vkGetPipelineCacheData(c.dev, cache, &out, buf));
        FILE *f = fopen(cachepath, "wb"); fwrite(buf, 1, out, f); fclose(f);
        printf("CACHE saved bytes=%zu\n", out);
    }
    double d1 = dispatch(&c, pipe, lay, ds, 16, 16, NULL, 0);
    double d2 = dispatch(&c, pipe, lay, ds, 16, 16, NULL, 0);
    printf("FIRST ms %.4f SECOND ms %.4f\n", d1, d2);
    double ts[20];
    for (int i = 0; i < 20; i++) ts[i] = dispatch(&c, pipe, lay, ds, 16, 16, NULL, 0);
    for (int i = 0; i < 20; i++) for (int j = i + 1; j < 20; j++)
        if (ts[j] < ts[i]) { double t = ts[i]; ts[i] = ts[j]; ts[j] = t; }
    printf("STEADY ms %.4f\n", ts[10]);
    printf("COLDDONE\n");
    return 0;
}

/* ---- session 5 addition: gemm16 mode for battery #1791 ----
 * Same scalar GEMM contract as mode_gemm, but binding 1 (the
 * weight matrix B) is stored as FP16 halves (2 bytes/elt) instead
 * of FP8 codes (1 byte/elt). A stays FP8 codes + LUT. B values:
 * same LCG stream continued after A, byte b -> (b/127.5f)-1.0f,
 * converted to half bits host-side (RNE). */
static uint16_t f32_to_f16_bits(float v) {
    uint32_t x; memcpy(&x, &v, 4);
    uint32_t sign = (x >> 16) & 0x8000;
    int exp = (int)((x >> 23) & 0xFF) - 112; /* rebias 127 -> 15 */
    uint32_t mant = x & 0x7FFFFF;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00);
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x800000;
        uint32_t m = mant >> (14 - exp);
        if ((mant >> (13 - exp)) & 1 && ((m & 1) || (mant & ((1u << (13 - exp)) - 1))))
            m++;
        return (uint16_t)(sign | m);
    }
    uint32_t h = sign | ((uint32_t)exp << 10) | (mant >> 13);
    if ((mant >> 12) & 1 && ((mant & 0xFFF) || (h & 1))) h++;
    return (uint16_t)h;
}
static int mode_gemm16(int argc, char **argv) {
    /* gemm16 spv M N K reps push dump */
    const char *spv = argv[2];
    int M = atoi(argv[3]), N = atoi(argv[4]), K = atoi(argv[5]);
    int reps = atoi(argv[6]), push = atoi(argv[7]);
    const char *dump = argv[8];
    Ctx c = mkctx(NULL, 0, NULL);
    int nb = push ? 4 : 5;
    VkDeviceSize szs[5] = { 0, 0, 256 * 4, (VkDeviceSize)M * N * 4, 20 };
    szs[0] = ((VkDeviceSize)M * K + 3) / 4 * 4;
    szs[1] = (VkDeviceSize)K * N * 2;
    Buf bufs[5];
    for (int i = 0; i < nb; i++) bufs[i] = mkbuf(&c, szs[i]);
    uint32_t st = 12345;
    uint8_t *pa = bufs[0].ptr;
    for (VkDeviceSize j = 0; j < (VkDeviceSize)M * K; j++) {
        st = st * 1664525u + 1013904223u;
        pa[j] = (uint8_t)((st >> 24) & 0x7F);
    }
    uint16_t *qb = bufs[1].ptr;
    for (VkDeviceSize j = 0; j < (VkDeviceSize)K * N; j++) {
        st = st * 1664525u + 1013904223u;
        uint32_t byte = (st >> 24) & 0x7F;
        float v = (byte / 127.5f) - 1.0f;
        qb[j] = f32_to_f16_bits(v);
    }
    float *lut = bufs[2].ptr;
    for (int i = 0; i < 256; i++) lut[i] = e4m3fn_decode(i);
    struct { uint32_t M, N, K; float sA, sB; } params = { M, N, K, 0.013f, 0.017f };
    if (!push) memcpy(bufs[4].ptr, &params, 20);
    VkDescriptorSetLayout dsl = mklayout(&c, nb, push);
    VkPipelineLayout lay = mklay(&c, dsl, push, 20);
    VkDescriptorSet ds = mkset(&c, dsl, bufs, nb);
    double t0 = now_ms();
    VkPipeline pipe = mkpipe(&c, spv, lay, NULL, 0);
    printf("PIPECREATE ms %.3f\n", now_ms() - t0);
    uint32_t gx = (N + 15) / 16, gy = (M + 15) / 16;
    for (int i = 0; i < 3; i++)
        dispatch(&c, pipe, lay, ds, gx, gy, push ? &params : NULL, 20);
    printf("WARM done\n");
    for (int i = 0; i < reps; i++) {
        double dt = dispatch(&c, pipe, lay, ds, gx, gy, push ? &params : NULL, 20);
        printf("DISP %.4f\n", dt);
    }
    if (strcmp(dump, "-") != 0) {
        FILE *f = fopen(dump, "wb");
        fwrite(bufs[3].ptr, 4, (size_t)M * N, f); fclose(f);
        printf("DUMPED %s\n", dump);
    }
    printf("GEMMDONE\n");
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "mode required\n"); return 2; }
    if (!strcmp(argv[1], "gemm")) return mode_gemm(argc, argv);
    if (!strcmp(argv[1], "convert")) return mode_convert(argc, argv);
    if (!strcmp(argv[1], "cold")) return mode_cold(argc, argv);
    if (!strcmp(argv[1], "gemm16")) return mode_gemm16(argc, argv);
    fprintf(stderr, "unknown mode\n");
    return 2;
}
