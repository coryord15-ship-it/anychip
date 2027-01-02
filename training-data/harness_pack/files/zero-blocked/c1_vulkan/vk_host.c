/* C1 — custom Vulkan FP8 shader harness host (zero-blocked build).
 *
 * Why this exists: the built Vulkan libraries on the campaign stack expose
 * no FP8 entry point (the block behind 26 ledger items). This host drives
 * hand-written GLSL compute shaders (packed-uint LUT emulation of E4M3FN)
 * directly against the Vulkan driver, so the Vulkan lane's FP8 behaviour is
 * measured on the lane itself, not inferred from another lane.
 *
 * Run order:
 *   0. enumerate devices; print FP8-related extensions (premise re-check:
 *      does any built library/driver surface FP8 now?)
 *   1. fp8_convert self-check vs the C reference encoder (incl. NaN policy)
 *   2. fp8_gemm 32x32x32 vs CPU reference
 *   3. fp8_accum K-sweep: FP32-accum vs FP8-accum error growth (#270 seed)
 * Usage: ./vk_host [device_index]   (default 0; all devices are listed)
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <vulkan/vulkan.h>

#define CK(x) do { VkResult r = (x); if (r != VK_SUCCESS) { \
    fprintf(stderr, "VK fail %d at %s:%d\n", r, __FILE__, __LINE__); exit(1); } } while (0)

/* ---------- E4M3FN reference (matches harness/fp8ref.py semantics) ---------- */
static float e4m3_decode(unsigned code) {
    int sign = (code >> 7) & 1 ? -1 : 1;
    int e = (code >> 3) & 0xF, m = code & 7;
    if (e == 15 && m == 7) return NAN;
    if (e == 0) return sign * (m / 8.0f) * ldexpf(1.0f, -6);
    return sign * (1.0f + m / 8.0f) * ldexpf(1.0f, e - 7);
}
static unsigned e4m3_encode(float x) {
    if (isnan(x)) return (signbit(x) ? 0xFFu : 0x7Fu);
    unsigned sign = signbit(x) ? 0x80u : 0u;
    float ax = fabsf(x);
    if (ax == 0.0f) return sign;
    float best = 0, bd = 1e30f; unsigned bc = 0;
    for (unsigned c = 0; c <= 126; c++) {
        float v = e4m3_decode(c);
        float d = fabsf(v - ax);
        if (d < bd - 1e-12f) { bd = d; bc = c; best = v; }
        else if (fabsf(d - bd) <= 1e-12f && (c & 1) == 0) { bc = c; best = v; } /* tie -> even */
    }
    (void)best;
    return sign | bc;
}

/* ---------- vulkan scaffolding ---------- */
typedef struct { VkDevice dev; VkPhysicalDevice phys; VkQueue q; uint32_t qfam;
                 VkCommandPool pool; } Ctx;
typedef struct { VkBuffer buf; VkDeviceMemory mem; void *ptr; VkDeviceSize size; } Buf;

static uint32_t find_mem(VkPhysicalDevice p, uint32_t typebits, VkMemoryPropertyFlags want) {
    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(p, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
        if ((typebits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want) return i;
    fprintf(stderr, "no memory type\n"); exit(1);
}
static Buf make_buf(Ctx *c, VkDeviceSize size) {
    Buf b; b.size = size;
    VkBufferCreateInfo bi = { .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = size,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE };
    CK(vkCreateBuffer(c->dev, &bi, NULL, &b.buf));
    VkMemoryRequirements mr; vkGetBufferMemoryRequirements(c->dev, b.buf, &mr);
    VkMemoryAllocateInfo ai = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = mr.size,
        .memoryTypeIndex = find_mem(c->phys, mr.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) };
    CK(vkAllocateMemory(c->dev, &ai, NULL, &b.mem));
    CK(vkBindBufferMemory(c->dev, b.buf, b.mem, 0));
    CK(vkMapMemory(c->dev, b.mem, 0, size, 0, &b.ptr));
    return b;
}
static uint32_t *load_spv(const char *path, size_t *words) {
    FILE *f = fopen(path, "rb"); if (!f) { fprintf(stderr, "no spv %s\n", path); exit(1); }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    uint32_t *buf = malloc(n); if (fread(buf, 1, n, f) != (size_t)n) exit(1); fclose(f);
    *words = n / 4; return buf;
}
typedef struct { VkPipeline pipe; VkPipelineLayout lay; VkDescriptorSet dset; } Pipe;
static Pipe make_pipe(Ctx *c, const char *spv, Buf *bufs, int nbuf) {
    Pipe p;
    VkDescriptorSetLayoutBinding *binds = calloc(nbuf, sizeof *binds);
    for (int i = 0; i < nbuf; i++) { binds[i].binding = i;
        binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        binds[i].descriptorCount = 1; binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT; }
    VkDescriptorSetLayoutCreateInfo dli = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = nbuf, .pBindings = binds };
    VkDescriptorSetLayout dsl; CK(vkCreateDescriptorSetLayout(c->dev, &dli, NULL, &dsl));
    VkPipelineLayoutCreateInfo pli = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1, .pSetLayouts = &dsl };
    CK(vkCreatePipelineLayout(c->dev, &pli, NULL, &p.lay));
    VkDescriptorPoolSize ps = { .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = nbuf };
    VkDescriptorPoolCreateInfo dpi = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .poolSizeCount = 1, .pPoolSizes = &ps, .maxSets = 1 };
    VkDescriptorPool pool; CK(vkCreateDescriptorPool(c->dev, &dpi, NULL, &pool));
    VkDescriptorSetAllocateInfo dai = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = pool, .descriptorSetCount = 1, .pSetLayouts = &dsl };
    CK(vkAllocateDescriptorSets(c->dev, &dai, &p.dset));
    VkWriteDescriptorSet *writes = calloc(nbuf, sizeof *writes);
    VkDescriptorBufferInfo *infos = calloc(nbuf, sizeof *infos);
    for (int i = 0; i < nbuf; i++) { infos[i].buffer = bufs[i].buf; infos[i].range = bufs[i].size;
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; writes[i].dstSet = p.dset;
        writes[i].dstBinding = i; writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; writes[i].pBufferInfo = &infos[i]; }
    vkUpdateDescriptorSets(c->dev, nbuf, writes, 0, NULL);
    size_t nw; uint32_t *code = load_spv(spv, &nw);
    VkShaderModuleCreateInfo smi = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = nw * 4, .pCode = code };
    VkShaderModule sm; CK(vkCreateShaderModule(c->dev, &smi, NULL, &sm));
    VkComputePipelineCreateInfo cpi = { .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                   .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = sm, .pName = "main" },
        .layout = p.lay };
    CK(vkCreateComputePipelines(c->dev, NULL, 1, &cpi, NULL, &p.pipe));
    free(binds); free(writes); free(infos); free(code);
    return p;
}
static void dispatch(Ctx *c, Pipe *p, uint32_t gx, uint32_t gy) {
    VkCommandBufferAllocateInfo cai = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = c->pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1 };
    VkCommandBuffer cmd; CK(vkAllocateCommandBuffers(c->dev, &cai, &cmd));
    VkCommandBufferBeginInfo bgi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    CK(vkBeginCommandBuffer(cmd, &bgi));
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->lay, 0, 1, &p->dset, 0, NULL);
    vkCmdDispatch(cmd, gx, gy, 1);
    CK(vkEndCommandBuffer(cmd));
    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd };
    CK(vkQueueSubmit(c->q, 1, &si, NULL));
    CK(vkQueueWaitIdle(c->q));
    vkFreeCommandBuffers(c->dev, c->pool, 1, &cmd);
}

int main(int argc, char **argv) {
    int want_dev = argc > 1 ? atoi(argv[1]) : 0;
    VkApplicationInfo app = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "c1-vk-host", .apiVersion = VK_API_VERSION_1_1 };
    VkInstanceCreateInfo ici = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app };
    VkInstance inst; CK(vkCreateInstance(&ici, NULL, &inst));
    uint32_t ndev = 0; CK(vkEnumeratePhysicalDevices(inst, &ndev, NULL));
    VkPhysicalDevice *devs = calloc(ndev, sizeof *devs);
    CK(vkEnumeratePhysicalDevices(inst, &ndev, devs));
    printf("devices: %u\n", ndev);
    for (uint32_t i = 0; i < ndev; i++) {
        VkPhysicalDeviceProperties pr; vkGetPhysicalDeviceProperties(devs[i], &pr);
        uint32_t ne = 0; vkEnumerateDeviceExtensionProperties(devs[i], NULL, &ne, NULL);
        VkExtensionProperties *ex = calloc(ne, sizeof *ex);
        vkEnumerateDeviceExtensionProperties(devs[i], NULL, &ne, ex);
        int fp8_ext = 0;
        for (uint32_t j = 0; j < ne; j++) if (strstr(ex[j].extensionName, "float8") || strstr(ex[j].extensionName, "fp8")) fp8_ext++;
        printf("  [%u] %s (fp8-named extensions: %d of %u)\n", i, pr.deviceName, fp8_ext, ne);
        free(ex);
    }
    printf("PREMISE-CHECK: FP8-named device extensions are listed above; the shaders\n"
           "in this harness use the LUT emulation lane regardless — a native lane,\n"
           "if one appears, gets graded against this reference (emulation rule).\n");
    Ctx c = { 0 }; c.phys = devs[want_dev];
    uint32_t nqf = 0; vkGetPhysicalDeviceQueueFamilyProperties(c.phys, &nqf, NULL);
    VkQueueFamilyProperties *qf = calloc(nqf, sizeof *qf);
    vkGetPhysicalDeviceQueueFamilyProperties(c.phys, &nqf, qf);
    c.qfam = 0;
    for (uint32_t i = 0; i < nqf; i++) if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { c.qfam = i; break; }
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = { .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = c.qfam, .queueCount = 1, .pQueuePriorities = &prio };
    VkDeviceCreateInfo dci = { .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci };
    CK(vkCreateDevice(c.phys, &dci, NULL, &c.dev));
    vkGetDeviceQueue(c.dev, c.qfam, 0, &c.q);
    VkCommandPoolCreateInfo cppi = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .queueFamilyIndex = c.qfam };
    CK(vkCreateCommandPool(c.dev, &cppi, NULL, &c.pool));

    /* shared LUT buffers */
    float lut[256], lutpos[128];
    for (int i = 0; i < 256; i++) lut[i] = e4m3_decode(i);
    for (int i = 0; i < 128; i++) lutpos[i] = e4m3_decode(i);
    Buf b_lut = make_buf(&c, sizeof lut); memcpy(b_lut.ptr, lut, sizeof lut);
    Buf b_lutpos = make_buf(&c, sizeof lutpos); memcpy(b_lutpos.ptr, lutpos, sizeof lutpos);

    /* ---- 1. convert self-check ---- */
    {
        float tv[] = { 0.0f, -0.0f, 1.0f, -1.0f, 0.05f, -0.033f, 448.0f, 500.0f, 1e30f,
                       0.001953125f, 0.0009765625f, 3.14159f, -271.0f, NAN, -NAN, 224.0f, 240.0f };
        int n = sizeof tv / sizeof *tv;
        /* deterministic filler */
        int N = 4096; float *xs = malloc(N * sizeof(float));
        for (int i = 0; i < N; i++) xs[i] = (i < n) ? tv[i] : sinf(i * 0.37f) * 40.0f * (1.0f + (i % 7));
        Buf bx = make_buf(&c, N * 4); memcpy(bx.ptr, xs, N * 4);
        Buf bcodes = make_buf(&c, ((N + 3) / 4) * 4); memset(bcodes.ptr, 0, ((N + 3) / 4) * 4);
        Buf brt = make_buf(&c, N * 4), bae = make_buf(&c, N * 4), bprm = make_buf(&c, 4);
        *(uint32_t *)bprm.ptr = N;
        Buf set[] = { bx, bcodes, b_lut, b_lutpos, brt, bae, bprm };
        /* shader binding order: X, LUT, LUT_POS, codes, rt, ae, params — reorder bufs */
        Buf ordered[] = { bx, b_lut, b_lutpos, bcodes, brt, bae, bprm };
        (void)set;
        Pipe p = make_pipe(&c, "fp8_convert.spv", ordered, 7);
        dispatch(&c, &p, (N + 255) / 256, 1);
        uint32_t *codes = bcodes.ptr; float *rt = brt.ptr; (void)bae;
        int bad = 0, nan_ok = 0;
        for (int i = 0; i < N; i++) {
            unsigned got = (codes[i / 4] >> (8 * (i % 4))) & 0xFF;
            unsigned want = e4m3_encode(xs[i]);
            if (isnan(xs[i])) { if (got == 0x7F || got == 0xFF) nan_ok++; else bad++; continue; }
            if (got != want) { if (bad < 5) printf("  convert[%d] x=%g got %02x want %02x\n", i, xs[i], got, want); bad++; }
            if (fabsf(rt[i] - e4m3_decode(got)) > 0) bad++;
        }
        printf("CONVERT: %d/%d exact codes, NaN codes preserved: %s -> %s\n",
               N - bad, N, nan_ok >= 2 ? "yes" : "NO", bad == 0 ? "PASS" : "FAIL");
        if (bad) return 1;
    }
    /* ---- 2. gemm self-check ---- */
    {
        int M = 32, N = 32, K = 32;
        uint32_t *pa = calloc((M * K + 3) / 4, 4), *pb = calloc((K * N + 3) / 4, 4);
        srand(42);
        for (int i = 0; i < M * K; i++) { unsigned code = 0x30 + (rand() % 0x20); pa[i / 4] |= code << (8 * (i % 4)); }
        for (int i = 0; i < K * N; i++) { unsigned code = 0x30 + (rand() % 0x20); pb[i / 4] |= code << (8 * (i % 4)); }
        Buf ba = make_buf(&c, ((M * K + 3) / 4) * 4); memcpy(ba.ptr, pa, ((M * K + 3) / 4) * 4);
        Buf bb = make_buf(&c, ((K * N + 3) / 4) * 4); memcpy(bb.ptr, pb, ((K * N + 3) / 4) * 4);
        Buf bc = make_buf(&c, M * N * 4);
        Buf bp = make_buf(&c, 20);
        uint32_t *pp = bp.ptr; pp[0] = M; pp[1] = N; pp[2] = K;
        float *pf = (float *)bp.ptr; pf[3] = 0.05f; pf[4] = 0.05f;
        Buf set[] = { ba, bb, b_lut, bc, bp };
        Pipe p = make_pipe(&c, "fp8_gemm.spv", set, 5);
        dispatch(&c, &p, (N + 15) / 16, (M + 15) / 16);
        float *out = bc.ptr; double maxerr = 0;
        for (int r = 0; r < M; r++) for (int col = 0; col < N; col++) {
            double acc = 0;
            for (int k = 0; k < K; k++) {
                unsigned ca = (pa[(r * K + k) / 4] >> (8 * ((r * K + k) % 4))) & 0xFF;
                unsigned cb = (pb[(k * N + col) / 4] >> (8 * ((k * N + col) % 4))) & 0xFF;
                acc += e4m3_decode(ca) * e4m3_decode(cb);
            }
            acc *= 0.0025;
            double e = fabs(out[r * N + col] - acc);
            if (e > maxerr) maxerr = e;
        }
        printf("GEMM 32x32x32: max abs err vs CPU ref %.3g -> %s\n", maxerr, maxerr < 1e-3 ? "PASS" : "FAIL");
        if (maxerr >= 1e-3) return 1;
    }
    /* ---- 3. accumulation error growth (#270 seed) ---- */
    {
        Buf bprm = make_buf(&c, 16), bout = make_buf(&c, 8);
        printf("ACCUM sweep (sAcc=0.25): K, err_fp32acc, err_fp8acc (vs exact)\n");
        int Ks[] = { 64, 256, 1024, 4096 };
        for (int t = 0; t < 4; t++) {
            int K = Ks[t];
            uint32_t *pa = calloc((K + 3) / 4, 4), *pb = calloc((K + 3) / 4, 4);
            srand(1000 + K);
            for (int i = 0; i < K; i++) { unsigned ca = 0x38 + (rand() % 0x10); pa[i / 4] |= ca << (8 * (i % 4));
                                          unsigned cb = 0x38 + (rand() % 0x10); pb[i / 4] |= cb << (8 * (i % 4)); }
            Buf ba = make_buf(&c, ((K + 3) / 4) * 4); memcpy(ba.ptr, pa, ((K + 3) / 4) * 4);
            Buf bb = make_buf(&c, ((K + 3) / 4) * 4); memcpy(bb.ptr, pb, ((K + 3) / 4) * 4);
            uint32_t *pp = bprm.ptr; pp[0] = K; float *pf = (float *)bprm.ptr;
            pf[1] = 0.05f; pf[2] = 0.05f; pf[3] = 0.25f;
            Buf set[] = { ba, bb, b_lut, b_lutpos, bout, bprm };
            Pipe p = make_pipe(&c, "fp8_accum.spv", set, 6);
            dispatch(&c, &p, 1, 1);
            double exact = 0;
            for (int k = 0; k < K; k++) {
                unsigned ca = (pa[k / 4] >> (8 * (k % 4))) & 0xFF;
                unsigned cb = (pb[k / 4] >> (8 * (k % 4))) & 0xFF;
                exact += (double)e4m3_decode(ca) * 0.05 * ((double)e4m3_decode(cb) * 0.05);
            }
            float *o = bout.ptr;
            printf("  K=%5d exact=%10.4f fp32acc err %.4f  fp8acc err %.4f\n",
                   K, exact, fabs(o[0] - exact), fabs(o[1] - exact));
            free(pa); free(pb);
        }
    }
    printf("HOST PASS\n");
    return 0;
}
