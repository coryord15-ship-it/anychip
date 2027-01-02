// fsr-host.cpp — minimal ffx-api Vulkan upscale host for the FSR-on-5700-XT wall proof.
// Loads a caller-chosen ffx loader DLL (stock AMD or OptiScaler), enumerates Vulkan
// devices under Wine, HARD-selects the RX 5700 XT (deviceID 0x731F, name-asserted),
// lists provider versions, creates an upscale context, dispatches ONE synthetic
// frame, reads the output back to a BMP + stats. Every ffx return code printed.
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <vector>
#include <string>
#include <vulkan/vulkan.h>
#include "ffx_api.h"
#include "vk/ffx_api_vk.h"
#include "ffx_upscale.h"

// ---------- dynamic Vulkan loading ----------
static PFN_vkGetInstanceProcAddr p_vkGetInstanceProcAddr = nullptr;
#define VKFN(name) static PFN_##name p_##name = nullptr;
VKFN(vkCreateInstance) VKFN(vkEnumeratePhysicalDevices) VKFN(vkGetPhysicalDeviceProperties)
VKFN(vkGetPhysicalDeviceQueueFamilyProperties) VKFN(vkCreateDevice) VKFN(vkGetDeviceQueue)
VKFN(vkCreateCommandPool) VKFN(vkAllocateCommandBuffers) VKFN(vkBeginCommandBuffer)
VKFN(vkEndCommandBuffer) VKFN(vkQueueSubmit) VKFN(vkQueueWaitIdle) VKFN(vkCreateImage)
VKFN(vkGetImageMemoryRequirements) VKFN(vkAllocateMemory) VKFN(vkBindImageMemory)
VKFN(vkCreateBuffer) VKFN(vkGetBufferMemoryRequirements) VKFN(vkBindBufferMemory)
VKFN(vkMapMemory) VKFN(vkUnmapMemory) VKFN(vkCmdCopyBufferToImage) VKFN(vkCmdCopyImageToBuffer)
VKFN(vkCmdPipelineBarrier) VKFN(vkDestroyImage) VKFN(vkDestroyBuffer) VKFN(vkFreeMemory)
VKFN(vkDestroyCommandPool) VKFN(vkDestroyDevice) VKFN(vkDestroyInstance) VKFN(vkGetPhysicalDeviceMemoryProperties)
VKFN(vkGetPhysicalDeviceFeatures2) VKFN(vkEnumerateDeviceExtensionProperties) VKFN(vkFreeCommandBuffers)
static PFN_vkGetDeviceProcAddr p_vkGetDeviceProcAddr_real = nullptr;

template <typename T> static bool ld(T& dst, const char* n) {
    dst = (T)p_vkGetInstanceProcAddr(nullptr, n);
    if (!dst) { printf("MISSING VK FN %s\n", n); return false; }
    return true;
}
template <typename T> static bool ldI(VkInstance inst, T& dst, const char* n) {
    dst = (T)p_vkGetInstanceProcAddr(inst, n);
    if (!dst) { printf("MISSING VK FN(inst) %s\n", n); return false; }
    return true;
}
static bool loadVk() {
    HMODULE h = LoadLibraryA("vulkan-1.dll");
    if (!h) { printf("FAIL LoadLibrary vulkan-1.dll err=%lu\n", GetLastError()); return false; }
    p_vkGetInstanceProcAddr = (PFN_vkGetInstanceProcAddr)GetProcAddress(h, "vkGetInstanceProcAddr");
    p_vkGetDeviceProcAddr_real = (PFN_vkGetDeviceProcAddr)GetProcAddress(h, "vkGetDeviceProcAddr");
    if (!p_vkGetInstanceProcAddr || !p_vkGetDeviceProcAddr_real) { printf("FAIL GIPA/GDPA missing\n"); return false; }
    return ld(p_vkCreateInstance, "vkCreateInstance");
}
static bool loadVkRest(VkInstance inst) {
    bool ok = true;
#define L(name) ok = ldI(inst, p_##name, #name) && ok;
    L(vkEnumeratePhysicalDevices) L(vkGetPhysicalDeviceProperties)
    L(vkGetPhysicalDeviceQueueFamilyProperties) L(vkCreateDevice) L(vkGetDeviceQueue)
    L(vkCreateCommandPool) L(vkAllocateCommandBuffers) L(vkBeginCommandBuffer)
    L(vkEndCommandBuffer) L(vkQueueSubmit) L(vkQueueWaitIdle) L(vkCreateImage)
    L(vkGetImageMemoryRequirements) L(vkAllocateMemory) L(vkBindImageMemory)
    L(vkCreateBuffer) L(vkGetBufferMemoryRequirements) L(vkBindBufferMemory)
    L(vkMapMemory) L(vkUnmapMemory) L(vkCmdCopyBufferToImage) L(vkCmdCopyImageToBuffer)
    L(vkCmdPipelineBarrier) L(vkDestroyImage) L(vkDestroyBuffer) L(vkFreeMemory)
    L(vkDestroyCommandPool) L(vkDestroyDevice) L(vkDestroyInstance) L(vkGetPhysicalDeviceMemoryProperties)
    L(vkGetPhysicalDeviceFeatures2) L(vkEnumerateDeviceExtensionProperties) L(vkFreeCommandBuffers)
#undef L
    return ok;
}

// ---------- ffx message sink ----------
static void ffxMsg(uint32_t type, const wchar_t* msg) {
    printf("FFXMSG type=%u: %ls\n", type, msg ? msg : L"(null)");
    fflush(stdout);
}

// ---------- helpers ----------
static float halfToFloat(uint16_t h) {
    uint32_t sign = (h >> 15) & 1, exp = (h >> 10) & 0x1f, frac = h & 0x3ff;
    uint32_t out;
    if (exp == 0) { out = sign << 31; if (frac) { float f = (frac / 1024.0f) * 6.103515625e-05f; return sign ? -f : f; } return sign ? -0.0f : 0.0f; }
    if (exp == 31) { out = (sign << 31) | 0x7f800000 | (frac << 13); float f; memcpy(&f, &out, 4); return f; }
    out = (sign << 31) | ((exp - 15 + 127) << 23) | (frac << 13);
    float f; memcpy(&f, &out, 4); return f;
}
static void writeBMP(const char* path, const uint16_t* rgba, uint32_t w, uint32_t hgt) {
    // BMP rows bottom-up, 24-bit BGR
    uint32_t rowBytes = (w * 3 + 3) & ~3u;
    uint32_t dataSize = rowBytes * hgt;
    uint32_t fileSize = 54 + dataSize;
    std::vector<uint8_t> buf(fileSize, 0);
    memcpy(buf.data(), "BM", 2);
    memcpy(buf.data() + 2, &fileSize, 4);
    uint32_t off = 54; memcpy(buf.data() + 10, &off, 4);
    uint32_t hdr = 40; memcpy(buf.data() + 14, &hdr, 4);
    int32_t iw = (int32_t)w, ih = (int32_t)hgt; memcpy(buf.data() + 18, &iw, 4); memcpy(buf.data() + 22, &ih, 4);
    uint16_t planes = 1, bpp = 24; memcpy(buf.data() + 26, &planes, 2); memcpy(buf.data() + 28, &bpp, 2);
    for (uint32_t y = 0; y < hgt; y++) {
        uint32_t sy = hgt - 1 - y;
        for (uint32_t x = 0; x < w; x++) {
            const uint16_t* px = rgba + ((size_t)sy * w + x) * 4;
            auto c8 = [](float f) -> uint8_t { if (!(f > 0)) return 0; if (f > 1) return 255; return (uint8_t)(f * 255.0f); };
            uint8_t* d = buf.data() + 54 + (size_t)y * rowBytes + x * 3;
            d[0] = c8(halfToFloat(px[2])); d[1] = c8(halfToFloat(px[1])); d[2] = c8(halfToFloat(px[0]));
        }
    }
    FILE* f = fopen(path, "wb");
    if (f) { fwrite(buf.data(), 1, buf.size(), f); fclose(f); printf("BMP_WRITTEN %s bytes=%u\n", path, fileSize); }
    else printf("BMP_WRITE_FAIL %s\n", path);
}

struct Img { VkImage image = VK_NULL_HANDLE; VkDeviceMemory mem = VK_NULL_HANDLE; VkImageCreateInfo ci{}; };

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 4) { printf("usage: fsrhost.exe <ffxDllPath> <tag> <auto|max4|versionId> [bmpPath]\n"); return 2; }
    const char* dllPath = argv[1];
    const char* tag = argv[2];
    const char* verSel = argv[3];
    const char* bmpPath = argc > 4 ? argv[4] : "out.bmp";
    uint32_t targetDevId = 0x731f; const char* targetName = "5700 XT";
    if (argc > 6) { targetDevId = (uint32_t)strtoul(argv[5], nullptr, 0); targetName = argv[6]; }
    printf("HOST_START tag=%s dll=%s verSel=%s targetDev=0x%04x targetName='%s'\n", tag, dllPath, verSel, targetDevId, targetName);
    if (!loadVk()) { printf("RESULT %s VK_LOAD_FAIL\n", tag); return 4; }

    // ---- instance ----
    VkApplicationInfo appInfo{ VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "fsrhost", 1, "fsrhost", 1, VK_API_VERSION_1_3 };
    VkInstanceCreateInfo ici{ VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, 0, &appInfo, 0, nullptr, 0, nullptr };
    VkInstance inst = VK_NULL_HANDLE;
    printf("STAGE_INSTANCE_BEGIN\n");
    VkResult vr = p_vkCreateInstance(&ici, nullptr, &inst);
    printf("STAGE_INSTANCE_DONE vr=%d\n", (int)vr);
    if (vr != VK_SUCCESS) { printf("RESULT %s CREATE_INSTANCE_FAIL vr=%d\n", tag, (int)vr); return 5; }
    if (!loadVkRest(inst)) { printf("RESULT %s VK_LOAD_FAIL\n", tag); return 4; }

    // ---- enumerate + select 5700 XT ----
    printf("STAGE_ENUM_BEGIN\n");
    uint32_t ndev = 0; p_vkEnumeratePhysicalDevices(inst, &ndev, nullptr);
    printf("STAGE_ENUM_COUNT ndev=%u\n", ndev);
    std::vector<VkPhysicalDevice> devs(ndev);
    p_vkEnumeratePhysicalDevices(inst, &ndev, devs.data());
    VkPhysicalDevice phys = VK_NULL_HANDLE; VkPhysicalDeviceProperties selProps{};
    for (uint32_t i = 0; i < ndev; i++) {
        VkPhysicalDeviceProperties pr{}; p_vkGetPhysicalDeviceProperties(devs[i], &pr);
        printf("VKDEV %u name='%s' vendor=0x%04x device=0x%04x api=%u.%u.%u\n", i, pr.deviceName, pr.vendorID, pr.deviceID,
               VK_VERSION_MAJOR(pr.apiVersion), VK_VERSION_MINOR(pr.apiVersion), VK_VERSION_PATCH(pr.apiVersion));
        if (pr.deviceID == targetDevId) { phys = devs[i]; selProps = pr; }
    }
    if (!phys) { printf("RESULT %s NO_TARGET_VISIBLE dev=0x%04x\n", tag, targetDevId); return 3; }
    printf("SELECTED name='%s' device=0x%04x (target assert)\n", selProps.deviceName, selProps.deviceID);
    if (!strstr(selProps.deviceName, targetName)) { printf("RESULT %s NAME_ASSERT_FAIL name='%s'\n", tag, selProps.deviceName); return 3; }

    // ---- queue family ----
    uint32_t nqf = 0; p_vkGetPhysicalDeviceQueueFamilyProperties(phys, &nqf, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(nqf); p_vkGetPhysicalDeviceQueueFamilyProperties(phys, &nqf, qfs.data());
    uint32_t qfam = UINT32_MAX;
    for (uint32_t i = 0; i < nqf; i++) if ((qfs[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) == (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) { qfam = i; break; }
    if (qfam == UINT32_MAX) { printf("RESULT %s NO_QUEUE\n", tag); return 6; }

    // ---- device extensions: enable the FFX-relevant set when present ----
    uint32_t next = 0; p_vkEnumerateDeviceExtensionProperties(phys, nullptr, &next, nullptr);
    std::vector<VkExtensionProperties> exts(next); p_vkEnumerateDeviceExtensionProperties(phys, nullptr, &next, exts.data());
    auto hasExt = [&](const char* n) { for (auto& e : exts) if (!strcmp(e.extensionName, n)) return true; return false; };
    std::vector<const char*> want = {
        VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME, "VK_KHR_shader_integer_dot_product",
        "VK_EXT_shader_image_atomic_int64", VK_KHR_8BIT_STORAGE_EXTENSION_NAME,
        VK_KHR_16BIT_STORAGE_EXTENSION_NAME, VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME,
        "VK_KHR_cooperative_matrix", VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME,
        VK_KHR_STORAGE_BUFFER_STORAGE_CLASS_EXTENSION_NAME,
        // VKon12 bridge (OptiScaler fsr31_12) shares VK images with D3D12: external memory family
        "VK_KHR_external_memory", "VK_KHR_external_semaphore", "VK_KHR_external_fence",
        "VK_KHR_external_memory_fd", "VK_KHR_external_semaphore_fd", "VK_KHR_external_fence_fd",
        "VK_KHR_dedicated_allocation", "VK_KHR_get_memory_requirements2", "VK_KHR_bind_memory2" };
    std::vector<const char*> ena;
    for (auto w : want) if (hasExt(w)) { ena.push_back(w); printf("EXT_ENABLED %s\n", w); }
    else printf("EXT_ABSENT %s\n", w);

    VkPhysicalDeviceVulkan12Features f12{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES };
    f12.shaderFloat16 = VK_TRUE; f12.shaderInt8 = VK_TRUE;
    f12.storageBuffer8BitAccess = VK_TRUE; f12.uniformAndStorageBuffer8BitAccess = VK_TRUE;
    VkPhysicalDeviceVulkan13Features f13{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES };
    f13.synchronization2 = VK_TRUE; f13.dynamicRendering = VK_TRUE;
    f12.pNext = &f13;
    VkPhysicalDeviceShaderIntegerDotProductFeatures idp{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES };
    idp.shaderIntegerDotProduct = VK_TRUE;
    if (hasExt("VK_KHR_shader_integer_dot_product")) f13.pNext = &idp;
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{ VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, qfam, 1, &prio };
    VkDeviceCreateInfo dci{ VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f12, 0, 1, &qci, 0, nullptr, (uint32_t)ena.size(), ena.data(), nullptr };
    VkDevice dev = VK_NULL_HANDLE;
    printf("STAGE_DEVCREATE_BEGIN\n");
    vr = p_vkCreateDevice(phys, &dci, nullptr, &dev);
    printf("STAGE_DEVCREATE_DONE vr=%d\n", (int)vr);
    if (vr != VK_SUCCESS) { printf("RESULT %s CREATE_DEVICE_FAIL vr=%d\n", tag, (int)vr); return 6; }
    VkQueue queue = VK_NULL_HANDLE; p_vkGetDeviceQueue(dev, qfam, 0, &queue);
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandPoolCreateInfo pci{ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, qfam };
    p_vkCreateCommandPool(dev, &pci, nullptr, &pool);
    printf("DEVICE_CREATED queue_family=%u\n", qfam);

    // ---- memory helpers ----
    VkPhysicalDeviceMemoryProperties mp{}; p_vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    auto findMem = [&](uint32_t typeBits, VkMemoryPropertyFlags wantProps) -> uint32_t {
        for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
            if ((typeBits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & wantProps) == wantProps) return i;
        return UINT32_MAX;
    };
    auto makeImage = [&](uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags usage) -> Img {
        Img im; im.ci = { VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0, VK_IMAGE_TYPE_2D, fmt, { w, h, 1 }, 1, 1,
                          VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL, usage, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED };
        p_vkCreateImage(dev, &im.ci, nullptr, &im.image);
        VkMemoryRequirements mr{}; p_vkGetImageMemoryRequirements(dev, im.image, &mr);
        VkMemoryAllocateInfo ai{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, findMem(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) };
        p_vkAllocateMemory(dev, &ai, nullptr, &im.mem); p_vkBindImageMemory(dev, im.image, im.mem, 0);
        return im;
    };
    auto makeBuffer = [&](VkDeviceSize sz, VkBufferUsageFlags usage, VkMemoryPropertyFlags props, VkBuffer& buf, VkDeviceMemory& mem) {
        VkBufferCreateInfo bci{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, sz, usage, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr };
        p_vkCreateBuffer(dev, &bci, nullptr, &buf);
        VkMemoryRequirements mr{}; p_vkGetBufferMemoryRequirements(dev, buf, &mr);
        VkMemoryAllocateInfo ai{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, findMem(mr.memoryTypeBits, props) };
        p_vkAllocateMemory(dev, &ai, nullptr, &mem); p_vkBindBufferMemory(dev, buf, mem, 0);
    };
    auto runCmd = [&](auto&& fn) {
        VkCommandBuffer cb = VK_NULL_HANDLE;
        VkCommandBufferAllocateInfo cai{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1 };
        p_vkAllocateCommandBuffers(dev, &cai, &cb);
        VkCommandBufferBeginInfo bi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr };
        p_vkBeginCommandBuffer(cb, &bi); fn(cb); p_vkEndCommandBuffer(cb);
        VkSubmitInfo si{ VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cb, 0, nullptr };
        p_vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE); p_vkQueueWaitIdle(queue);
        p_vkFreeCommandBuffers(dev, pool, 1, &cb);
        return cb;
    };
    auto barrier = [&](VkCommandBuffer cb, VkImage img, VkImageLayout from, VkImageLayout to, VkAccessFlags srcA, VkAccessFlags dstA) {
        VkImageMemoryBarrier b{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, srcA, dstA, from, to, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                                img, { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 } };
        if (to == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL || from == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL)
            b.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
        p_vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
    };

    // ---- optional preload (e.g. OptiScaler.dll deployed under a proxy name like dxgi.dll) ----
    if (argc > 7 && argv[7][0]) {
        std::string pd = dllPath; size_t sl = pd.find_last_of("\\/");
        if (sl != std::string::npos) SetDllDirectoryA(pd.substr(0, sl).c_str());
        HMODULE hp = LoadLibraryA(argv[7]);
        printf("PRELOAD %s -> %p err=%lu\n", argv[7], (void*)hp, GetLastError());
        if (hp) Sleep(1500); // let the preload's init settle
    }
    // ---- load ffx DLL ----
    // make sibling DLLs resolvable (provider sits next to the loader)
    std::string dllDir = dllPath; size_t slash = dllDir.find_last_of("\\/");
    if (slash != std::string::npos) SetDllDirectoryA(dllDir.substr(0, slash).c_str());
    HMODULE hf = LoadLibraryA(dllPath);
    if (!hf) { printf("RESULT %s FFX_LOAD_FAIL err=%lu path=%s\n", tag, GetLastError(), dllPath); return 7; }
    auto pCreate = (PfnFfxCreateContext)GetProcAddress(hf, "ffxCreateContext");
    auto pDestroy = (PfnFfxDestroyContext)GetProcAddress(hf, "ffxDestroyContext");
    auto pQuery = (PfnFfxQuery)GetProcAddress(hf, "ffxQuery");
    auto pDispatch = (PfnFfxDispatch)GetProcAddress(hf, "ffxDispatch");
    if (!pCreate || !pDestroy || !pQuery || !pDispatch) { printf("RESULT %s FFX_EXPORTS_MISSING\n", tag); return 7; }
    printf("FFX_DLL_LOADED %s\n", dllPath);

    VkDeviceContext vkCtx{ dev, phys, p_vkGetDeviceProcAddr_real };

    // ---- enumerate provider versions ----
    printf("STAGE_VERSIONS_BEGIN\n");
    uint64_t chosenVer = 0; bool haveChosen = false;
    {
        uint64_t count = 0;
        ffxQueryDescGetVersions q{}; q.header.type = FFX_API_QUERY_DESC_TYPE_GET_VERSIONS;
        q.createDescType = FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE; q.device = &vkCtx; q.outputCount = &count;
        ffxReturnCode_t rc = pQuery(nullptr, &q.header);
        printf("GETVERSIONS_COUNT rc=%d count=%llu\n", (int)rc, (unsigned long long)count);
        if (rc == 0 && count > 0 && count < 64) {
            std::vector<uint64_t> ids(count); std::vector<const char*> names(count);
            uint64_t cap = count;
            ffxQueryDescGetVersions q2{}; q2.header.type = FFX_API_QUERY_DESC_TYPE_GET_VERSIONS;
            q2.createDescType = FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE; q2.device = &vkCtx;
            q2.outputCount = &cap; q2.versionIds = ids.data(); q2.versionNames = names.data();
            rc = pQuery(nullptr, &q2.header);
            printf("GETVERSIONS_FILL rc=%d returned=%llu\n", (int)rc, (unsigned long long)cap);
            uint64_t best4 = 0; bool have4 = false;
            for (uint64_t i = 0; i < cap; i++) {
                printf("VERSION id=%llu name='%s'\n", (unsigned long long)ids[i], names[i] ? names[i] : "(null)");
                if (names[i] && names[i][0] == '4') { if (!have4 || ids[i] > best4) { best4 = ids[i]; have4 = true; } }
            }
            if (!strcmp(verSel, "max4") && have4) { chosenVer = best4; haveChosen = true; }
            else if (strcmp(verSel, "auto") && strcmp(verSel, "max4")) { chosenVer = strtoull(verSel, nullptr, 0); haveChosen = true; }
        }
    }
    if (haveChosen) printf("VERSION_OVERRIDE id=%llu\n", (unsigned long long)chosenVer);

    // ---- create upscale context ----
    ffxCreateContextDescUpscale up{};
    up.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE;
    up.flags = FFX_UPSCALE_ENABLE_AUTO_EXPOSURE | FFX_UPSCALE_ENABLE_DEBUG_CHECKING;
    up.maxRenderSize = { 1280, 720 }; up.maxUpscaleSize = { 1920, 1080 };
    up.fpMessage = ffxMsg;
    ffxCreateBackendVKDesc bk{}; bk.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_VK; bk.deviceContext = vkCtx;
    ffxCreateContextDescUpscaleVersion vd{}; vd.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE_VERSION; vd.version = FFX_UPSCALER_VERSION;
    ffxOverrideVersion ov{}; ov.header.type = FFX_API_DESC_TYPE_OVERRIDE_VERSION; ov.versionId = chosenVer;
    up.header.pNext = &bk.header; bk.header.pNext = &vd.header; vd.header.pNext = haveChosen ? (ffxApiHeader*)&ov.header : nullptr;
    ffxContext ctx = nullptr;
    ffxReturnCode_t crc = pCreate(&ctx, &up.header, nullptr);
    printf("CREATE rc=%d ctx=%p\n", (int)crc, (void*)ctx);
    if (crc != 0 || !ctx) { printf("RESULT %s CREATE_FAIL rc=%d\n", tag, (int)crc); return 8; }

    // ---- provider version of the live context ----
    {
        ffxQueryGetProviderVersion pv{}; pv.header.type = FFX_API_QUERY_DESC_TYPE_GET_PROVIDER_VERSION;
        ffxReturnCode_t rc = pQuery(&ctx, &pv.header);
        printf("PROVIDER rc=%d id=%llu name='%s'\n", (int)rc, (unsigned long long)pv.versionId, pv.versionName ? pv.versionName : "(null)");
    }

    // ---- images + synthetic frame ----
    const uint32_t RW = 1280, RH = 720, UW = 1920, UH = 1080;
    VkImageUsageFlags inUse = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
    Img color = makeImage(RW, RH, VK_FORMAT_R16G16B16A16_SFLOAT, inUse);
    Img depth = makeImage(RW, RH, VK_FORMAT_D32_SFLOAT, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    Img mv = makeImage(RW, RH, VK_FORMAT_R16G16_SFLOAT, inUse);
    Img out = makeImage(UW, UH, VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
    // staging: fill color (half floats), depth (float), mv (half)
    auto fillImage = [&](Img& im, const std::vector<uint8_t>& data, VkImageLayout toLayout, bool isDepth) {
        VkBuffer sb = VK_NULL_HANDLE; VkDeviceMemory sm = VK_NULL_HANDLE;
        makeBuffer(data.size(), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, sb, sm);
        void* p = nullptr; p_vkMapMemory(dev, sm, 0, data.size(), 0, &p); memcpy(p, data.data(), data.size()); p_vkUnmapMemory(dev, sm);
        runCmd([&](VkCommandBuffer cb) {
            barrier(cb, im.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, VK_ACCESS_TRANSFER_WRITE_BIT);
            VkBufferImageCopy region{ 0, 0, 0, { isDepth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 }, { 0, 0, 0 }, im.ci.extent };
            p_vkCmdCopyBufferToImage(cb, sb, im.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
            barrier(cb, im.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, toLayout, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
        });
        p_vkDestroyBuffer(dev, sb, nullptr); p_vkFreeMemory(dev, sm, nullptr);
    };
    auto f16 = [](float f) -> uint16_t { // small float->half (values used are exact in half)
        if (f == 0) return 0; if (f == 1.0f) return 0x3C00; if (f == 0.5f) return 0x3800; if (f == 0.25f) return 0x3400;
        uint32_t x; memcpy(&x, &f, 4); uint32_t s = (x >> 16) & 0x8000; int e = (int)((x >> 23) & 0xff) - 112; uint32_t m = (x >> 13) & 0x3ff;
        return (uint16_t)(s | ((uint32_t)e << 10) | m);
    };
    std::vector<uint8_t> colorData((size_t)RW * RH * 8);
    for (uint32_t y = 0; y < RH; y++) for (uint32_t x = 0; x < RW; x++) {
        uint16_t* px = (uint16_t*)(colorData.data() + ((size_t)y * RW + x) * 8);
        float r = (x < RW / 2) ? (float)x / (RW / 2) : 0.0f;
        float g = (float)y / RH;
        float b = (x >= RW / 2) ? (float)(x - RW / 2) / (RW / 2) : 0.0f;
        if (x > 300 && x < 500 && y > 200 && y < 400) { r = 1; g = 1; b = 1; } // white block: sharp edges
        if (x > 800 && x < 950 && y > 450 && y < 600) { r = 0; g = 0; b = 0; } // black block
        px[0] = f16(r); px[1] = f16(g); px[2] = f16(b); px[3] = f16(1.0f);
    }
    fillImage(color, colorData, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, false);
    std::vector<uint8_t> depthData((size_t)RW * RH * 4);
    for (size_t i = 0; i < (size_t)RW * RH; i++) { float d = 0.5f; memcpy(depthData.data() + i * 4, &d, 4); }
    fillImage(depth, depthData, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL, true);
    std::vector<uint8_t> mvData((size_t)RW * RH * 4, 0);
    fillImage(mv, mvData, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, false);
    runCmd([&](VkCommandBuffer cb) { barrier(cb, out.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT); });
    printf("FRAME_FILLED\n");

    // ---- dispatch ----
    auto resVK = [&](Img& im, uint32_t state, uint32_t usage) {
        return ffxApiGetResourceVK(im.image, ffxApiGetImageResourceDescriptionVK(im.image, im.ci, usage), state);
    };
    ffxDispatchDescUpscale dd{};
    dd.header.type = FFX_API_DISPATCH_DESC_TYPE_UPSCALE;
    dd.color = resVK(color, FFX_API_RESOURCE_STATE_COMPUTE_READ, FFX_API_RESOURCE_USAGE_READ_ONLY);
    dd.depth = resVK(depth, FFX_API_RESOURCE_STATE_COMPUTE_READ, FFX_API_RESOURCE_USAGE_READ_ONLY);
    dd.motionVectors = resVK(mv, FFX_API_RESOURCE_STATE_COMPUTE_READ, FFX_API_RESOURCE_USAGE_READ_ONLY);
    dd.output = resVK(out, FFX_API_RESOURCE_STATE_UNORDERED_ACCESS, FFX_API_RESOURCE_USAGE_UAV);
    dd.jitterOffset = { 0.0f, 0.0f }; dd.motionVectorScale = { 1.0f, 1.0f };
    dd.renderSize = { RW, RH }; dd.upscaleSize = { UW, UH };
    dd.enableSharpening = false; dd.sharpness = 0.0f; dd.frameTimeDelta = 16.6f; dd.preExposure = 1.0f;
    dd.reset = true; dd.cameraNear = 0.1f; dd.cameraFar = 100.0f; dd.cameraFovAngleVertical = 0.9f;
    dd.viewSpaceToMetersFactor = 1.0f; dd.flags = 0;
    VkCommandBuffer dcb = VK_NULL_HANDLE;
    {
        VkCommandBufferAllocateInfo cai{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1 };
        p_vkAllocateCommandBuffers(dev, &cai, &dcb);
        VkCommandBufferBeginInfo bi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr };
        p_vkBeginCommandBuffer(dcb, &bi);
    }
    dd.commandList = dcb;
    printf("STAGE_DISPATCH_BEGIN\n");
    ffxReturnCode_t drc = pDispatch(&ctx, &dd.header);
    printf("DISPATCH rc=%d\n", (int)drc);
    p_vkEndCommandBuffer(dcb);
    {
        printf("STAGE_SUBMIT_BEGIN\n");
        VkSubmitInfo si{ VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &dcb, 0, nullptr };
        p_vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE); p_vkQueueWaitIdle(queue);
        printf("STAGE_SUBMIT_DONE\n");
    }
    if (drc != 0) { printf("RESULT %s DISPATCH_FAIL rc=%d\n", tag, (int)drc); pDestroy(&ctx, nullptr); return 9; }

    // ---- readback ----
    VkBuffer rb = VK_NULL_HANDLE; VkDeviceMemory rm = VK_NULL_HANDLE;
    VkDeviceSize outBytes = (VkDeviceSize)UW * UH * 8;
    makeBuffer(outBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, rb, rm);
    runCmd([&](VkCommandBuffer cb) {
        barrier(cb, out.image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        VkBufferImageCopy region{ 0, 0, 0, { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 }, { 0, 0, 0 }, { UW, UH, 1 } };
        p_vkCmdCopyImageToBuffer(cb, out.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb, 1, &region);
    });
    void* rp = nullptr; p_vkMapMemory(dev, rm, 0, outBytes, 0, &rp);
    const uint16_t* px = (const uint16_t*)rp;
    double sumR = 0, sumG = 0, sumB = 0; uint64_t nz = 0;
    for (size_t i = 0; i < (size_t)UW * UH; i++) {
        float r = halfToFloat(px[i * 4 + 0]), g = halfToFloat(px[i * 4 + 1]), b = halfToFloat(px[i * 4 + 2]);
        sumR += r; sumG += g; sumB += b; if (px[i * 4 + 0] || px[i * 4 + 1] || px[i * 4 + 2]) nz++;
    }
    double n = (double)UW * UH;
    printf("OUTPUT_STATS meanRGB=%.4f,%.4f,%.4f nonzero_px=%llu/%llu\n", sumR / n, sumG / n, sumB / n, (unsigned long long)nz, (unsigned long long)(UW * UH));
    writeBMP(bmpPath, px, UW, UH);
    p_vkUnmapMemory(dev, rm);
    pDestroy(&ctx, nullptr);
    printf("RESULT %s PASS create_rc=0 dispatch_rc=0 bmp=%s\n", tag, bmpPath);
    return 0;
}
