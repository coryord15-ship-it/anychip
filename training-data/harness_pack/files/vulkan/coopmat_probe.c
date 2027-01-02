/* coopmat_probe.c - battery session 5, #1701 part 1.
 * Enumerate VK_KHR_cooperative_matrix properties on the device
 * whose name contains DEVNAME (default "9070"); print every
 * config, flag FP8 component types. Also reports float8 /
 * cooperative-matrix extension presence. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>
#define CK(x) do { VkResult r = (x); if (r != VK_SUCCESS) { \
    fprintf(stderr, "VKFAIL %d line %d\n", r, __LINE__); exit(2); } } while (0)

/* The box's Vulkan headers predate these enum names; values are
 * the Vulkan registry's (appended in order to VkComponentTypeKHR).
 * Raw ints are printed with every config so labels stay checkable. */
#ifndef VK_COMPONENT_TYPE_BFLOAT16_KHR
#define VK_COMPONENT_TYPE_BFLOAT16_KHR ((VkComponentTypeKHR)1000491011)
#endif
#ifndef VK_COMPONENT_TYPE_FLOAT8_E4M3_KHR
#define VK_COMPONENT_TYPE_FLOAT8_E4M3_KHR ((VkComponentTypeKHR)1000491012)
#endif
#ifndef VK_COMPONENT_TYPE_FLOAT8_E5M2_KHR
#define VK_COMPONENT_TYPE_FLOAT8_E5M2_KHR ((VkComponentTypeKHR)1000491013)
#endif

static const char *ct(VkComponentTypeKHR t) {
    switch (t) {
        case VK_COMPONENT_TYPE_FLOAT16_KHR: return "f16";
        case VK_COMPONENT_TYPE_FLOAT32_KHR: return "f32";
        case VK_COMPONENT_TYPE_FLOAT64_KHR: return "f64";
        case VK_COMPONENT_TYPE_SINT8_KHR: return "i8";
        case VK_COMPONENT_TYPE_SINT16_KHR: return "i16";
        case VK_COMPONENT_TYPE_SINT32_KHR: return "i32";
        case VK_COMPONENT_TYPE_SINT64_KHR: return "i64";
        case VK_COMPONENT_TYPE_UINT8_KHR: return "u8";
        case VK_COMPONENT_TYPE_UINT16_KHR: return "u16";
        case VK_COMPONENT_TYPE_UINT32_KHR: return "u32";
        case VK_COMPONENT_TYPE_UINT64_KHR: return "u64";
        case VK_COMPONENT_TYPE_BFLOAT16_KHR: return "bf16";
        case VK_COMPONENT_TYPE_FLOAT8_E4M3_KHR: return "f8e4m3";
        case VK_COMPONENT_TYPE_FLOAT8_E5M2_KHR: return "f8e5m2";
        default: return "other";
    }
}
static int is_fp8(VkComponentTypeKHR t) {
    return t == VK_COMPONENT_TYPE_FLOAT8_E4M3_KHR ||
           t == VK_COMPONENT_TYPE_FLOAT8_E5M2_KHR;
}
/* Final-spec (extension-numbered) decoding, for when the driver
 * is newer than the box's headers: 1000491000=f16, 1000491001=f32,
 * 1000491002=f64, ...1003..1010 = i8,i16,i32,i64,u8,u16,u32,u64,
 * 1000491011=bf16, 1000491012=f8e4m3, 1000491013=f8e5m2. */
static const char *cte(int t) {
    switch (t) {
        case 1000491000: return "f16";
        case 1000491001: return "f32";
        case 1000491002: return "f64";
        case 1000491003: return "i8";
        case 1000491004: return "i16";
        case 1000491005: return "i32";
        case 1000491006: return "i64";
        case 1000491007: return "u8";
        case 1000491008: return "u16";
        case 1000491009: return "u32";
        case 1000491010: return "u64";
        case 1000491011: return "bf16";
        case 1000491012: return "f8e4m3";
        case 1000491013: return "f8e5m2";
        default: return "?";
    }
}
int main(void) {
    VkApplicationInfo app = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .apiVersion = VK_API_VERSION_1_3 };
    VkInstanceCreateInfo ici = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app };
    VkInstance inst; CK(vkCreateInstance(&ici, NULL, &inst));
    uint32_t nd = 0; CK(vkEnumeratePhysicalDevices(inst, &nd, NULL));
    VkPhysicalDevice *ds = calloc(nd, sizeof *ds);
    CK(vkEnumeratePhysicalDevices(inst, &nd, ds));
    const char *want = getenv("DEVNAME"); if (!want) want = "9070";
    VkPhysicalDevice phys = ds[0];
    for (uint32_t i = 0; i < nd; i++) {
        VkPhysicalDeviceProperties pr; vkGetPhysicalDeviceProperties(ds[i], &pr);
        printf("DEV %u %s\n", i, pr.deviceName);
        if (strstr(pr.deviceName, want)) phys = ds[i];
    }
    VkPhysicalDeviceProperties pr; vkGetPhysicalDeviceProperties(phys, &pr);
    printf("USING %s\n", pr.deviceName);
    uint32_t ne = 0; CK(vkEnumerateDeviceExtensionProperties(phys, NULL, &ne, NULL));
    VkExtensionProperties *ex = calloc(ne, sizeof *ex);
    CK(vkEnumerateDeviceExtensionProperties(phys, NULL, &ne, ex));
    int has_cm = 0, has_f8 = 0;
    for (uint32_t i = 0; i < ne; i++) {
        if (!strcmp(ex[i].extensionName, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME)) has_cm = 1;
        if (!strcmp(ex[i].extensionName, "VK_EXT_shader_float8")) has_f8 = 1;
    }
    printf("EXT cooperative_matrix=%d shader_float8_ext=%d\n", has_cm, has_f8);
    if (!has_cm) { printf("COOPMAT ABSENT\n"); return 0; }
    PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR getp =
        (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)
        vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
    if (!getp) { printf("COOPMAT FN MISSING\n"); return 0; }
    uint32_t np = 0;
    CK(getp(phys, &np, NULL));
    VkCooperativeMatrixPropertiesKHR *ps = calloc(np, sizeof *ps);
    for (uint32_t i = 0; i < np; i++)
        ps[i].sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
    CK(getp(phys, &np, ps));
    printf("COOPMAT CONFIGS %u\n", np);
    int fp8n = 0;
    for (uint32_t i = 0; i < np; i++) {
        VkCooperativeMatrixPropertiesKHR *p = &ps[i];
        int f8 = is_fp8(p->AType) || is_fp8(p->BType) ||
                 (int)p->AType == 1000491012 || (int)p->AType == 1000491013 ||
                 (int)p->BType == 1000491012 || (int)p->BType == 1000491013;
        if (f8) fp8n++;
        printf("CFG scope=%d %ux%ux%u A=%s/%s(%d) B=%s/%s(%d) C=%s/%s(%d) acc=%s/%s(%d) sat=%d%s\n",
               (int)p->scope, p->MSize, p->NSize, p->KSize,
               ct(p->AType), cte((int)p->AType), (int)p->AType,
               ct(p->BType), cte((int)p->BType), (int)p->BType,
               ct(p->CType), cte((int)p->CType), (int)p->CType,
               ct(p->ResultType), cte((int)p->ResultType), (int)p->ResultType,
               (int)p->saturatingAccumulation, f8 ? " FP8" : "");
    }
    printf("FP8 CONFIGS %d\n", fp8n);
    return 0;
}
