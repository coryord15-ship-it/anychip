# ==== AnyChip card 12, stage 0: Vulkan capability census (standalone).
# Enumerates, per physical device, FROM THE DEVICE ITSELF:
#   - name / Vulkan version / subgroup size + supported operations
#   - device extension list (full count + the fast-path-relevant ones)
#   - VK_KHR_cooperative_matrix: supported stages + configuration list
#     (via vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)
#   - shader integer dot product feature (VK_KHR_shader_integer_dot_product
#     / core 1.3 features2 chain)
# No device is created; nothing is loaded. Prints CENSUS lines + a JSON
# blob in the established RESULTS_JSON_B64 envelope.
import base64
import ctypes
import json
import sys

RESULTS = {"job": "anychip-packed-dot-v2-census", "devices": [], "errors": []}

RELEVANT_EXTS = [
    "VK_KHR_cooperative_matrix",
    "VK_NV_cooperative_matrix",
    "VK_KHR_shader_integer_dot_product",
    "VK_EXT_shader_integer_dot_product",
    "VK_KHR_shader_float16_int8",
    "VK_KHR_16bit_storage",
    "VK_KHR_shader_bfloat16",
    "VK_EXT_shader_bfloat16",
    "VK_KHR_shader_subgroup_extended_types",
    "VK_KHR_shader_subgroup_uniform_control_flow",
    "VK_EXT_subgroup_size_control",
]

STAGE_BITS = [(0x1, "vertex"), (0x20, "compute"), (0x800, "taskEXT"),
              (0x1000, "meshEXT")]
SUBGROUP_OPS = [(1, "basic"), (2, "vote"), (4, "arithmetic"), (8, "ballot"),
                (16, "shuffle"), (32, "shuffle_relative"), (64, "clustered"),
                (128, "quad")]
COMP_TYPE = {0: "f16", 1: "f32", 2: "f64", 3: "s8", 4: "s16", 5: "s32",
             6: "s64", 7: "u8", 8: "u16", 9: "u32", 10: "u64",
             1000491000: "s8packedNV", 1000491001: "u8packedNV",
             1000491002: "e4m3NV", 1000491003: "e5m2NV"}
SCOPE = {1: "device", 2: "workgroup", 3: "subgroup", 5: "queue_family"}


def stages_str(bits):
    return [name for bit, name in STAGE_BITS if bits & bit]


def main():
    if sys.platform.startswith("win"):
        vk = ctypes.WinDLL("vulkan-1.dll")
    else:
        vk = ctypes.CDLL("libvulkan.so.1")

    class AppInfo(ctypes.Structure):
        _fields_ = [("sType", ctypes.c_int32), ("pNext", ctypes.c_void_p),
                    ("pApplicationName", ctypes.c_char_p),
                    ("applicationVersion", ctypes.c_uint32),
                    ("pEngineName", ctypes.c_char_p),
                    ("engineVersion", ctypes.c_uint32),
                    ("apiVersion", ctypes.c_uint32)]

    class InstanceCI(ctypes.Structure):
        _fields_ = [("sType", ctypes.c_int32), ("pNext", ctypes.c_void_p),
                    ("flags", ctypes.c_uint32),
                    ("pApplicationInfo", ctypes.c_void_p),
                    ("enabledLayerCount", ctypes.c_uint32),
                    ("ppEnabledLayerNames", ctypes.c_void_p),
                    ("enabledExtensionCount", ctypes.c_uint32),
                    ("ppEnabledExtensionNames", ctypes.c_void_p)]

    app = AppInfo(0, None, b"anychip-census", 0, b"anychip", 0,
                  (1 << 22) | (3 << 12))
    ici = InstanceCI(1, None, 0, ctypes.cast(ctypes.byref(app),
                                             ctypes.c_void_p),
                     0, None, 0, None)
    inst = ctypes.c_void_p()
    rc = vk.vkCreateInstance(ctypes.byref(ici), None, ctypes.byref(inst))
    if rc != 0:
        print(f"vkCreateInstance failed rc={rc}", flush=True)
        print("=== ANYCHIP-PACKED-DOT-V2-CENSUS DONE (status=done) ===",
              flush=True)
        return

    count = ctypes.c_uint32(0)
    vk.vkEnumeratePhysicalDevices(inst, ctypes.byref(count), None)
    devs = (ctypes.c_void_p * count.value)()
    vk.vkEnumeratePhysicalDevices(inst, ctypes.byref(count),
                                  ctypes.cast(devs, ctypes.c_void_p))

    vk.vkGetInstanceProcAddr.restype = ctypes.c_void_p
    vk.vkGetInstanceProcAddr.argtypes = [ctypes.c_void_p, ctypes.c_char_p]

    def get_proc(name):
        addr = vk.vkGetInstanceProcAddr(inst, name.encode())
        return addr

    coopmat_fn = None
    addr = get_proc("vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR")
    if addr:
        proto = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p,
                                 ctypes.POINTER(ctypes.c_uint32),
                                 ctypes.c_void_p)
        coopmat_fn = proto(addr)

    print(f"CENSUS devices={count.value}", flush=True)
    for i in range(count.value):
        phys = devs[i]
        rec = {"index": i}
        props = ctypes.create_string_buffer(1024)
        vk.vkGetPhysicalDeviceProperties(phys, props)
        api = int.from_bytes(props[0:4], "little")
        rec["api_version"] = f"{api >> 22}.{(api >> 12) & 0x3FF}.{api & 0xFFF}"
        rec["device_type"] = int.from_bytes(props[16:20], "little")
        rec["name"] = props[20:276].split(b"\x00")[0].decode(
            "utf-8", "replace")

        # --- subgroup properties via Properties2 chain ---
        # VkPhysicalDeviceSubgroupProperties: sType=1000094000
        sub = ctypes.create_string_buffer(64)
        ctypes.memmove(sub, (1000094000).to_bytes(4, "little", signed=True), 4)
        # pNext of subgroup struct = NULL already (zeroed buffer)
        p2 = ctypes.create_string_buffer(1024)
        ctypes.memmove(p2, (1000059001).to_bytes(4, "little", signed=True), 4)
        # pNext at offset 8 (after sType + padding)
        ctypes.memmove(ctypes.addressof(p2) + 8,
                       ctypes.addressof(sub).to_bytes(8, "little"), 8)
        try:
            vk.vkGetPhysicalDeviceProperties2(phys, p2)
            sg_size = int.from_bytes(sub[16:20], "little")
            sg_stages = int.from_bytes(sub[20:24], "little")
            sg_ops = int.from_bytes(sub[24:28], "little")
            rec["subgroup"] = {
                "size": sg_size,
                "stages": stages_str(sg_stages),
                "ops": [n for b, n in SUBGROUP_OPS if sg_ops & b],
            }
        except Exception as exc:
            rec["subgroup"] = {"error": f"{type(exc).__name__}: {exc}"}

        # --- device extensions ---
        ecnt = ctypes.c_uint32(0)
        vk.vkEnumerateDeviceExtensionProperties(phys, None,
                                                ctypes.byref(ecnt), None)
        ebuf = ctypes.create_string_buffer(260 * max(ecnt.value, 1))
        vk.vkEnumerateDeviceExtensionProperties(
            phys, None, ctypes.byref(ecnt),
            ctypes.cast(ebuf, ctypes.c_void_p))
        exts = []
        for j in range(ecnt.value):
            raw = ebuf[260 * j:260 * j + 256]
            exts.append(raw.split(b"\x00")[0].decode("utf-8", "replace"))
        rec["extension_count"] = len(exts)
        rec["relevant_extensions"] = {e: (e in exts) for e in RELEVANT_EXTS}

        # --- cooperative matrix (KHR) ---
        cm = {"extension_present": "VK_KHR_cooperative_matrix" in exts}
        if cm["extension_present"]:
            # VkPhysicalDeviceCooperativeMatrixPropertiesKHR sType=1000506000
            cmp_buf = ctypes.create_string_buffer(64)
            ctypes.memmove(cmp_buf,
                           (1000506000).to_bytes(4, "little", signed=True), 4)
            p2b = ctypes.create_string_buffer(1024)
            ctypes.memmove(p2b, (1000059001).to_bytes(4, "little",
                                                       signed=True), 4)
            ctypes.memmove(ctypes.addressof(p2b) + 8,
                           ctypes.addressof(cmp_buf).to_bytes(8, "little"), 8)
            try:
                vk.vkGetPhysicalDeviceProperties2(phys, p2b)
                cm_stages = int.from_bytes(cmp_buf[16:20], "little")
                cm["supported_stages"] = stages_str(cm_stages)
            except Exception as exc:
                cm["supported_stages"] = {"error": str(exc)}
            if coopmat_fn is not None:
                ccnt = ctypes.c_uint32(0)
                rc2 = coopmat_fn(phys, ctypes.byref(ccnt), None)
                cm["config_query_rc"] = rc2
                cm["config_count"] = ccnt.value
                if rc2 == 0 and ccnt.value:
                    # VkCooperativeMatrixPropertiesKHR: sType(4)+pad(4)+
                    # pNext(8)+M(4)+N(4)+K(4)+A(4)+B(4)+C(4)+R(4)+scope(4)
                    # = 48 bytes
                    cbuf = ctypes.create_string_buffer(48 * ccnt.value)
                    for j in range(ccnt.value):
                        ctypes.memmove(
                            ctypes.addressof(cbuf) + 48 * j,
                            (1000506002).to_bytes(4, "little",
                                                  signed=True), 4)
                    rc3 = coopmat_fn(phys, ctypes.byref(ccnt),
                                     ctypes.cast(cbuf, ctypes.c_void_p))
                    cm["config_fill_rc"] = rc3
                    cfgs = []
                    if rc3 == 0:
                        for j in range(ccnt.value):
                            off = 48 * j
                            vals = [int.from_bytes(
                                cbuf[off + 16 + 4 * k: off + 20 + 4 * k],
                                "little", signed=True) for k in range(7)]
                            scope = int.from_bytes(
                                cbuf[off + 44:off + 48], "little",
                                signed=True)
                            cfgs.append({
                                "M": vals[0], "N": vals[1], "K": vals[2],
                                "A": COMP_TYPE.get(vals[3], str(vals[3])),
                                "B": COMP_TYPE.get(vals[4], str(vals[4])),
                                "C": COMP_TYPE.get(vals[5], str(vals[5])),
                                "R": COMP_TYPE.get(vals[6], str(vals[6])),
                                "scope": SCOPE.get(scope, str(scope))})
                    cm["configs"] = cfgs
            else:
                cm["configs"] = "proc addr unavailable"
        rec["cooperative_matrix"] = cm

        # --- integer dot product feature via Features2 chain ---
        # VkPhysicalDeviceShaderIntegerDotProductFeatures sType=1000280000
        dot = ctypes.create_string_buffer(64)
        ctypes.memmove(dot, (1000280000).to_bytes(4, "little", signed=True), 4)
        f2 = ctypes.create_string_buffer(512)
        ctypes.memmove(f2, (1000059000).to_bytes(4, "little", signed=True), 4)
        ctypes.memmove(ctypes.addressof(f2) + 8,
                       ctypes.addressof(dot).to_bytes(8, "little"), 8)
        try:
            vk.vkGetPhysicalDeviceFeatures2(phys, f2)
            rec["shader_integer_dot_product"] = bool(
                int.from_bytes(dot[16:20], "little"))
        except Exception as exc:
            rec["shader_integer_dot_product"] = {
                "error": f"{type(exc).__name__}: {exc}"}

        RESULTS["devices"].append(rec)
        print("CENSUS " + json.dumps(rec, separators=(",", ":")), flush=True)
        print(f"PROGRESS label=census done={i + 1} total={count.value} "
              f"value=dev{i}", flush=True)

    blob = json.dumps(RESULTS, separators=(",", ":")).encode()
    print("RESULTS_JSON_B64_BEGIN", flush=True)
    b64 = base64.b64encode(blob).decode()
    for i in range(0, len(b64), 1000):
        print(b64[i:i + 1000], flush=True)
    print("RESULTS_JSON_B64_END", flush=True)
    print("=== ANYCHIP-PACKED-DOT-V2-CENSUS DONE (status=done) ===",
          flush=True)


main()
