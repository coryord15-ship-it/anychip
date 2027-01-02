# ==== AnyChip card 12 census fix: cooperative-matrix properties with
# the corrected VkCooperativeMatrixPropertiesKHR sType (1000506001;
# the first census pass used 1000506002, the FEATURES sType). Dumps the
# raw bytes of the first config structs so the layout can be verified
# by eye, and re-reads cooperativeMatrixSupportedStages raw.
import base64
import ctypes
import json
import sys

RESULTS = {"job": "anychip-packed-dot-v2-census-fix", "devices": [],
           "errors": []}

COMP_TYPE = {0: "f16", 1: "f32", 2: "f64", 3: "s8", 4: "s16", 5: "s32",
             6: "s64", 7: "u8", 8: "u16", 9: "u32", 10: "u64",
             1000491000: "s8packedNV", 1000491001: "u8packedNV",
             1000491002: "e4m3NV", 1000491003: "e5m2NV"}
SCOPE = {1: "device", 2: "workgroup", 3: "subgroup", 5: "queue_family"}
STAGE_BITS = [(0x1, "vertex"), (0x20, "compute"), (0x800, "taskEXT"),
              (0x1000, "meshEXT")]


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

    app = AppInfo(0, None, b"anychip-census-fix", 0, b"anychip", 0,
                  (1 << 22) | (3 << 12))
    ici = InstanceCI(1, None, 0, ctypes.cast(ctypes.byref(app),
                                             ctypes.c_void_p),
                     0, None, 0, None)
    inst = ctypes.c_void_p()
    rc = vk.vkCreateInstance(ctypes.byref(ici), None, ctypes.byref(inst))
    if rc != 0:
        print(f"vkCreateInstance failed rc={rc}", flush=True)
        print("=== ANYCHIP-CENSUS-FIX DONE (status=done) ===", flush=True)
        return
    count = ctypes.c_uint32(0)
    vk.vkEnumeratePhysicalDevices(inst, ctypes.byref(count), None)
    devs = (ctypes.c_void_p * count.value)()
    vk.vkEnumeratePhysicalDevices(inst, ctypes.byref(count),
                                  ctypes.cast(devs, ctypes.c_void_p))
    vk.vkGetInstanceProcAddr.restype = ctypes.c_void_p
    vk.vkGetInstanceProcAddr.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    addr = vk.vkGetInstanceProcAddr(
        inst, b"vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR")
    coopmat_fn = None
    if addr:
        proto = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p,
                                 ctypes.POINTER(ctypes.c_uint32),
                                 ctypes.c_void_p)
        coopmat_fn = proto(addr)

    for i in range(count.value):
        phys = devs[i]
        props = ctypes.create_string_buffer(1024)
        vk.vkGetPhysicalDeviceProperties(phys, props)
        name = props[20:276].split(b"\x00")[0].decode("utf-8", "replace")
        rec = {"index": i, "name": name}

        # supported stages, raw
        cmp_buf = ctypes.create_string_buffer(64)
        ctypes.memmove(cmp_buf, (1000506000).to_bytes(4, "little",
                                                     signed=True), 4)
        p2 = ctypes.create_string_buffer(1024)
        ctypes.memmove(p2, (1000059001).to_bytes(4, "little", signed=True), 4)
        ctypes.memmove(ctypes.addressof(p2) + 8,
                       ctypes.addressof(cmp_buf).to_bytes(8, "little"), 8)
        try:
            vk.vkGetPhysicalDeviceProperties2(phys, p2)
            stages = int.from_bytes(cmp_buf[16:20], "little")
            rec["coopmat_supported_stages_raw"] = stages
            rec["coopmat_supported_stages"] = [
                n for b, n in STAGE_BITS if stages & b]
        except Exception as exc:
            rec["stages_error"] = f"{type(exc).__name__}: {exc}"

        if coopmat_fn is not None:
            ccnt = ctypes.c_uint32(0)
            rc2 = coopmat_fn(phys, ctypes.byref(ccnt), None)
            rec["config_count"] = ccnt.value
            rec["config_query_rc"] = rc2
            if rc2 == 0 and ccnt.value:
                cbuf = ctypes.create_string_buffer(48 * ccnt.value)
                for j in range(ccnt.value):
                    ctypes.memmove(ctypes.addressof(cbuf) + 48 * j,
                                   (1000506001).to_bytes(4, "little",
                                                         signed=True), 4)
                rc3 = coopmat_fn(phys, ctypes.byref(ccnt),
                                 ctypes.cast(cbuf, ctypes.c_void_p))
                rec["config_fill_rc"] = rc3
                raw = cbuf.raw
                rec["raw_hex_first_144"] = raw[:144].hex()
                cfgs = []
                if rc3 == 0:
                    for j in range(ccnt.value):
                        off = 48 * j
                        f = [int.from_bytes(raw[off + 16 + 4 * k:
                                                off + 20 + 4 * k],
                                            "little", signed=True)
                             for k in range(8)]
                        cfgs.append({
                            "M": f[0], "N": f[1], "K": f[2],
                            "A": COMP_TYPE.get(f[3], str(f[3])),
                            "B": COMP_TYPE.get(f[4], str(f[4])),
                            "C": COMP_TYPE.get(f[5], str(f[5])),
                            "R": COMP_TYPE.get(f[6], str(f[6])),
                            "scope": SCOPE.get(f[7], str(f[7]))})
                rec["configs"] = cfgs
        RESULTS["devices"].append(rec)
        print("CENSUSFIX " + json.dumps(rec, separators=(",", ":")),
              flush=True)
        print(f"PROGRESS label=censusfix done={i + 1} total={count.value} "
              f"value=dev{i}", flush=True)

    blob = json.dumps(RESULTS, separators=(",", ":")).encode()
    print("RESULTS_JSON_B64_BEGIN", flush=True)
    b64 = base64.b64encode(blob).decode()
    for i in range(0, len(b64), 1000):
        print(b64[i:i + 1000], flush=True)
    print("RESULTS_JSON_B64_END", flush=True)
    print("=== ANYCHIP-CENSUS-FIX DONE (status=done) ===", flush=True)


main()
