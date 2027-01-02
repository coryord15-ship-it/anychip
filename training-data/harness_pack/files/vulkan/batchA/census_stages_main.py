# ==== AnyChip card 12 census micro-job: cooperative-matrix supported
# stages (Properties2) + features (Features2), no config-array fill.
import ctypes
import json
import sys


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

    app = AppInfo(0, None, b"anychip-census-stages", 0, b"anychip", 0,
                  (1 << 22) | (3 << 12))
    ici = InstanceCI(1, None, 0, ctypes.cast(ctypes.byref(app),
                                             ctypes.c_void_p),
                     0, None, 0, None)
    inst = ctypes.c_void_p()
    if vk.vkCreateInstance(ctypes.byref(ici), None,
                           ctypes.byref(inst)) != 0:
        print("vkCreateInstance failed", flush=True)
        print("=== ANYCHIP-CENSUS-STAGES DONE (status=done) ===", flush=True)
        return
    count = ctypes.c_uint32(0)
    vk.vkEnumeratePhysicalDevices(inst, ctypes.byref(count), None)
    devs = (ctypes.c_void_p * count.value)()
    vk.vkEnumeratePhysicalDevices(inst, ctypes.byref(count),
                                  ctypes.cast(devs, ctypes.c_void_p))
    STAGE_BITS = [(0x1, "vertex"), (0x20, "compute"), (0x800, "taskEXT"),
                  (0x1000, "meshEXT")]
    for i in range(count.value):
        phys = devs[i]
        props = ctypes.create_string_buffer(1024)
        vk.vkGetPhysicalDeviceProperties(phys, props)
        name = props[20:276].split(b"\x00")[0].decode("utf-8", "replace")
        # Properties2 + coopmat properties (sType 1000506000)
        cmp_buf = ctypes.create_string_buffer(64)
        ctypes.memmove(cmp_buf, (1000506000).to_bytes(4, "little",
                                                     signed=True), 4)
        p2 = ctypes.create_string_buffer(1200)
        ctypes.memmove(p2, (1000059001).to_bytes(4, "little", signed=True), 4)
        ctypes.memmove(ctypes.addressof(p2) + 8,
                       ctypes.addressof(cmp_buf).to_bytes(8, "little"), 8)
        stages = None
        try:
            vk.vkGetPhysicalDeviceProperties2(phys, p2)
            stages = int.from_bytes(cmp_buf[16:20], "little")
        except Exception as exc:
            stages = f"error {exc}"
        # Features2 + coopmat features (sType 1000506002)
        feat = ctypes.create_string_buffer(64)
        ctypes.memmove(feat, (1000506002).to_bytes(4, "little",
                                                  signed=True), 4)
        f2 = ctypes.create_string_buffer(512)
        ctypes.memmove(f2, (1000059000).to_bytes(4, "little", signed=True), 4)
        ctypes.memmove(ctypes.addressof(f2) + 8,
                       ctypes.addressof(feat).to_bytes(8, "little"), 8)
        feats = None
        try:
            vk.vkGetPhysicalDeviceFeatures2(phys, f2)
            feats = {"cooperativeMatrix": bool(
                int.from_bytes(feat[16:20], "little")),
                "cooperativeMatrixRobustBufferAccess": bool(
                    int.from_bytes(feat[20:24], "little"))}
        except Exception as exc:
            feats = f"error {exc}"
        rec = {"index": i, "name": name, "coopmat_stages_raw": stages,
               "coopmat_stages": ([n for b, n in STAGE_BITS
                                   if isinstance(stages, int) and stages & b]
                                  if isinstance(stages, int) else stages),
               "coopmat_features": feats}
        print("STAGES " + json.dumps(rec), flush=True)
        print(f"PROGRESS label=stages done={i + 1} total={count.value} "
              f"value=dev{i}", flush=True)
    print("=== ANYCHIP-CENSUS-STAGES DONE (status=done) ===", flush=True)


main()
