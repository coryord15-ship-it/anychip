# ==== AnyChip card 12 census diagnostic: dump the RAW bytes of the
# cooperative-matrix config array into an oversized buffer (96 bytes
# per config, no sType preset) so the true struct stride can be read
# off the hex offline. Oversized allocation = no heap overflow whatever
# stride the driver uses.
import ctypes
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

    app = AppInfo(0, None, b"anychip-census-hex", 0, b"anychip", 0,
                  (1 << 22) | (3 << 12))
    ici = InstanceCI(1, None, 0, ctypes.cast(ctypes.byref(app),
                                             ctypes.c_void_p),
                     0, None, 0, None)
    inst = ctypes.c_void_p()
    rc = vk.vkCreateInstance(ctypes.byref(ici), None, ctypes.byref(inst))
    if rc != 0:
        print(f"vkCreateInstance failed rc={rc}", flush=True)
        print("=== ANYCHIP-CENSUS-HEX DONE (status=done) ===", flush=True)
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
    if not addr:
        print("COOPMAT PROC UNAVAILABLE", flush=True)
        print("=== ANYCHIP-CENSUS-HEX DONE (status=done) ===", flush=True)
        return
    proto = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p,
                             ctypes.POINTER(ctypes.c_uint32),
                             ctypes.c_void_p)
    coopmat_fn = proto(addr)

    for i in range(count.value):
        phys = devs[i]
        props = ctypes.create_string_buffer(1024)
        vk.vkGetPhysicalDeviceProperties(phys, props)
        name = props[20:276].split(b"\x00")[0].decode("utf-8", "replace")
        ccnt = ctypes.c_uint32(0)
        rc2 = coopmat_fn(phys, ctypes.byref(ccnt), None)
        print(f"DEV {i} {name} count={ccnt.value} rc={rc2}", flush=True)
        if rc2 == 0 and ccnt.value:
            n = ccnt.value
            buf = ctypes.create_string_buffer(96 * n)
            # preset the corrected config sType at BOTH candidate
            # strides' first slot only; the rest stays zero - the AMD
            # driver filled regardless of sType in census pass 1.
            ctypes.memmove(buf, (1000506001).to_bytes(4, "little",
                                                      signed=True), 4)
            cnt2 = ctypes.c_uint32(n)
            rc3 = coopmat_fn(phys, ctypes.byref(cnt2),
                             ctypes.cast(buf, ctypes.c_void_p))
            print(f"FILL rc={rc3} count_after={cnt2.value}", flush=True)
            raw = buf.raw
            words = [int.from_bytes(raw[4 * k:4 * k + 4], "little",
                                    signed=True)
                     for k in range(len(raw) // 4)]
            print("WORDS " + " ".join(str(w) for w in words), flush=True)
        print(f"PROGRESS label=censushex done={i + 1} total={count.value} "
              f"value=dev{i}", flush=True)
    print("=== ANYCHIP-CENSUS-HEX DONE (status=done) ===", flush=True)


main()
