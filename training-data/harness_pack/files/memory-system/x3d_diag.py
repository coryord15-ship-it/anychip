# Diagnostic for the T5 X3D job: raw topology entries + affinity API.
import ctypes
import struct

k32 = ctypes.WinDLL("kernel32", use_last_error=True)
k32.GetCurrentProcess.restype = ctypes.c_void_p
k32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
k32.SetProcessAffinityMask.restype = ctypes.c_int
k32.GetProcessAffinityMask.argtypes = [ctypes.c_void_p,
                                       ctypes.POINTER(ctypes.c_size_t),
                                       ctypes.POINTER(ctypes.c_size_t)]
k32.GetProcessAffinityMask.restype = ctypes.c_int
k32.GetLogicalProcessorInformationEx.argtypes = [
    ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
k32.GetLogicalProcessorInformationEx.restype = ctypes.c_int

for rel_want, label in ((3, "cache"), (0, "core")):
    size = ctypes.c_ulong(0)
    k32.GetLogicalProcessorInformationEx(rel_want, None, ctypes.byref(size))
    print(f"{label}: bytes needed = {size.value}", flush=True)
    buf = ctypes.create_string_buffer(size.value)
    ok = k32.GetLogicalProcessorInformationEx(rel_want, buf,
                                              ctypes.byref(size))
    print(f"{label}: call ok = {ok}", flush=True)
    data = buf.raw
    off, count = 0, 0
    while off < size.value and count < 50:
        rel, sz = struct.unpack_from("<II", data, off)
        if sz == 0:
            print("  zero-size entry, stop", flush=True)
            break
        if rel_want == 3:
            level = data[off + 8]
            csize = struct.unpack_from("<I", data, off + 12)[0]
            mask = struct.unpack_from("<Q", data, off + 20)[0]
            print(f"  entry rel={rel} sz={sz} level={level} "
                  f"cacheSize={csize} mask={mask:#x}", flush=True)
        else:
            print(f"  entry rel={rel} sz={sz}", flush=True)
        off += sz
        count += 1

h = k32.GetCurrentProcess()
print("handle:", h, flush=True)
pm, sm = ctypes.c_size_t(0), ctypes.c_size_t(0)
ok = k32.GetProcessAffinityMask(h, ctypes.byref(pm), ctypes.byref(sm))
print(f"GetProcessAffinityMask ok={ok} process={pm.value:#x} "
      f"system={sm.value:#x}", flush=True)
ok = k32.SetProcessAffinityMask(h, ctypes.c_size_t(0xFFF))
print(f"SetProcessAffinityMask(0xfff) ok={ok} err={ctypes.get_last_error()}",
      flush=True)
pm2 = ctypes.c_size_t(0)
k32.GetProcessAffinityMask(h, ctypes.byref(pm2), ctypes.byref(sm))
print(f"after set: process={pm2.value:#x}", flush=True)
ok = k32.SetProcessAffinityMask(h, ctypes.c_size_t(pm.value))
print(f"restore ok={ok}", flush=True)
print("=== X3D DIAG DONE (status=done) ===", flush=True)
