"""x3d_placement.py - AnyChip X3D placement layer (STAGING copy).

Implements design (f1) from DESIGNS.md: the registry's single "cpu"
device splits into two pseudo-devices on the Ryzen 9 9900X3D -

    cpu_cache = logical processors 0-11   (V-Cache CCD)
    cpu_freq  = logical processors 12-23  (frequency CCD)

and CPU work is routed by workload shape, per paper test T5
(measured Dec 26, 2026): latency/gather-shaped work runs 1.64x
faster on the cache CCD (48 MB pointer chase 63.5 vs 103.9 ns/step),
while dense GEMM prefers the frequency CCD by ~10% (722.8 vs 656.0
GFLOPS). Unpinned remains the fallback for shapes with no measured
route - never the silent default for measured ones.

This file lives in the probes staging area, NOT in the repo. The
repo copy changes only on Cory's word, like every repo change.

Windows-only (process affinity via kernel32), matching the Joe Link
job environment where placement is applied.
"""
import ctypes

# --- device table ---------------------------------------------------
# Masks come from the SMT layout (12 LPs per CCD, threads interleaved
# per core); the V-Cache side (LPs 0-11) was identified by the T5
# pointer chase itself, not by assumption - L3 enumeration returns
# nothing usable on this stack (measured).
DEVICES = {
    "cpu_cache": {"lps": list(range(0, 12)), "mask": 0x000FFF,
                  "kind": "ccd", "note": "V-Cache CCD (T5 chase winner)"},
    "cpu_freq": {"lps": list(range(12, 24)), "mask": 0xFFF000,
                 "kind": "ccd", "note": "frequency CCD (T5 GEMM winner)"},
}

# --- routing table --------------------------------------------------
# workload shape -> device. Shapes not listed here have no measured
# route and fall back to unpinned.
ROUTES = {
    "pointer_chase": "cpu_cache",   # latency-bound, cache-resident
    "gather": "cpu_cache",          # gather-shaped (Q-tip CPU experts)
    "latency": "cpu_cache",
    "dense_gemm": "cpu_freq",       # dense fp32 GEMM
    "gemm": "cpu_freq",
}


def route(workload_shape):
    """Device name for a workload shape, or None (unpinned fallback)."""
    return ROUTES.get(workload_shape)


def mask_for(device):
    return DEVICES[device]["mask"]


_k32 = ctypes.WinDLL("kernel32", use_last_error=True)
_k32.GetCurrentProcess.restype = ctypes.c_void_p
_k32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
_k32.SetProcessAffinityMask.restype = ctypes.c_int
_k32.GetProcessAffinityMask.argtypes = [
    ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t),
    ctypes.POINTER(ctypes.c_size_t)]
_k32.GetProcessAffinityMask.restype = ctypes.c_int


def get_affinity():
    pm, sm = ctypes.c_size_t(0), ctypes.c_size_t(0)
    ok = _k32.GetProcessAffinityMask(_k32.GetCurrentProcess(),
                                     ctypes.byref(pm), ctypes.byref(sm))
    if not ok:
        raise OSError("GetProcessAffinityMask failed")
    return pm.value


def set_affinity(mask):
    prev = get_affinity()
    ok = _k32.SetProcessAffinityMask(_k32.GetCurrentProcess(),
                                     ctypes.c_size_t(mask))
    if not ok:
        raise OSError(f"SetProcessAffinityMask({mask:#x}) failed "
                      f"err={ctypes.get_last_error()}")
    return prev


def place(workload_shape):
    """Pin the current process for a workload shape through the
    routing table. Returns (device, mask, prev_mask); device is None
    when the shape has no measured route (caller runs unpinned)."""
    device = route(workload_shape)
    if device is None:
        return None, None, get_affinity()
    mask = mask_for(device)
    prev = set_affinity(mask)
    return device, mask, prev


def verify(mask):
    """True when the live process affinity equals the given mask."""
    return get_affinity() == mask
