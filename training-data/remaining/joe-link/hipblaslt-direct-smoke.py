# hipblaslt-direct-smoke.py -- smoke probe #2
# (diagnostic, NOT a benchmark). Questions:
#  1. Does libhipblaslt.dll exist in the production
#     venv bin, and what is its sha256?
#  2. Full loaded-module enumeration after torch.mm
#     (is any blaslt module hiding under another
#     name?)
#  3. Does DIRECT hipBLASLt via ctypes work on this
#     stack: hipblasLtCreate, heuristic query,
#     hipblasLtMatmul at M=640, FP16 and BF16,
#     correct vs a CPU FP32 reference on the Nov 28
#     signed inputs?
# Timings are routing signals only, never results.
# ASCII only. Production venv only. No installs.
import ctypes
import hashlib
import os
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

BIN = Path(r"D:\YourProject\gpu-driver-research"
           r"\windows\venv-rocm10\Lib\site-packages"
           r"\_rocm_sdk_libraries\bin")

# hipDataType (library_types.h, mirrors CUDA):
HIP_R_32F = 0
HIP_R_16F = 2
HIP_R_16BF_CANDIDATES = [14, 23]
# hipblasComputeType_t (hipblas-common.h):
HIPBLAS_COMPUTE_32F = 2
HIPBLAS_OP_N = 111
DESC_TRANSA = 0
DESC_TRANSB = 1


def say(m=""):
    print(m, flush=True)


def sha256_file(path):
    h = hashlib.sha256()
    with open(str(path), "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def loaded_dll_path(name):
    k32 = ctypes.windll.kernel32
    k32.GetModuleHandleW.restype = ctypes.c_void_p
    k32.GetModuleHandleW.argtypes = [ctypes.c_wchar_p]
    k32.GetModuleFileNameW.restype = ctypes.c_uint
    k32.GetModuleFileNameW.argtypes = [
        ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint]
    h = k32.GetModuleHandleW(name)
    if not h:
        return None
    buf = ctypes.create_unicode_buffer(32768)
    n = k32.GetModuleFileNameW(h, buf, 32768)
    return buf.value if n else None


def all_modules_blas():
    psapi = ctypes.WinDLL("psapi")
    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    psapi.EnumProcessModulesEx.restype = ctypes.c_int
    psapi.EnumProcessModulesEx.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_uint, ctypes.POINTER(ctypes.c_uint),
        ctypes.c_uint]
    psapi.GetModuleFileNameExW.restype = ctypes.c_uint
    psapi.GetModuleFileNameExW.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_wchar_p, ctypes.c_uint]
    proc = k32.GetCurrentProcess()
    arr = (ctypes.c_void_p * 2048)()
    needed = ctypes.c_uint(0)
    ok = psapi.EnumProcessModulesEx(
        proc, arr, ctypes.sizeof(arr),
        ctypes.byref(needed), 0x03)
    if not ok:
        return ["(EnumProcessModulesEx failed)"]
    count = needed.value // ctypes.sizeof(
        ctypes.c_void_p)
    out = []
    for i in range(min(count, 2048)):
        buf = ctypes.create_unicode_buffer(1024)
        n = psapi.GetModuleFileNameExW(
            proc, arr[i], buf, 1024)
        if n:
            p = buf.value
            low = p.lower()
            if "blas" in low or "hip" in low or \
                    "roc" in low:
                out.append(p)
    return out


class Algo(ctypes.Structure):
    _fields_ = [("data", ctypes.c_uint8 * 16),
                ("max_workspace_bytes",
                 ctypes.c_size_t)]


class HeuristicResult(ctypes.Structure):
    _fields_ = [("algo", Algo),
                ("workspaceSize", ctypes.c_size_t),
                ("state", ctypes.c_int),
                ("wavesCount", ctypes.c_float),
                ("reserved", ctypes.c_int * 4)]


def main():
    say("HIPBLASLT DIRECT SMOKE -- production venv")
    say("struct sizes: Algo=%d HeuristicResult=%d" % (
        ctypes.sizeof(Algo),
        ctypes.sizeof(HeuristicResult)))
    say("")
    say("== bin inventory (blas) ==")
    for p in sorted(BIN.glob("*blas*")):
        say("  %s (%d B)" % (p.name, p.stat().st_size))
    lt_path = BIN / "libhipblaslt.dll"
    say("libhipblaslt.dll exists: %s" % lt_path.exists())
    if lt_path.exists():
        say("libhipblaslt.dll sha256: %s" %
            sha256_file(lt_path))

    import numpy as np
    import torch
    say("torch: %s" % torch.__version__)
    a = torch.zeros(4096, 4096, dtype=torch.float16,
                    device="cuda")
    b = torch.zeros(4096, 4096, dtype=torch.float16,
                    device="cuda")
    c = torch.zeros(4096, 4096, dtype=torch.float16,
                    device="cuda")
    for _ in range(5):
        torch.mm(a, b, out=c)
    torch.cuda.synchronize()
    del a, b, c
    torch.cuda.empty_cache()
    say("")
    say("== loaded modules after torch.mm "
        "(blas/hip/roc) ==")
    for p in all_modules_blas():
        say("  " + p)
    say("GetModuleHandle libhipblaslt.dll: %s" % (
        loaded_dll_path("libhipblaslt.dll"),))

    say("")
    say("== direct hipBLASLt via ctypes ==")
    try:
        os.add_dll_directory(str(BIN))
    except Exception as e:
        say("add_dll_directory failed: %r" % (e,))
    lib = ctypes.CDLL(str(lt_path))
    VPP = ctypes.POINTER(ctypes.c_void_p)
    VP = ctypes.c_void_p
    lib.hipblasLtCreate.restype = ctypes.c_int
    lib.hipblasLtCreate.argtypes = [VPP]
    lib.hipblasLtGetVersion.restype = ctypes.c_int
    lib.hipblasLtGetVersion.argtypes = [
        VP, ctypes.POINTER(ctypes.c_int)]
    lib.hipblasLtMatmulDescCreate.restype = \
        ctypes.c_int
    lib.hipblasLtMatmulDescCreate.argtypes = [
        VPP, ctypes.c_int, ctypes.c_int]
    lib.hipblasLtMatmulDescSetAttribute.restype = \
        ctypes.c_int
    lib.hipblasLtMatmulDescSetAttribute.argtypes = [
        VP, ctypes.c_int, VP, ctypes.c_size_t]
    lib.hipblasLtMatrixLayoutCreate.restype = \
        ctypes.c_int
    lib.hipblasLtMatrixLayoutCreate.argtypes = [
        VPP, ctypes.c_int, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_int64]
    lib.hipblasLtMatmulPreferenceCreate.restype = \
        ctypes.c_int
    lib.hipblasLtMatmulPreferenceCreate.argtypes = \
        [VPP]
    lib.hipblasLtMatmulAlgoGetHeuristic.restype = \
        ctypes.c_int
    lib.hipblasLtMatmulAlgoGetHeuristic.argtypes = [
        VP, VP, VP, VP, VP, VP, VP, ctypes.c_int,
        ctypes.POINTER(HeuristicResult),
        ctypes.POINTER(ctypes.c_int)]
    lib.hipblasLtMatmul.restype = ctypes.c_int
    lib.hipblasLtMatmul.argtypes = [
        VP, VP, VP, VP, VP, VP, VP, VP, VP, VP, VP,
        VP, ctypes.POINTER(Algo), VP,
        ctypes.c_size_t, VP]

    handle = VP()
    rc = lib.hipblasLtCreate(ctypes.byref(handle))
    say("hipblasLtCreate rc=%d handle=%s" % (
        rc, handle))
    if rc != 0:
        say("SMOKE FAILED at create")
        return 1
    ver = ctypes.c_int(0)
    rc = lib.hipblasLtGetVersion(handle,
                                 ctypes.byref(ver))
    say("hipblasLtGetVersion rc=%d version=%d" % (
        rc, ver.value))
    stream = VP(torch.cuda.current_stream().cuda_stream)
    alpha = ctypes.c_float(1.0)
    beta = ctypes.c_float(0.0)
    pa = ctypes.cast(ctypes.byref(alpha), VP)
    pb = ctypes.cast(ctypes.byref(beta), VP)

    def run_case(dname, dtype_enum, torch_dtype,
                 decode):
        m, n, k = 640, 4096, 4096
        say("")
        say("-- case %s (hipDataType=%d) M=%d --" % (
            dname, dtype_enum, m))
        desc = VP()
        rc = lib.hipblasLtMatmulDescCreate(
            ctypes.byref(desc), HIPBLAS_COMPUTE_32F,
            HIP_R_32F)
        say("  desc create rc=%d" % rc)
        if rc != 0:
            return False
        for attr in (DESC_TRANSA, DESC_TRANSB):
            v = ctypes.c_int(HIPBLAS_OP_N)
            rc = lib.hipblasLtMatmulDescSetAttribute(
                desc, attr, ctypes.byref(v), 4)
            say("  set trans attr %d rc=%d" % (
                attr, rc))
        layouts = {}
        ok = True
        for tag, rows, cols in (("A", m, k),
                                ("B", k, n),
                                ("CD", m, n)):
            lay = VP()
            rc = lib.hipblasLtMatrixLayoutCreate(
                ctypes.byref(lay), dtype_enum,
                rows, cols, rows)
            say("  layout %s rc=%d" % (tag, rc))
            if rc != 0:
                ok = False
            layouts[tag] = lay
        if not ok:
            return False
        pref = VP()
        rc = lib.hipblasLtMatmulPreferenceCreate(
            ctypes.byref(pref))
        say("  pref create rc=%d" % rc)
        results = (HeuristicResult * 1)()
        ret = ctypes.c_int(0)
        rc = lib.hipblasLtMatmulAlgoGetHeuristic(
            handle, desc, layouts["A"], layouts["B"],
            layouts["CD"], layouts["CD"], pref, 1,
            results, ctypes.byref(ret))
        r0 = results[0]
        algo_ints = list(ctypes.cast(
            r0.algo.data, ctypes.POINTER(
                ctypes.c_int * 4)).contents)
        say("  heuristic rc=%d returned=%d state=%d "
            "workspace=%d waves=%.2f" % (
                rc, ret.value, r0.state,
                r0.workspaceSize, r0.wavesCount))
        say("  algo data int32s: %s "
            "max_workspace_bytes=%d" % (
                algo_ints, r0.algo.max_workspace_bytes))
        if rc != 0 or ret.value < 1 or r0.state != 0:
            say("  heuristic FAILED")
            return False
        # signed inputs, Nov 28 scheme
        rng = np.random.default_rng(20261128 + m)
        a_s = (rng.integers(0, 2, size=(m, k),
                            dtype=np.int8) * 2 - 1)
        b_s = (rng.integers(0, 2, size=(k, n),
                            dtype=np.int8) * 2 - 1)
        a_f = a_s.astype(np.float32) / 128.0
        b_f = b_s.astype(np.float32) / 128.0
        del a_s, b_s
        A = torch.from_numpy(a_f).to(
            device="cuda", dtype=torch_dtype)
        B = torch.from_numpy(b_f).to(
            device="cuda", dtype=torch_dtype)
        A1 = A.t().reshape(-1).contiguous()
        B1 = B.t().reshape(-1).contiguous()
        D = torch.zeros(m * n, dtype=torch_dtype,
                        device="cuda")
        ws = None
        ws_ptr = None
        if r0.workspaceSize > 0:
            ws = torch.empty(int(r0.workspaceSize),
                             dtype=torch.uint8,
                             device="cuda")
            ws_ptr = VP(ws.data_ptr())
        algo_ptr = ctypes.pointer(r0.algo)

        def call(algo):
            return lib.hipblasLtMatmul(
                handle, desc, pa, VP(A1.data_ptr()),
                layouts["A"], VP(B1.data_ptr()),
                layouts["B"], pb, VP(D.data_ptr()),
                layouts["CD"], VP(D.data_ptr()),
                layouts["CD"], algo, ws_ptr,
                r0.workspaceSize, stream)

        rc = call(algo_ptr)
        torch.cuda.synchronize()
        say("  matmul (heuristic algo) rc=%d" % rc)
        if rc != 0:
            return False
        rc_null = call(None)
        torch.cuda.synchronize()
        say("  matmul (NULL algo) rc=%d" % rc_null)
        times = []
        for _ in range(5):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            for _ in range(3):
                call(algo_ptr)
            e.record()
            e.synchronize()
            times.append(s.elapsed_time(e) / 3.0)
        times.sort()
        med = times[len(times) // 2]
        tf = (2.0 * m * n * k) / (med / 1e3) / 1e12
        say("  M=640 %s routing signal: %.1f TF "
            "(median %.4f ms)" % (dname, tf, med))
        flat = D.view(torch.uint16).cpu().numpy()
        got = decode(flat, m, n)
        ref = a_f @ b_f
        maxdiff = float(np.max(np.abs(
            got.astype(np.float32) - ref)))
        say("  correctness vs CPU FP32 ref: "
            "max abs diff = %.6g" % maxdiff)
        say("  libhipblaslt.dll loaded from: %s" % (
            loaded_dll_path("libhipblaslt.dll"),))
        del A, B, A1, B1, D, ws
        torch.cuda.empty_cache()
        return maxdiff == 0.0

    def decode_fp16(flat, m, n):
        bits = flat.view(np.uint16)
        return bits.reshape((n, m)).T.copy().view(
            np.float16)

    def decode_bf16(flat, m, n):
        bits = flat.view(np.uint16)
        u = bits.reshape((n, m)).T.copy().astype(
            np.uint32) << 16
        return u.view(np.float32)

    ok16 = run_case("fp16", HIP_R_16F,
                    torch.float16, decode_fp16)
    say("FP16 CASE OK: %s" % ok16)
    okbf = False
    for cand in HIP_R_16BF_CANDIDATES:
        okbf = run_case("bf16", cand,
                        torch.bfloat16, decode_bf16)
        say("BF16 CASE (type=%d) OK: %s" % (
            cand, okbf))
        if okbf:
            break
    say("")
    say("SMOKE DONE fp16=%s bf16=%s" % (ok16, okbf))
    return 0


if __name__ == "__main__":
    sys.exit(main())
