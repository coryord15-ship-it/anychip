# hipblaslt-route-probe.py -- diagnostic probe (NOT a
# benchmark). Question: on the production venv-rocm10
# stack (torch 2.16.0a0+rocm10.3, Windows, gfx1201),
# which invocation route makes hipblaslt.dll actually
# load? The windows-fix-test job died because its
# torch.mm warmup loaded rocblas.dll only.
#
# Configs (each in a FRESH child process):
#   plain          torch.mm, no env changes
#   torch_prefer   TORCH_BLAS_PREFER_HIPBLASLT=1
#   rocblas_use    ROCBLAS_USE_HIPBLASLT=1
#   both           both env vars =1
#   api_prefer     torch.backends.cuda
#                  .preferred_blas_library("hipblaslt")
#   ctypes_rocblas direct rocblas_gemm_ex (the Nov 28
#                  retest harness route)
# Timings printed are routing signals only (is the
# M=640 pick in the ~66 TF class or the ~127 TF
# class). They are NOT gated benchmark results and
# must never be reported as measurements.
# ASCII only. No installs. No writes outside the
# child processes' own GPU work.
import ctypes
import os
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

PROD_PY = (r"D:\YourProject\gpu-driver-research\windows"
           r"\venv-rocm10\Scripts\python.exe")
CONFIGS = ["plain", "torch_prefer", "rocblas_use",
           "both", "api_prefer", "ctypes_rocblas"]
ENV_FOR = {
    "torch_prefer": {"TORCH_BLAS_PREFER_HIPBLASLT": "1"},
    "rocblas_use": {"ROCBLAS_USE_HIPBLASLT": "1"},
    "both": {"TORCH_BLAS_PREFER_HIPBLASLT": "1",
             "ROCBLAS_USE_HIPBLASLT": "1"},
}


def say(m=""):
    print(m, flush=True)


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


def report_modules(tag):
    out = []
    for name in ("hipblaslt.dll", "hipblas.dll",
                 "rocblas.dll", "amdhip64.dll"):
        p = loaded_dll_path(name)
        out.append("%s=%s" % (
            name, p if p else "NOT LOADED"))
    say("  [%s] %s" % (tag, " | ".join(out)))
    return loaded_dll_path("hipblaslt.dll") is not None


def child_torch_mm(config):
    import numpy as np
    import torch
    say("  torch: %s hip: %s" % (
        torch.__version__, torch.version.hip))
    say("  env TORCH_BLAS_PREFER_HIPBLASLT=%r "
        "ROCBLAS_USE_HIPBLASLT=%r" % (
            os.environ.get("TORCH_BLAS_PREFER_HIPBLASLT"),
            os.environ.get("ROCBLAS_USE_HIPBLASLT")))
    try:
        say("  preferred_blas_library() -> %r" % (
            torch.backends.cuda.preferred_blas_library(),))
    except Exception as e:
        say("  preferred_blas_library() read failed: %r"
            % (e,))
    if config == "api_prefer":
        try:
            torch.backends.cuda.preferred_blas_library(
                "hipblaslt")
            say("  set preferred_blas_library to "
                "hipblaslt: OK")
        except Exception as e:
            say("  set preferred_blas_library FAILED: %r"
                % (e,))
    if not torch.cuda.is_available():
        say("  FATAL: no CUDA/HIP device")
        return 10
    say("  device: %s arch: %s" % (
        torch.cuda.get_device_name(0),
        torch.cuda.get_device_properties(0).gcnArchName))
    wa = torch.zeros(4096, 4096, dtype=torch.float16,
                     device="cuda")
    wb = torch.zeros(4096, 4096, dtype=torch.float16,
                     device="cuda")
    wc = torch.zeros(4096, 4096, dtype=torch.float16,
                     device="cuda")
    for _ in range(10):
        torch.mm(wa, wb, out=wc)
    torch.cuda.synchronize()
    lt = report_modules("after fp16 4096^3 warmup")
    del wa, wb, wc
    torch.cuda.empty_cache()

    def timed(dtype, m):
        rng = np.random.default_rng(20261130 + m)
        a = (rng.integers(0, 2, size=(m, 4096),
                          dtype=np.int8) * 2 - 1)
        b = (rng.integers(0, 2, size=(4096, 4096),
                          dtype=np.int8) * 2 - 1)
        a = torch.from_numpy(
            a.astype(np.float32) / 128.0).to(
                device="cuda", dtype=dtype)
        b = torch.from_numpy(
            b.astype(np.float32) / 128.0).to(
                device="cuda", dtype=dtype)
        out = torch.zeros(m, 4096, dtype=dtype,
                          device="cuda")
        for _ in range(3):
            torch.mm(a, b, out=out)
        torch.cuda.synchronize()
        times = []
        for _ in range(5):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            for _ in range(3):
                torch.mm(a, b, out=out)
            e.record()
            e.synchronize()
            times.append(s.elapsed_time(e) / 3.0)
        times.sort()
        med = times[len(times) // 2]
        tf = (2.0 * m * 4096 * 4096) / (med / 1e3) / 1e12
        del a, b, out
        torch.cuda.empty_cache()
        return tf

    tf16 = timed(torch.float16, 640)
    say("  M=640 fp16 routing signal: %.1f TF "
        "(66-class = slow pick, 127-class = fast)" % tf16)
    report_modules("after fp16 M=640")
    tfb = timed(torch.bfloat16, 640)
    say("  M=640 bf16 routing signal: %.1f TF" % tfb)
    lt2 = report_modules("after bf16 M=640")
    say("  RESULT config=%s hipblaslt_loaded=%s" % (
        config, lt or lt2))
    return 0


def child_ctypes():
    import glob
    import site
    import torch
    say("  torch (tensors/stream only): %s" % (
        torch.__version__,))
    rocblas_dir = None
    for r in site.getsitepackages():
        for hit in glob.glob(os.path.join(
                r, "**", "rocblas.dll"), recursive=True):
            rocblas_dir = os.path.dirname(hit)
            break
        for hit in glob.glob(os.path.join(
                r, "_rocm_sdk*", "bin")):
            if os.path.isdir(hit):
                try:
                    os.add_dll_directory(hit)
                except Exception:
                    pass
        if rocblas_dir:
            break
    if rocblas_dir:
        try:
            os.add_dll_directory(rocblas_dir)
        except Exception:
            pass
    say("  rocblas dir: %s" % (rocblas_dir,))
    dll_path = os.path.join(rocblas_dir, "rocblas.dll")
    tl = os.path.join(rocblas_dir, "rocblas", "library")
    if os.path.isdir(tl):
        os.environ.setdefault("ROCBLAS_TENSILE_LIBPATH",
                              tl)
    lib = ctypes.CDLL(dll_path)
    lib.rocblas_create_handle.restype = ctypes.c_int
    lib.rocblas_create_handle.argtypes = [
        ctypes.POINTER(ctypes.c_void_p)]
    lib.rocblas_set_stream.restype = ctypes.c_int
    lib.rocblas_set_stream.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p]
    lib.rocblas_gemm_ex.restype = ctypes.c_int
    lib.rocblas_gemm_ex.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_uint]
    handle = ctypes.c_void_p()
    assert lib.rocblas_create_handle(
        ctypes.byref(handle)) == 0
    stream = ctypes.c_void_p(
        torch.cuda.current_stream().cuda_stream)
    lib.rocblas_set_stream(handle, stream)
    alpha = ctypes.c_float(1.0)
    beta = ctypes.c_float(0.0)
    pa = ctypes.cast(ctypes.byref(alpha),
                     ctypes.c_void_p)
    pb = ctypes.cast(ctypes.byref(beta), ctypes.c_void_p)
    OP_NONE, F16_R, F32_R, ALGO_STD = 111, 150, 151, 0

    def gemm(A, B, C, m, n, k):
        return lib.rocblas_gemm_ex(
            handle, OP_NONE, OP_NONE, m, n, k, pa,
            ctypes.c_void_p(A.data_ptr()), F16_R, m,
            ctypes.c_void_p(B.data_ptr()), F16_R, k, pb,
            ctypes.c_void_p(C.data_ptr()), F16_R, m,
            ctypes.c_void_p(C.data_ptr()), F16_R, m,
            F32_R, ALGO_STD, 0, 0)

    m, n, k = 640, 4096, 4096
    A = torch.zeros(m * k, dtype=torch.float16,
                    device="cuda")
    B = torch.zeros(k * n, dtype=torch.float16,
                    device="cuda")
    C = torch.zeros(m * n, dtype=torch.float16,
                    device="cuda")
    for _ in range(10):
        rc = gemm(A, B, C, m, n, k)
    torch.cuda.synchronize()
    say("  rocblas_gemm_ex rc (last warmup): %s" % (rc,))
    lt = report_modules("after ctypes rocblas_gemm_ex")
    say("  RESULT config=ctypes_rocblas "
        "hipblaslt_loaded=%s" % (lt,))
    return 0


def child(config):
    say("CONFIG %s" % config)
    say("  sys.prefix: %s" % sys.prefix)
    if config == "ctypes_rocblas":
        return child_ctypes()
    return child_torch_mm(config)


def main():
    if len(sys.argv) >= 3 and sys.argv[1] == "--child":
        return child(sys.argv[2])
    say("HIPBLASLT ROUTE PROBE -- production venv only")
    say("Diagnostic only. Timings are routing signals, "
        "not benchmark results.")
    me = os.path.abspath(__file__)
    for config in CONFIGS:
        say("")
        say("=" * 68)
        env = dict(os.environ)
        env.pop("TORCH_BLAS_PREFER_HIPBLASLT", None)
        env.pop("ROCBLAS_USE_HIPBLASLT", None)
        env.update(ENV_FOR.get(config, {}))
        r = subprocess.run(
            [PROD_PY, me, "--child", config],
            env=env, capture_output=True, text=True,
            encoding="utf-8", errors="replace",
            timeout=600)
        say(r.stdout or "")
        if r.stderr:
            say("STDERR: " + (r.stderr or "")[-1500:])
        say("child exit: %d" % r.returncode)
    say("")
    say("PROBE DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
