# windows-fix-test-16496-16616.py
#
# Joe Link job: test the ROCm Windows CI packages that
# contain the fixes for rocm-libraries issues #16496
# and #16616 (PRs #16497 + #16616) on Cory's RX 9070 XT.
#
# RERUN 2 (Nov 30, 2026): the first run died 18 s in
# because the bench child guarded on a module named
# "hipblaslt.dll". On this TheRock Windows layout the
# hipBLASLt library ships as "libhipblaslt.dll" -- there
# is no "hipblaslt.dll" -- and it WAS loaded from the
# right bin all along. The same wrong name also sat in
# the parent's fixed-venv payload check. Fixes:
#   * every DLL name is now "libhipblaslt.dll";
#   * both children now exercise hipBLASLt BY
#     CONSTRUCTION: direct hipBLASLt API calls (ctypes
#     on the stack's own libhipblaslt.dll) timing the
#     library's heuristic top pick -- the exact
#     selection PR #16616 changes -- alongside the
#     original torch.mm arm (the Linux report's route);
#   * the child loads its stack's libhipblaslt.dll by
#     full path BEFORE importing torch, so the module
#     that gets exercised is provably the one from the
#     stack under test;
#   * all provenance guards kept at full strength:
#     loaded module path under the expected venv root
#     AND loaded sha256 == installed sha256, for both
#     rocblas.dll and libhipblaslt.dll, in both
#     children; the run aborts if either check fails.
# Direct-route facts verified by smoke probes on the
# production stack Nov 30, 2026 (Joe Link jobs
# hipblaslt-route-probe and hipblaslt-direct-smoke):
# hipDataType HIP_R_16F=2, HIP_R_16BF=14, HIP_R_32F=0,
# HIPBLAS_COMPUTE_32F=2, HIPBLAS_OP_N=111; production
# heuristic picks: fp16 M=640 -> 132031, bf16 -> 107634;
# matmul outputs bit-exact vs a CPU FP32 reference.
#
# Method (approved plan WINDOWS-FIX-TEST-PLAN-20261130
# .md, updated by the rerun-2 fix above):
#   Phase 0  clean-machine gate (Bob's rule)
#   Phase 1  baseline bench child on the PRODUCTION
#            venv (torch.mm arm + direct hipBLASLt arm)
#   Phase 2  gate again, then install the CI wheels
#            into a FRESH isolated venv (production
#            untouched), verify the payload
#   Phase 3  gate again, then fixed bench child on
#            the isolated venv (same two arms)
#   Phase 4  final gate; only if it passes, compare
#            outputs bit-for-bit per arm and write the
#            results file + a DRAFT GitHub comment.
#            This job posts NOTHING to GitHub.
# Any gate failure discards ALL numbers: no results
# file, no draft comment.
#
# ASCII only.
import ctypes
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# ---------------- constants ----------------

BASE = Path(r"D:\YourProject\gpu-driver-research\windows")
PROD_VENV = BASE / "venv-rocm10"
FIXED_VENV = BASE / "venv-fix-16496-16616-ci46351219655"
RUN_DIR = BASE / "fix-test-20261130-16496-16616" / (
    "run-" + time.strftime("%Y%m%d-%H%M%S"))
MARKER_NAME = "CI-PAYLOAD-MARKER.json"

CI_INDEX = ("https://therock-ci-artifacts-external"
            ".s3.amazonaws.com/ROCm-rocm-libraries"
            "/46351219655-windows/python/index.html")
CI_BUILD_ID = "10.3.0.dev0+ddecad3a9050c0ed1136de8b68af1781307bd1c4"
EXPECTED_PKGS = {
    "rocm": CI_BUILD_ID,
    "rocm-sdk-core": CI_BUILD_ID,
    "rocm-sdk-libraries": CI_BUILD_ID,
    "rocm-sdk-devel": CI_BUILD_ID,
    "rocm-sdk-device-gfx1201": CI_BUILD_ID,
}
SHAPES = [320, 640, 768, 896, 1024, 2048]
DTYPES = ["fp16", "bf16"]
ARMS = ["torch", "lt"]

RAM_MIN_FREE_GB = 8.0
GPU_SHARED_MAX_MB = 512.0
GPU_DEDICATED_MAX_MB = 4096.0
GPU_UTIL_MAX_PCT = 15.0

LM_BASE = "http://127.0.0.1:1298"

CHILD_TIMEOUT_S = 3600
PIP_TIMEOUT_S = 3600

# ---------------- child bench script ----------------

CHILD_CODE = r'''
import ctypes
import hashlib
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

SHAPES = [320, 640, 768, 896, 1024, 2048]
N = 4096
K = 4096
SEED = 20261130

# hipDataType (verified on this stack Nov 30, 2026):
HIP_R_32F = 0
HIP_R_16F = 2
HIP_R_16BF = 14
# hipblasComputeType_t:
HIPBLAS_COMPUTE_32F = 2
HIPBLAS_OP_N = 111
DESC_TRANSA = 0
DESC_TRANSB = 1


def log(msg=""):
    print(msg, flush=True)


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
    if n == 0:
        return None
    return buf.value


class LtAlgo(ctypes.Structure):
    _fields_ = [("data", ctypes.c_uint8 * 16),
                ("max_workspace_bytes", ctypes.c_size_t)]


class LtHeuristicResult(ctypes.Structure):
    _fields_ = [("algo", LtAlgo),
                ("workspaceSize", ctypes.c_size_t),
                ("state", ctypes.c_int),
                ("wavesCount", ctypes.c_float),
                ("reserved", ctypes.c_int * 4)]


class HipblasLt:
    """Direct hipBLASLt on one stack's libhipblaslt.dll.

    load() pins the module by full path BEFORE torch is
    imported, so the library this process exercises is
    provably the one from the stack under test.
    """

    def __init__(self, dll_path):
        self.dll_path = dll_path
        self.lib = None
        self.handle = None
        self.version = None

    def load(self):
        import os
        try:
            os.add_dll_directory(str(self.dll_path.parent))
        except Exception:
            pass
        self.lib = ctypes.CDLL(str(self.dll_path))
        VP = ctypes.c_void_p
        VPP = ctypes.POINTER(ctypes.c_void_p)
        lib = self.lib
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
            ctypes.POINTER(LtHeuristicResult),
            ctypes.POINTER(ctypes.c_int)]
        lib.hipblasLtMatmul.restype = ctypes.c_int
        lib.hipblasLtMatmul.argtypes = [
            VP, VP, VP, VP, VP, VP, VP, VP, VP, VP, VP,
            VP, ctypes.POINTER(LtAlgo), VP,
            ctypes.c_size_t, VP]

    def open(self):
        VP = ctypes.c_void_p
        self.handle = VP()
        rc = self.lib.hipblasLtCreate(
            ctypes.byref(self.handle))
        if rc != 0:
            raise RuntimeError(
                "hipblasLtCreate failed rc=%d" % rc)
        ver = ctypes.c_int(0)
        rc = self.lib.hipblasLtGetVersion(
            self.handle, ctypes.byref(ver))
        self.version = ver.value if rc == 0 else None

    def setup_pick(self, dtype_enum, m, n, k):
        """Desc + layouts + the heuristic TOP PICK --
        the default selection the fix changes."""
        lib = self.lib
        VP = ctypes.c_void_p
        desc = VP()
        rc = lib.hipblasLtMatmulDescCreate(
            ctypes.byref(desc), HIPBLAS_COMPUTE_32F,
            HIP_R_32F)
        if rc != 0:
            raise RuntimeError("desc create rc=%d" % rc)
        for attr in (DESC_TRANSA, DESC_TRANSB):
            v = ctypes.c_int(HIPBLAS_OP_N)
            rc = lib.hipblasLtMatmulDescSetAttribute(
                desc, attr, ctypes.byref(v), 4)
            if rc != 0:
                raise RuntimeError(
                    "desc set attr %d rc=%d" % (attr, rc))

        def layout(rows, cols):
            lay = VP()
            rc = lib.hipblasLtMatrixLayoutCreate(
                ctypes.byref(lay), dtype_enum,
                rows, cols, rows)
            if rc != 0:
                raise RuntimeError(
                    "layout create rc=%d" % rc)
            return lay

        la = layout(m, k)
        lb = layout(k, n)
        lcd = layout(m, n)
        pref = VP()
        rc = lib.hipblasLtMatmulPreferenceCreate(
            ctypes.byref(pref))
        if rc != 0:
            raise RuntimeError("pref create rc=%d" % rc)
        results = (LtHeuristicResult * 1)()
        ret = ctypes.c_int(0)
        rc = lib.hipblasLtMatmulAlgoGetHeuristic(
            self.handle, desc, la, lb, lcd, lcd, pref,
            1, results, ctypes.byref(ret))
        state = results[0].state if ret.value else -1
        if rc != 0 or ret.value < 1 or state != 0:
            raise RuntimeError(
                "heuristic query failed rc=%d "
                "returned=%d state=%d"
                % (rc, ret.value, state))
        r0 = results[0]
        algo_id = ctypes.cast(
            r0.algo.data,
            ctypes.POINTER(ctypes.c_int)).contents.value
        return {"desc": desc, "la": la, "lb": lb,
                "lcd": lcd, "algo": r0.algo,
                "algo_id": int(algo_id),
                "workspace": int(r0.workspaceSize)}

    def matmul(self, setup, a_ptr, b_ptr, d_ptr,
               ws_ptr, stream):
        VP = ctypes.c_void_p
        alpha = ctypes.c_float(1.0)
        beta = ctypes.c_float(0.0)
        rc = self.lib.hipblasLtMatmul(
            self.handle, setup["desc"],
            ctypes.cast(ctypes.byref(alpha), VP),
            VP(a_ptr), setup["la"],
            VP(b_ptr), setup["lb"],
            ctypes.cast(ctypes.byref(beta), VP),
            VP(d_ptr), setup["lcd"],
            VP(d_ptr), setup["lcd"],
            ctypes.pointer(setup["algo"]), ws_ptr,
            setup["workspace"], stream)
        if rc != 0:
            raise RuntimeError(
                "hipblasLtMatmul rc=%d" % rc)


def main():
    mode = sys.argv[1]
    env_dir = sys.argv[2]
    results_path = sys.argv[3]
    log("child mode=%s env_dir=%s" % (mode, env_dir))
    expect_root = Path(env_dir).resolve()
    sdk_bin = (expect_root / "Lib" / "site-packages"
               / "_rocm_sdk_libraries" / "bin")
    log("expect_root: %s" % expect_root)
    log("sdk_bin (from env_dir): %s" % sdk_bin)
    lt_path = sdk_bin / "libhipblaslt.dll"
    if not lt_path.exists():
        log("FATAL: libhipblaslt.dll missing at %s"
            % lt_path)
        return 14
    # Pin THIS stack's libhipblaslt.dll by full path
    # before torch can load any other copy by name.
    lt = HipblasLt(lt_path)
    lt.load()
    log("pinned libhipblaslt.dll: %s"
        % loaded_dll_path("libhipblaslt.dll"))

    import numpy as np
    import torch
    log("torch: %s" % torch.__version__)
    hip = None
    try:
        hip = torch.version.hip
    except Exception:
        pass
    log("hip: %s" % hip)
    if not torch.cuda.is_available():
        log("FATAL: CUDA/HIP device not available")
        return 14
    dev_name = torch.cuda.get_device_name(0)
    log("device: %s" % dev_name)

    import _rocm_sdk_libraries
    mod_bin = (Path(_rocm_sdk_libraries.__file__)
               .resolve().parent / "bin")
    log("sdk_bin (from module): %s" % mod_bin)
    if mod_bin != sdk_bin:
        log("FATAL: _rocm_sdk_libraries resolved to "
            "%s, expected %s -- wrong stack is active."
            % (mod_bin, sdk_bin))
        return 14

    # Warm the stack so every library is loaded.
    wa = torch.zeros(4096, 4096, dtype=torch.float16,
                     device="cuda")
    wb = torch.zeros(4096, 4096, dtype=torch.float16,
                     device="cuda")
    wc = torch.zeros(4096, 4096, dtype=torch.float16,
                     device="cuda")
    for _ in range(5):
        torch.mm(wa, wb, out=wc)
    torch.cuda.synchronize()
    del wa, wb, wc
    torch.cuda.empty_cache()

    lt.open()
    log("hipblasLt version: %s" % lt.version)

    dlls = {}
    for name in ("rocblas.dll", "libhipblaslt.dll"):
        installed = sdk_bin / name
        if not installed.exists():
            log("FATAL: %s missing at %s"
                % (name, installed))
            return 14
        inst_hash = sha256_file(installed)
        loaded = loaded_dll_path(name)
        log("DLL %s" % name)
        log("  installed: %s" % installed)
        log("  installed sha256: %s" % inst_hash)
        log("  loaded: %s" % loaded)
        if not loaded:
            log("FATAL: %s was not loaded on this "
                "stack, so this run cannot prove it "
                "exercised that library." % name)
            return 14
        loaded_p = Path(loaded).resolve()
        try:
            loaded_p.relative_to(expect_root)
            under = True
        except ValueError:
            under = False
        if not under:
            log("FATAL: %s loaded from outside the "
                "expected root: %s" % (name, loaded_p))
            return 14
        loaded_hash = sha256_file(loaded_p)
        log("  loaded sha256: %s" % loaded_hash)
        if loaded_hash != inst_hash:
            log("FATAL: loaded %s hash != installed "
                "hash." % name)
            return 14
        dlls[name] = {"installed": str(installed),
                      "sha256": inst_hash,
                      "loaded": str(loaded_p)}

    stream = ctypes.c_void_p(
        torch.cuda.current_stream().cuda_stream)
    records = []
    outdir = Path(results_path).parent
    for dname, tdtype, enum in (
            ("fp16", torch.float16, HIP_R_16F),
            ("bf16", torch.bfloat16, HIP_R_16BF)):
        for m in SHAPES:
            rng = np.random.default_rng(SEED + m)
            a_s = (rng.integers(0, 2, size=(m, K),
                                dtype=np.int8) * 2 - 1)
            b_s = (rng.integers(0, 2, size=(K, N),
                                dtype=np.int8) * 2 - 1)
            a_f = a_s.astype(np.float32) / 128.0
            b_f = b_s.astype(np.float32) / 128.0
            del a_s, b_s
            A = torch.from_numpy(a_f).to(
                device="cuda", dtype=tdtype)
            B = torch.from_numpy(b_f).to(
                device="cuda", dtype=tdtype)
            del a_f, b_f
            out_t = torch.zeros(m, N, dtype=tdtype,
                                device="cuda")
            A1 = A.t().reshape(-1).contiguous()
            B1 = B.t().reshape(-1).contiguous()
            D = torch.zeros(m * N, dtype=tdtype,
                            device="cuda")
            setup = lt.setup_pick(enum, m, N, K)
            ws = None
            ws_ptr = None
            if setup["workspace"] > 0:
                ws = torch.empty(setup["workspace"],
                                 dtype=torch.uint8,
                                 device="cuda")
                ws_ptr = ctypes.c_void_p(ws.data_ptr())

            def lt_call():
                lt.matmul(setup, A1.data_ptr(),
                          B1.data_ptr(), D.data_ptr(),
                          ws_ptr, stream)

            def mm_call():
                torch.mm(A, B, out=out_t)

            def timeit(fn):
                for _ in range(10):
                    for _ in range(3):
                        fn()
                torch.cuda.synchronize()
                times = []
                for _ in range(11):
                    s = torch.cuda.Event(
                        enable_timing=True)
                    e = torch.cuda.Event(
                        enable_timing=True)
                    s.record()
                    for _ in range(3):
                        fn()
                    e.record()
                    e.synchronize()
                    times.append(
                        s.elapsed_time(e) / 3.0)
                times.sort()
                return times[len(times) // 2]

            med_mm = timeit(mm_call)
            med_lt = timeit(lt_call)
            mm_call()
            lt_call()
            torch.cuda.synchronize()
            flops = 2.0 * m * N * K
            tf_mm = flops / (med_mm / 1e3) / 1e12
            tf_lt = flops / (med_lt / 1e3) / 1e12
            bits_mm = (out_t.view(torch.uint16)
                       .cpu().numpy().reshape(-1)
                       .copy())
            bits_lt = (D.view(torch.uint16)
                       .cpu().numpy()
                       .reshape((N, m)).T.copy()
                       .reshape(-1))
            np.save(str(outdir / (
                "out-%s-torch-%s-%d.npy"
                % (mode, dname, m))), bits_mm)
            np.save(str(outdir / (
                "out-%s-lt-%s-%d.npy"
                % (mode, dname, m))), bits_lt)
            records.append({
                "dtype": dname, "m": m,
                "torch_tf": tf_mm, "lt_tf": tf_lt,
                "lt_algo": setup["algo_id"]})
            log("  %s M=%d: torch.mm %.1f TF | "
                "hipblaslt pick %d: %.1f TF"
                % (dname, m, tf_mm,
                   setup["algo_id"], tf_lt))
            del A, B, out_t, A1, B1, D, ws
            torch.cuda.empty_cache()
    env = {"mode": mode, "env_dir": env_dir,
           "torch_version": torch.__version__,
           "hip_version": hip, "device": dev_name,
           "sdk_bin": str(sdk_bin),
           "hipblaslt_version": lt.version,
           "dlls": dlls}
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump({"env": env, "records": records},
                  f, indent=1)
    log("child done: %d records" % len(records))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(13)
'''

# ---------------- parent helpers ----------------


def log(msg=""):
    print(msg, flush=True)


def sha256_file(path):
    h = hashlib.sha256()
    with open(str(path), "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run(cmd, timeout_s, cwd=None, env=None):
    log("+ " + " ".join(str(c) for c in cmd))
    p = subprocess.run([str(c) for c in cmd],
                       capture_output=True, text=True,
                       timeout=timeout_s, cwd=cwd, env=env)
    out = (p.stdout or "") + (p.stderr or "")
    for line in out.splitlines():
        log("  | " + line)
    log("  -> exit %d" % p.returncode)
    return p.returncode


def run_quiet(cmd, timeout_s=120):
    p = subprocess.run([str(c) for c in cmd],
                       capture_output=True, text=True,
                       timeout=timeout_s)
    return p.returncode, (p.stdout or ""), (p.stderr or "")


# ---------------- clean-machine gate ----------------


class MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual",
                 ctypes.c_ulonglong)]


def free_ram_gb():
    st = MEMORYSTATUSEX()
    st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ok = ctypes.windll.kernel32.GlobalMemoryStatusEx(
        ctypes.byref(st))
    if not ok:
        return None
    return st.ullAvailPhys / (1024.0 ** 3)


def gpu_sample():
    """One sample of GPU shared/dedicated MB (summed
    over adapters) and 3D-engine utilization %, via
    performance counters. None on any failure."""
    ps = (
        "$sh=(Get-Counter "
        "'\\GPU Adapter Memory(*)\\Shared Usage'"
        ").CounterSamples | Measure-Object "
        "-Property CookedValue -Sum;"
        "$de=(Get-Counter "
        "'\\GPU Adapter Memory(*)\\Dedicated Usage'"
        ").CounterSamples | Measure-Object "
        "-Property CookedValue -Sum;"
        "$ut=(Get-Counter "
        "'\\GPU Engine(*)\\Utilization Percentage'"
        ").CounterSamples | Where-Object "
        "{$_.InstanceName -like '*engtype_3D*'} | "
        "Measure-Object -Property CookedValue -Sum;"
        "Write-Output ($sh.Sum.ToString() + '|' + "
        "$de.Sum.ToString() + '|' + $ut.Sum.ToString())"
    )
    rc, out, _err = run_quiet(
        ["powershell", "-NoProfile", "-Command", ps],
        timeout_s=60)
    if rc != 0:
        return None
    try:
        line = out.strip().splitlines()[-1]
        sh_b, de_b, ut = line.split("|")
        return (float(sh_b) / (1024.0 ** 2),
                float(de_b) / (1024.0 ** 2),
                float(ut))
    except Exception:
        return None


def median3(vals):
    s = sorted(vals)
    return s[len(s) // 2]


def lm_studio_empty():
    """(ok, detail). LM Studio counts as empty only if
    its API answers with zero loaded models, or the
    API is unreachable AND no LM Studio process runs
    (the no-process fallback). Anything else fails
    closed."""
    try:
        req = urllib.request.Request(
            LM_BASE + "/api/v0/models")
        with urllib.request.urlopen(req,
                                    timeout=10) as r:
            data = json.loads(
                r.read().decode("utf-8"))
        loaded = [m.get("id") for m in data.get("data", [])
                  if m.get("state") == "loaded"]
        if loaded:
            return False, ("LM Studio has loaded "
                           "models: %s" % loaded)
        return True, "LM Studio API: no models loaded"
    except Exception as e:
        api_err = repr(e)
    rc, out, _ = run_quiet(
        ["tasklist", "/FI",
         "IMAGENAME eq LM Studio.exe"], timeout_s=30)
    if rc != 0:
        return False, ("tasklist failed (rc=%d); cannot "
                       "verify LM Studio state" % rc)
    if "LM Studio.exe" in out:
        return False, ("LM Studio process is running "
                       "but its API did not answer "
                       "(%s); cannot verify it is empty"
                       % api_err)
    return True, ("LM Studio not running (API "
                  "unreachable: %s)" % api_err)


def gate(label):
    log("")
    log("== GATE %s ==" % label)
    ok = True
    ram = free_ram_gb()
    if ram is None:
        log("  free RAM: MEASUREMENT FAILED")
        ok = False
    else:
        log("  free RAM: %.2f GB (need > %.1f)"
            % (ram, RAM_MIN_FREE_GB))
        if ram <= RAM_MIN_FREE_GB:
            ok = False
    samples = []
    for i in range(3):
        s = gpu_sample()
        if s is None:
            log("  GPU sample %d: MEASUREMENT FAILED"
                % (i + 1))
            ok = False
        else:
            samples.append(s)
            log("  GPU sample %d: shared %.1f MB, "
                "dedicated %.1f MB, util %.2f%%"
                % (i + 1, s[0], s[1], s[2]))
        if i < 2:
            time.sleep(2)
    if len(samples) == 3:
        sh = median3([s[0] for s in samples])
        de = median3([s[1] for s in samples])
        ut = median3([s[2] for s in samples])
        log("  GPU medians: shared %.1f MB (max %.0f), "
            "dedicated %.1f MB (max %.0f), util %.2f%% "
            "(max %.0f)"
            % (sh, GPU_SHARED_MAX_MB, de,
               GPU_DEDICATED_MAX_MB, ut, GPU_UTIL_MAX_PCT))
        if sh > GPU_SHARED_MAX_MB:
            ok = False
        if de > GPU_DEDICATED_MAX_MB:
            ok = False
        if ut > GPU_UTIL_MAX_PCT:
            ok = False
    lm_ok, lm_detail = lm_studio_empty()
    log("  LM Studio: %s" % lm_detail)
    if not lm_ok:
        ok = False
    log("  GATE %s: %s" % (label, "PASS" if ok else "FAIL"))
    return ok


# ---------------- bench child runner ----------------


def run_child(mode, venv, results_name):
    child_path = RUN_DIR / "bench-child.py"
    child_path.write_text(CHILD_CODE, encoding="utf-8")
    py = venv / "Scripts" / "python.exe"
    env = dict(os.environ)
    env["PYTHONNOUSERSITE"] = "1"
    env["HIP_VISIBLE_DEVICES"] = "0"
    libdir = (venv / "Lib" / "site-packages"
              / "_rocm_sdk_libraries" / "bin" / "rocblas"
              / "library")
    if libdir.exists():
        env["ROCBLAS_TENSILE_LIBPATH"] = str(libdir)
    results_path = RUN_DIR / results_name
    rc = run([py, child_path, mode, str(venv),
              str(results_path)],
             timeout_s=CHILD_TIMEOUT_S, cwd=str(RUN_DIR),
             env=env)
    data = None
    if results_path.exists():
        try:
            data = json.loads(results_path.read_text(
                encoding="utf-8"))
        except Exception as e:
            log("  (could not parse %s: %r)"
                % (results_name, e))
    return rc, data


def print_records(tag, data):
    if not data:
        return
    for r in data["records"]:
        log("  %s %s M=%d: torch.mm %.1f TF | "
            "hipblaslt pick %s: %.1f TF"
            % (tag, r["dtype"], r["m"], r["torch_tf"],
               r["lt_algo"], r["lt_tf"]))


# ---------------- fixed venv ----------------


def fixed_site_packages():
    rc, out, _ = run_quiet(
        [FIXED_VENV / "Scripts" / "python.exe", "-c",
         "import site, json; "
         "print(json.dumps(site.getsitepackages()))"])
    if rc != 0:
        return None
    try:
        for p in json.loads(out.strip()):
            if "site-packages" in p:
                return Path(p)
    except Exception:
        pass
    return None


def pkg_versions(py):
    code = (
        "import importlib.metadata as md, json\n"
        "names = ['rocm', 'rocm-sdk-core', "
        "'rocm-sdk-libraries', "
        "'rocm-sdk-devel', "
        "'rocm-sdk-device-gfx1201']\n"
        "def v(n):\n"
        "    try:\n"
        "        return md.version(n)\n"
        "    except Exception:\n"
        "        return None\n"
        "print(json.dumps({n: v(n) for n in names}))")
    rc, out, _ = run_quiet([py, "-c", code])
    if rc != 0:
        return None
    try:
        return json.loads(out.strip().splitlines()[-1])
    except Exception:
        return None


def validate_fixed_venv():
    """Verify versions + DLL payload; write/refresh the
    payload marker. Returns dll hash dict or None."""
    py = FIXED_VENV / "Scripts" / "python.exe"
    if not py.exists():
        log("  fixed venv python missing")
        return None
    vers = pkg_versions(py)
    log("  fixed venv package versions: %s" % vers)
    if vers != EXPECTED_PKGS:
        log("  version mismatch, expected: %s"
            % EXPECTED_PKGS)
        return None
    site = fixed_site_packages()
    if site is None:
        log("  could not locate fixed site-packages")
        return None
    bin_dir = (site / "_rocm_sdk_libraries" / "bin")
    dlls = {}
    for name in ("rocblas.dll", "libhipblaslt.dll"):
        p = bin_dir / name
        if not p.exists():
            log("  DLL payload missing: %s" % p)
            return None
        dlls[name] = sha256_file(p)
        log("  payload %s sha256 %s" % (name, dlls[name]))
    marker = {"build": CI_BUILD_ID, "versions": vers,
              "dll_sha256": dlls}
    (FIXED_VENV / MARKER_NAME).write_text(
        json.dumps(marker, indent=1), encoding="utf-8")
    return dlls


def remove_fixed_venv():
    if FIXED_VENV.exists():
        log("removing isolated venv %s" % FIXED_VENV)
        shutil.rmtree(str(FIXED_VENV),
                      ignore_errors=True)


def install_fixed_venv():
    if FIXED_VENV.exists():
        marker_p = FIXED_VENV / MARKER_NAME
        reuse = False
        if marker_p.exists():
            try:
                marker = json.loads(marker_p.read_text(
                    encoding="utf-8"))
                if marker.get("build") == CI_BUILD_ID:
                    dlls = validate_fixed_venv()
                    if dlls is not None and dlls == \
                            marker.get("dll_sha256"):
                        reuse = True
            except Exception as e:
                log("  marker unreadable: %r" % (e,))
        if reuse:
            log("reusing validated isolated venv "
                "(marker + payload hashes match)")
            return True
        log("existing isolated venv did not validate; "
            "removing and rebuilding")
        remove_fixed_venv()
        if FIXED_VENV.exists():
            log("FATAL: could not remove old venv")
            return False
    log("creating isolated venv: %s" % FIXED_VENV)
    rc = run([PROD_VENV / "Scripts" / "python.exe",
              "-m", "venv", str(FIXED_VENV)],
             timeout_s=600)
    if rc != 0:
        log("venv creation FAILED")
        return False
    py = FIXED_VENV / "Scripts" / "python.exe"
    rc = run([py, "-m", "pip", "install",
              "--disable-pip-version-check",
              "--pre",
              "--find-links", CI_INDEX,
              "rocm[libraries,devel,device-gfx1201]"],
             timeout_s=PIP_TIMEOUT_S)
    if rc != 0:
        log("pip install FAILED")
        return False
    site = fixed_site_packages()
    if site is None:
        log("could not locate fixed site-packages "
            "for the .pth overlay")
        return False
    overlay = site / "prod-torch-overlay.pth"
    overlay.write_text(
        str(PROD_VENV / "Lib" / "site-packages") + "\n",
        encoding="utf-8")
    log("wrote torch overlay: %s -> %s"
        % (overlay, PROD_VENV / "Lib" / "site-packages"))
    dlls = validate_fixed_venv()
    if dlls is None:
        log("fixed venv validation FAILED")
        return False
    log("fixed venv validated")
    return True


# ---------------- output comparison ----------------


def decode_bits(bits, dtype):
    import numpy as np
    if dtype == "fp16":
        return bits.view(np.float16).astype(np.float32)
    u = (bits.astype(np.uint32) << 16)
    return u.view(np.float32)


def compare_outputs():
    import numpy as np
    comps = {}
    for arm in ARMS:
        for dtype in DTYPES:
            for m in SHAPES:
                key = "%s|%s|%d" % (arm, dtype, m)
                bp = RUN_DIR / ("out-baseline-%s-%s-%d.npy"
                                % (arm, dtype, m))
                fp = RUN_DIR / ("out-fixed-%s-%s-%d.npy"
                                % (arm, dtype, m))
                if not bp.exists() or not fp.exists():
                    comps[key] = {"missing": True}
                    continue
                a = np.load(str(bp))
                b = np.load(str(fp))
                if a.shape != b.shape:
                    comps[key] = {"shape_mismatch": True}
                    continue
                diff = int(np.count_nonzero(a != b))
                entry = {"identical": diff == 0,
                         "diff_count": diff,
                         "total": int(a.size),
                         "max_abs_diff": 0.0}
                if diff:
                    fa = decode_bits(a, dtype)
                    fb = decode_bits(b, dtype)
                    entry["max_abs_diff"] = float(
                        np.max(np.abs(fa - fb)))
                comps[key] = entry
    return comps


# ---------------- draft comment ----------------


def write_draft(base, fixed, comps):
    benv = base["env"]
    fenv = fixed["env"]
    bmap = {(r["dtype"], r["m"]): r
            for r in base["records"]}
    fmap = {(r["dtype"], r["m"]): r
            for r in fixed["records"]}
    lines = []
    lines.append(
        "Windows test of the CI packages from this "
        "thread (build %s, containing the #16497 and "
        "#16616 fixes) on a Radeon RX 9070 XT (gfx1201), "
        "Windows 11 Pro, torch %s, HIP %s."
        % (CI_BUILD_ID, fenv["torch_version"],
           fenv["hip_version"]))
    lines.append("")
    lines.append(
        "Method: GEMM M x 4096 x 4096 for M in "
        "{320, 640, 768, 896, 1024, 2048}, FP16 and "
        "BF16, signed +-1/128 inputs (seed 20261130), "
        "FP32 compute, GPU-event timing, median of 11 "
        "runs of 3, measured back to back on the same "
        "idle, gated machine (clean-machine gate before "
        "and after: free RAM, GPU memory/utilization, "
        "no model loaded in LM Studio). Two routes per "
        "stack: (1) torch.mm, the route from the Linux "
        "report; (2) direct hipBLASLt -- "
        "hipblasLtMatmulAlgoGetHeuristic's top pick "
        "executed via hipblasLtMatmul against the "
        "stack's own library. On Windows TheRock builds "
        "that library ships as libhipblaslt.dll. Each "
        "child process proved it exercised its own "
        "stack's DLLs: loaded module paths inside the "
        "venv under test, loaded sha256 == installed "
        "sha256, for rocblas.dll and libhipblaslt.dll.")
    lines.append("")
    lines.append("Direct hipBLASLt route (the library's "
                 "own default pick):")
    lines.append("")
    lines.append("| M | dtype | baseline pick | "
                 "baseline TF | fixed pick | fixed TF | "
                 "ratio |")
    lines.append("|---|---|---|---|---|---|---|")
    for dtype in DTYPES:
        for m in SHAPES:
            b = bmap[(dtype, m)]
            f = fmap[(dtype, m)]
            lines.append(
                "| %d | %s | %s | %.1f | %s | %.1f | "
                "%.2fx |"
                % (m, dtype, b["lt_algo"], b["lt_tf"],
                   f["lt_algo"], f["lt_tf"],
                   f["lt_tf"] / b["lt_tf"]))
    lines.append("")
    lines.append("torch.mm route:")
    lines.append("")
    lines.append("| M | dtype | baseline TF | fixed TF "
                 "| ratio |")
    lines.append("|---|---|---|---|---|")
    for dtype in DTYPES:
        for m in SHAPES:
            b = bmap[(dtype, m)]
            f = fmap[(dtype, m)]
            lines.append(
                "| %d | %s | %.1f | %.1f | %.2fx |"
                % (m, dtype, b["torch_tf"],
                   f["torch_tf"],
                   f["torch_tf"] / b["torch_tf"]))
    lines.append("")
    lines.append("Output comparison (baseline vs fixed, "
                 "same inputs):")
    for arm in ARMS:
        bad = []
        for dtype in DTYPES:
            for m in SHAPES:
                c = comps.get("%s|%s|%d" % (arm, dtype, m),
                              {})
                if not c.get("identical"):
                    bad.append("%s M=%d (%s)"
                               % (dtype, m, c))
        if bad:
            lines.append("- %s arm: DIFFERENCES at %s"
                         % (arm, "; ".join(bad)))
        else:
            lines.append("- %s arm: outputs bit-identical "
                         "at every shape and dtype" % arm)
    lines.append("")
    lines.append("DLL sha256 (fixed stack): "
                 "rocblas.dll %s, libhipblaslt.dll %s."
                 % (fenv["dlls"]["rocblas.dll"]["sha256"],
                    fenv["dlls"]["libhipblaslt.dll"]
                    ["sha256"]))
    lines.append("DLL sha256 (baseline stack): "
                 "rocblas.dll %s, libhipblaslt.dll %s."
                 % (benv["dlls"]["rocblas.dll"]["sha256"],
                    benv["dlls"]["libhipblaslt.dll"]
                    ["sha256"]))
    lines.append("")
    lines.append("(Draft generated by the test job; "
                 "posted by hand after review.)")
    text = "\n".join(lines) + "\n"
    p = RUN_DIR / "DRAFT-COMMENT-16496.md"
    p.write_text(text, encoding="utf-8")
    return p


# ---------------- main ----------------


def main():
    log("WINDOWS FIX TEST 16496+16616 -- rerun 2 "
        "(libhipblaslt.dll + direct hipBLASLt arm)")
    log("run dir: %s" % RUN_DIR)
    log("production venv (untouched): %s" % PROD_VENV)
    log("isolated venv: %s" % FIXED_VENV)
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    gates = {}

    gates["START"] = gate("START")
    if not gates["START"]:
        log("START GATE FAILED -- aborting, no numbers")
        return 1

    log("")
    log("== PHASE 1: baseline (production venv) ==")
    rc, base = run_child("baseline", PROD_VENV,
                         "baseline-results.json")
    if rc != 0 or base is None:
        log("BASELINE FAILED (rc=%s)" % rc)
        return 1
    print_records("baseline", base)

    gates["POST-BASELINE"] = gate("POST-BASELINE")
    if not gates["POST-BASELINE"]:
        log("POST-BASELINE GATE FAILED -- discarding "
            "all numbers")
        return 1

    log("")
    log("== PHASE 2: install CI wheels into the "
        "isolated venv ==")
    if not install_fixed_venv():
        log("INSTALL FAILED")
        return 1

    gates["PRE-FIXED"] = gate("PRE-FIXED")
    if not gates["PRE-FIXED"]:
        log("PRE-FIXED GATE FAILED -- discarding "
            "all numbers")
        return 1

    log("")
    log("== PHASE 3: fixed (isolated venv) ==")
    rc, fixed = run_child("fixed", FIXED_VENV,
                          "fixed-results.json")
    if rc != 0 or fixed is None:
        log("FIXED FAILED (rc=%s)" % rc)
        remove_fixed_venv()
        return 1
    print_records("fixed", fixed)

    log("")
    log("== PHASE 4: compare + final gate ==")
    comps = compare_outputs()
    for key in sorted(comps):
        log("  compare %s: %s" % (key, comps[key]))

    gates["END"] = gate("END")
    if not gates["END"]:
        log("END GATE FAILED -- discarding ALL "
            "numbers: no results file, no draft")
        return 1

    results = {"gates": gates,
               "baseline_env": base["env"],
               "fixed_env": fixed["env"],
               "baseline_records": base["records"],
               "fixed_records": fixed["records"],
               "comparisons": comps}
    rp = RUN_DIR / "results.json"
    rp.write_text(json.dumps(results, indent=1),
                  encoding="utf-8")
    log("results written: %s" % rp)
    dp = write_draft(base, fixed, comps)
    log("draft comment written: %s" % dp)
    log("")
    log("== SUMMARY ==")
    bmap = {(r["dtype"], r["m"]): r
            for r in base["records"]}
    fmap = {(r["dtype"], r["m"]): r
            for r in fixed["records"]}
    for dtype in DTYPES:
        for m in SHAPES:
            b = bmap[(dtype, m)]
            f = fmap[(dtype, m)]
            log("  %s M=%d: lt pick %s -> %s, "
                "%.1f -> %.1f TF (%.2fx) | torch.mm "
                "%.1f -> %.1f TF (%.2fx)"
                % (dtype, m, b["lt_algo"], f["lt_algo"],
                   b["lt_tf"], f["lt_tf"],
                   f["lt_tf"] / b["lt_tf"],
                   b["torch_tf"], f["torch_tf"],
                   f["torch_tf"] / b["torch_tf"]))
    log("JOB DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
