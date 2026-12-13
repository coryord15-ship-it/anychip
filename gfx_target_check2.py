#!/usr/bin/env python3
"""gfx_target_check2.py - is a gfx target actually ready, layer by layer? (v2)

v2 adds, per the Dec 11, 2026 seven-seat AI panel review:
  * three-state verdicts (pass / fail / unknown - a missing probe is not a FAIL)
  * --json machine-readable output with versions stamped (ROCm, tree commit)
  * --mode binary (install only, no source tree) / source / full
  * new layers: hipblaslt tables, other shipped libraries, firmware presence
  * optional runtime layers on a live machine: rocminfo enumeration (--runtime)
    and a HIP smoke test incl. a hipRTC/comgr compile (--smoke)
  * split verdicts: BUILD/SHIP readiness vs RUNTIME validation. For targets
    without silicon the build verdict reads "build/ship ready" - never a
    bare "ready", which would imply performance-validated support.

Usage:
  gfx_target_check2.py --target gfx1310 --rocm-path /opt/rocm \
      [--tree ~/src/rocm-libraries] [--install /opt/rocm] \
      [--mode full] [--runtime] [--smoke] [--json]

Exit code 0 when no checked layer FAILs, 1 otherwise, 2 on bad input.
Stdlib only.
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys
import tempfile

PASS, FAIL, UNKNOWN = "pass", "fail", "unknown"

# answers.py: user-supplied library locations from a config file (never a
# prompt — the project owner's Dec 11, 2026 ruling). Optional like the doctor's adapters:
# without the module, no answers are consulted and behavior is unchanged.
try:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import answers as _answers
except Exception:  # pragma: no cover - standalone copy without the module
    _answers = None


def _answered_hits(answers, library, sub, target):
    """Check a library's per-target dir under a config-supplied install root.
    Returns (status, evidence) or None when there is no usable answer."""
    if _answers is None:
        return None
    root = _answers.install_root(_answers.answer_for(answers, library))
    if not root:
        return None
    hits = _dir_target_hits(os.path.join(root, sub), target)
    if hits is None:
        return UNKNOWN, f"config answer stale: no {sub} under user-supplied {root}"
    if hits:
        return PASS, f"{hits[0]} in {root}/{sub} (user-supplied config)"
    return FAIL, f"no {target} entry in {root}/{sub} (user-supplied config)"


def parse_target(t):
    m = re.fullmatch(r"gfx(\d+)", t)
    if not m:
        raise SystemExit(f"bad target name: {t!r} (expected like gfx1310)")
    d = m.group(1)
    return int(d[:-2]), int(d[-2]), int(d[-1])


def find_tool(root, *relpaths):
    for rp in relpaths:
        p = os.path.join(root, rp)
        if os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    return None


def rocm_version(root):
    for cand in (os.path.join(root, ".info/version"), os.path.join(root, "VERSION")):
        if os.path.isfile(cand):
            txt = open(cand, errors="replace").read().strip().splitlines()
            if txt:
                return txt[0][:40]
    return "unknown"


def tree_commit(tree):
    if not tree:
        return None
    try:
        p = subprocess.run(["git", "-C", tree, "rev-parse", "--short", "HEAD"],
                           capture_output=True, text=True, timeout=15)
        return p.stdout.strip() or None
    except Exception:
        return None


# ---------------- static layers ----------------

def check_compiler(root, target):
    clang = find_tool(root, "llvm/bin/clang++", "bin/clang++", "llvm/bin/clang", "bin/clang")
    if not clang:
        return UNKNOWN, f"no clang found under {root}"
    p = subprocess.run([clang, "-x", "assembler", "-target", "amdgcn-amdhsa",
                        "-mcpu=" + target, "-mwavefrontsize64", "-"],
                       input="", capture_output=True, text=True, timeout=60)
    if p.returncode == 0:
        return PASS, f"{os.path.basename(clang)} accepted -mcpu={target}"
    err = (p.stderr.strip().splitlines() or ["unknown error"])[0]
    return FAIL, err[:110]


def check_devlibs(root, isa):
    name = f"oclc_isa_version_{isa}.bc"
    dirs = [os.path.join(root, "amdgcn/bitcode"), os.path.join(root, "llvm/amdgcn/bitcode")]
    dirs += glob.glob(os.path.join(root, "lib/clang/*/amdgcn/bitcode"))
    dirs += glob.glob(os.path.join(root, "lib/llvm/lib/clang/*/amdgcn/bitcode"))
    for d in dirs:
        if os.path.isfile(os.path.join(d, name)):
            return PASS, f"{name} in {d}"
    if not any(os.path.isdir(d) for d in dirs):
        return UNKNOWN, f"no bitcode dirs under {root}"
    return FAIL, f"{name} not found in {len(dirs)} bitcode dirs under {root}"


def check_rocblas_gate(tree, target):
    if not tree:
        return UNKNOWN, "no source tree given (binary mode)"
    p = os.path.join(tree, "projects/rocblas/CMakeLists.txt")
    if not os.path.isfile(p):
        return UNKNOWN, f"no rocBLAS CMakeLists at {p} (layout drift?)"
    hits = [ln for ln in open(p, errors="replace") if "TARGET_LIST" in ln and target in ln]
    if hits:
        return PASS, f"target in {len(hits)} TARGET_LIST line(s)"
    return FAIL, "target absent from every TARGET_LIST in rocBLAS CMakeLists"


def check_tensile(tree, target, isa_tuple):
    if not tree:
        return UNKNOWN, "no source tree given (binary mode)"
    base = os.path.join(tree, "shared/tensile/Tensile")
    files = {"arch-list": os.path.join(base, "Source/cmake/TensileSupportedArchitectures.cmake"),
             "SupportedISA": os.path.join(base, "Common.py"),
             "AsmCaps": os.path.join(base, "AsmCaps.py")}
    if not all(os.path.isfile(f) for f in files.values()):
        return UNKNOWN, "Tensile files not at expected paths (layout drift?)"
    parts, states = [], []
    ok = target in open(files["arch-list"], errors="replace").read()
    parts.append("arch-list " + ("OK" if ok else "MISSING")); states.append(ok)
    tup = "(%d,%d,%d)" % isa_tuple
    ok = tup in open(files["SupportedISA"], errors="replace").read()
    parts.append(f"SupportedISA {tup} " + ("OK" if ok else "MISSING")); states.append(ok)
    tup_sp = "(%d, %d, %d):" % isa_tuple
    ok = tup_sp in open(files["AsmCaps"], errors="replace").read()
    parts.append("AsmCaps " + ("OK" if ok else "MISSING")); states.append(ok)
    return (PASS if all(states) else FAIL), "; ".join(parts)


def _dir_target_hits(libdir, target):
    if not os.path.isdir(libdir):
        return None
    return [e for e in sorted(os.listdir(libdir)) if e == target or target in e]


def check_installed(install, target, answers=None):
    hits = _dir_target_hits(os.path.join(install, "lib/rocblas/library"), target)
    if hits is None:
        via = _answered_hits(answers, "rocblas", "lib/rocblas/library", target)
        if via is not None:
            return via
        return UNKNOWN, f"no rocBLAS library dir under {install}"
    if hits:
        return PASS, f"{hits[0]} in {install}/lib/rocblas/library"
    return FAIL, f"no {target} entry in {install}/lib/rocblas/library"


def check_hipblaslt(install, target, answers=None):
    hits = _dir_target_hits(os.path.join(install, "lib/hipblaslt/library"), target)
    if hits is None:
        via = _answered_hits(answers, "hipblaslt", "lib/hipblaslt/library", target)
        if via is not None:
            return via
        return UNKNOWN, f"no hipBLASLt library dir under {install}"
    if hits:
        return PASS, f"{len(hits)} target file(s), e.g. {hits[0]}"
    return FAIL, f"no {target} solutions shipped in hipBLASLt library"


def check_libraries(install, target, answers=None):
    """Other shipped libraries: presence of per-target artifacts where the
    library's layout uses them; UNKNOWN (not FAIL) where it does not.
    A library missing from the install is retried under a config-supplied
    install root (answers.py) before landing in the not-applicable list."""
    libs = {"rocsparse": "lib/rocsparse/library", "rocfft": "lib/rocfft/library",
            "miopen": "lib/miopen", "rccl": "lib/rccl/library"}
    found, absent, na, via = [], [], [], []
    for name, sub in libs.items():
        d = os.path.join(install, sub)
        if not os.path.isdir(d):
            root = _answers.install_root(_answers.answer_for(answers, name)) if _answers else None
            d2 = os.path.join(root, sub) if root else None
            if d2 and os.path.isdir(d2):
                hits = [e for e in os.listdir(d2) if target in e]
                if hits:
                    found.append(name); via.append(name)
                else:
                    absent.append(name)
            else:
                na.append(name)
            continue
        hits = [e for e in os.listdir(d) if target in e]
        (found if hits else na).append(name) if hits else absent.append(name)
    note = f"; via user-supplied config: {', '.join(via)}" if via else ""
    # only libraries whose layout carries per-target files can FAIL this
    if absent:
        return FAIL, f"no {target} artifacts in: {', '.join(absent)}" + (f"; present in: {', '.join(found)}" if found else "") + note
    if found:
        return PASS, f"{target} artifacts present in: {', '.join(found)}" + note
    return UNKNOWN, "no per-target artifact layout found for rocsparse/rocfft/miopen/rccl in this install"


def check_firmware(target):
    fwdir = "/lib/firmware/amdgpu"
    if not os.path.isdir(fwdir):
        return UNKNOWN, "no /lib/firmware/amdgpu on this machine"
    blobs = os.listdir(fwdir)
    return UNKNOWN, f"{len(blobs)} amdgpu firmware blobs present (per-IP mapping not asserted by this check)"


# ---------------- runtime layers ----------------

def check_runtime(target):
    rocminfo = None
    for cand in ("/opt/rocm/bin/rocminfo", "rocminfo"):
        try:
            p = subprocess.run([cand, "--help"], capture_output=True, timeout=10)
            rocminfo = cand; break
        except Exception:
            continue
    if not rocminfo:
        return UNKNOWN, "rocminfo not available"
    try:
        p = subprocess.run([rocminfo], capture_output=True, text=True, timeout=60)
    except Exception as e:
        return UNKNOWN, f"rocminfo failed to run: {e}"
    out = p.stdout
    m = re.search(rf"Name:\s+{re.escape(target)}\b.*?Compute Unit:\s+(\d+)", out, re.S)
    if m:
        return PASS, f"rocminfo enumerates {target} with {m.group(1)} CUs"
    if target in out:
        return PASS, f"rocminfo lists {target} (CU count not parsed)"
    return FAIL, f"rocminfo does not enumerate {target}"


SMOKE_SRC = r"""
#include <hip/hip_runtime.h>
#include <hip/hiprtc.h>
#include <cstdio>
#include <cstring>
__global__ void addone(float* x, int n){ int i = blockIdx.x*blockDim.x+threadIdx.x; if(i<n) x[i] += 1.0f; }
int main(int argc, char** argv){
    const char* arch = argc > 1 ? argv[1] : "gfx1201";
    int dev = -1; hipError_t e = hipGetDevice(&dev);
    if(e != hipSuccess || dev < 0){ printf("SMOKE_FAIL no device\n"); return 1; }
    float *d = nullptr; if(hipMalloc(&d, 4096*sizeof(float)) != hipSuccess){ printf("SMOKE_FAIL malloc\n"); return 1; }
    float h[4096]; for(int i=0;i<4096;i++) h[i]=i;
    hipMemcpy(d, h, 4096*sizeof(float), hipMemcpyHostToDevice);
    addone<<<16,256>>>(d, 4096); 
    if(hipDeviceSynchronize() != hipSuccess){ printf("SMOKE_FAIL kernel\n"); return 1; }
    hipMemcpy(h, d, 4096*sizeof(float), hipMemcpyDeviceToHost);
    for(int i=0;i<4096;i++){ if(h[i] != i+1.0f){ printf("SMOKE_FAIL wrong value at %d\n", i); return 1; } }
    // hipRTC path exercises comgr at runtime for the requested arch
    const char* src = "extern \"C\" __global__ void k(float* x){ x[threadIdx.x] += 1.0f; }";
    hiprtcProgram prog; hiprtcResult r = hiprtcCreateProgram(&prog, src, "k", 0, nullptr, nullptr);
    char opt[64]; snprintf(opt, sizeof opt, "--gpu-architecture=%s", arch);
    const char* opts[1] = { opt };
    r = hiprtcCompileProgram(prog, 1, opts);
    if(r != HIPRTC_SUCCESS){ printf("SMOKE_FAIL hiprtc/comgr compile for %s\n", arch); return 1; }
    printf("SMOKE_PASS device kernel + hiprtc/comgr compile for %s\n", arch);
    return 0;
}
"""


def check_smoke(root, target):
    hipcc = find_tool(root, "bin/hipcc", "llvm/bin/hipcc")
    if not hipcc:
        return UNKNOWN, "hipcc not found for smoke build"
    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "smoke.cpp"); exe = os.path.join(td, "smoke")
        open(src, "w").write(SMOKE_SRC)
        b = subprocess.run([hipcc, "-O2", "-o", exe, src], capture_output=True, text=True, timeout=300)
        if b.returncode != 0:
            return FAIL, "smoke build failed: " + (b.stderr.strip().splitlines() or ["?"])[-1][:110]
        r = subprocess.run([exe, target], capture_output=True, text=True, timeout=120)
        line = (r.stdout.strip().splitlines() or ["no output"])[0]
        return (PASS if r.returncode == 0 else FAIL), line[:140]


def main():
    ap = argparse.ArgumentParser(description="Layer-by-layer readiness check for a gfx target (v2)")
    ap.add_argument("--target", required=True)
    ap.add_argument("--rocm-path", required=True)
    ap.add_argument("--tree", default=None)
    ap.add_argument("--install", default=None)
    ap.add_argument("--mode", choices=["binary", "source", "full"], default="full")
    ap.add_argument("--runtime", action="store_true", help="also run the rocminfo enumeration layer")
    ap.add_argument("--smoke", action="store_true", help="also build+run the HIP smoke test (needs the GPU free)")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--answers", default=None,
                    help="path to a library_answers.json (default: standard lookup, see answers.py)")
    a = ap.parse_args()
    answers = _answers.load_answers(a.answers) if _answers else {}

    major, minor, step = parse_target(a.target)
    isa = major * 100 + minor * 10 + step
    install = a.install or a.rocm_path
    use_tree = a.tree if a.mode in ("source", "full") else None

    layers = [
        ("compiler", "build", check_compiler(a.rocm_path, a.target)),
        ("devlibs", "build", check_devlibs(a.rocm_path, isa)),
        ("rocblas-gate", "build", check_rocblas_gate(use_tree, a.target)),
        ("tensile-gates", "build", check_tensile(use_tree, a.target, (major, minor, step))),
        ("installed-rocblas", "ship", check_installed(install, a.target, answers)),
        ("hipblaslt-tables", "ship", check_hipblaslt(install, a.target, answers)),
        ("libraries", "ship", check_libraries(install, a.target, answers)),
        ("firmware", "ship", check_firmware(a.target)),
    ]
    if a.runtime:
        layers.append(("runtime-enum", "runtime", check_runtime(a.target)))
    if a.smoke:
        layers.append(("smoke", "runtime", check_smoke(a.rocm_path, a.target)))

    build_fail = any(s == FAIL for _, g, (s, _) in layers if g in ("build", "ship"))
    runtime_ran = any(g == "runtime" for _, g, _ in layers)
    runtime_fail = any(s == FAIL for _, g, (s, _) in layers if g == "runtime")
    report = {
        "target": a.target, "isa": f"{major}.{minor}.{step}",
        "rocm_path": a.rocm_path, "rocm_version": rocm_version(a.rocm_path),
        "tree": a.tree, "tree_commit": tree_commit(a.tree),
        "mode": a.mode,
        "layers": [{"name": n, "group": g, "status": s, "evidence": e} for n, g, (s, e) in layers],
        "build_ship": "not-ready" if build_fail else "build/ship ready",
        "runtime": ("not-run" if not runtime_ran else ("failed" if runtime_fail else "validated")),
    }
    if a.json:
        print(json.dumps(report, indent=1))
    else:
        print(f"TARGET {a.target}  (ISA {major}.{minor}.{step})   ROCm {report['rocm_version']}   mode={a.mode}")
        for n, g, (s, e) in layers:
            print(f"  {n:<18} {s.upper():<7} [{g}]  {e}")
        print(f"BUILD/SHIP: {'NOT READY' if build_fail else 'build/ship ready'}"
              f"   RUNTIME: {report['runtime']}")
    return 1 if (build_fail or runtime_fail) else 0


if __name__ == "__main__":
    sys.exit(main())
