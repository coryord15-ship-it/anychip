import subprocess, os
def run(cmd, timeout=300):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout + p.stderr).strip()
    except Exception as e:
        return f"ERR {e}"
os.makedirs("/home/user/tools/gfx-target-check", exist_ok=True)
src = """#!/usr/bin/env python3
\"\"\"gfx_target_check.py - is a gfx target actually ready, layer by layer?

Checks, for one gfx target (e.g. gfx1310):
  1. compiler   - the ROCm clang accepts the target (assembler probe)
  2. devlibs    - device-library bitcode exists for the target's ISA version
  3. rocblas    - the target appears in rocBLAS's TARGET_LISTs in a source tree
  4. tensile    - Tensile's arch list, SupportedISA and AsmCaps all know it
  5. installed  - an installed rocBLAS actually ships a library for the target

Usage:
  gfx_target_check.py --target gfx1310 --rocm-path /opt/rocm \\
      --tree ~/src/rocm-libraries [--install /opt/rocm]

Exit code 0 when every checked layer passes, 1 otherwise.
Written for the gfx1310 reference-enablement work (Dec 2026); stdlib only.
\"\"\"
import argparse
import glob
import os
import re
import subprocess
import sys


def parse_target(t):
    m = re.fullmatch(r"gfx(\\d+)", t)
    if not m:
        raise SystemExit(f"bad target name: {t!r} (expected like gfx1310)")
    d = m.group(1)
    step, minor, major = int(d[-1]), int(d[-2]), int(d[:-2])
    return major, minor, step


def find_clang(root):
    for cand in (os.path.join(root, "llvm/bin/clang++"),
                 os.path.join(root, "bin/clang++"),
                 os.path.join(root, "llvm/bin/clang"),
                 os.path.join(root, "bin/clang")):
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


def check_compiler(root, target):
    clang = find_clang(root)
    if not clang:
        return False, f"no clang found under {root}"
    p = subprocess.run([clang, "-x", "assembler", "-target", "amdgcn-amdhsa",
                        "-mcpu=" + target, "-mwavefrontsize64", "-"],
                       input="", capture_output=True, text=True, timeout=60)
    if p.returncode == 0:
        return True, f"{os.path.basename(clang)} accepted -mcpu={target}"
    err = (p.stderr.strip().splitlines() or ["unknown error"])[0]
    return False, err[:110]


def check_devlibs(root, isa):
    name = f"oclc_isa_version_{isa}.bc"
    dirs = [os.path.join(root, "amdgcn/bitcode"),
            os.path.join(root, "llvm/amdgcn/bitcode")]
    dirs += glob.glob(os.path.join(root, "lib/clang/*/amdgcn/bitcode"))
    dirs += glob.glob(os.path.join(root, "lib/llvm/lib/clang/*/amdgcn/bitcode"))
    for d in dirs:
        if os.path.isfile(os.path.join(d, name)):
            return True, f"{name} in {d}"
    return False, f"{name} not found (searched {len(dirs)} bitcode dirs under {root})"


def check_rocblas_gate(tree, target):
    p = os.path.join(tree, "projects/rocblas/CMakeLists.txt")
    if not os.path.isfile(p):
        return False, f"no rocBLAS CMakeLists at {p}"
    hits = [ln for ln in open(p, errors="replace")
            if "TARGET_LIST" in ln and target in ln]
    if hits:
        return True, f"target in {len(hits)} TARGET_LIST line(s)"
    return False, "target absent from every TARGET_LIST in rocBLAS CMakeLists"


def check_tensile(tree, target, isa_tuple):
    base = os.path.join(tree, "shared/tensile/Tensile")
    arch_f = os.path.join(base, "Source/cmake/TensileSupportedArchitectures.cmake")
    common_f = os.path.join(base, "Common.py")
    caps_f = os.path.join(base, "AsmCaps.py")
    parts, ok = [], True
    if os.path.isfile(arch_f) and target in open(arch_f, errors="replace").read():
        parts.append("arch-list OK")
    else:
        parts.append("arch-list MISSING"); ok = False
    tup = "(%d,%d,%d)" % isa_tuple
    if os.path.isfile(common_f) and tup in open(common_f, errors="replace").read():
        parts.append(f"SupportedISA {tup} OK")
    else:
        parts.append(f"SupportedISA {tup} MISSING"); ok = False
    tup_sp = "(%d, %d, %d):" % isa_tuple
    if os.path.isfile(caps_f) and tup_sp in open(caps_f, errors="replace").read():
        parts.append("AsmCaps entry OK")
    else:
        parts.append("AsmCaps entry MISSING"); ok = False
    return ok, "; ".join(parts)


def check_installed(install, target):
    libdir = os.path.join(install, "lib/rocblas/library")
    if not os.path.isdir(libdir):
        return False, f"no rocBLAS library dir at {libdir}"
    for entry in sorted(os.listdir(libdir)):
        if entry == target or target in entry:
            return True, f"{entry} in {libdir}"
    return False, f"no {target} entry among {len(os.listdir(libdir))} files in {libdir}"


def main():
    ap = argparse.ArgumentParser(description="Layer-by-layer readiness check for a gfx target")
    ap.add_argument("--target", required=True)
    ap.add_argument("--rocm-path", required=True, help="ROCm root whose clang + bitcode to test")
    ap.add_argument("--tree", required=True, help="rocm-libraries source tree to test the gates against")
    ap.add_argument("--install", default=None, help="install prefix whose rocBLAS library to inspect (default: same as --rocm-path)")
    a = ap.parse_args()

    major, minor, step = parse_target(a.target)
    isa = major * 100 + minor * 10 + step
    install = a.install or a.rocm_path

    checks = [
        ("compiler", check_compiler(a.rocm_path, a.target)),
        ("devlibs", check_devlibs(a.rocm_path, isa)),
        ("rocblas", check_rocblas_gate(a.tree, a.target)),
        ("tensile", check_tensile(a.tree, a.target, (major, minor, step))),
        ("installed", check_installed(install, a.target)),
    ]
    print(f"TARGET {a.target}  (ISA {major}.{minor}.{step})   rocm={a.rocm_path}   tree={a.tree}")
    failed = []
    for name, (ok, ev) in checks:
        print(f"  {name:<9} {'PASS' if ok else 'FAIL'}  {ev}")
        if not ok:
            failed.append(name)
    if failed:
        print(f"VERDICT: NOT READY - failing: {', '.join(failed)}")
        return 1
    print("VERDICT: READY (5/5 layers)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
"""
open("/home/user/tools/gfx-target-check/gfx_target_check.py", "w").write(src)
print(run("chmod +x /home/user/tools/gfx-target-check/gfx_target_check.py && python3 -c 'import ast; ast.parse(open(\"/home/user/tools/gfx-target-check/gfx_target_check.py\").read()); print(\"SYNTAX OK\")'")[:200], flush=True)
CHK = "python3 /home/user/tools/gfx-target-check/gfx_target_check.py"
cases = [
    ("gfx1310 STOCK",   f"{CHK} --target gfx1310 --rocm-path /opt/rocm-7.2.4 --tree /home/user/src/rocm-libraries"),
    ("gfx1310 STAGING", f"{CHK} --target gfx1310 --rocm-path /home/user/rocm-staging-root --tree /home/user/src/rocm-libraries-1310 --install /home/user/rocblas-gfx1310-install"),
    ("gfx1201 STOCK",   f"{CHK} --target gfx1201 --rocm-path /opt/rocm-7.2.4 --tree /home/user/src/rocm-libraries"),
    ("gfx1010 STOCK",   f"{CHK} --target gfx1010 --rocm-path /opt/rocm-7.2.4 --tree /home/user/src/rocm-libraries"),
    ("gfx1036 STOCK",   f"{CHK} --target gfx1036 --rocm-path /opt/rocm-7.2.4 --tree /home/user/src/rocm-libraries"),
]
report = []
for name, cmd in cases:
    out = run(cmd + "; true", timeout=180)
    block = f"===== {name} =====\n{out}"
    report.append(block)
    print(block, flush=True)
    print("-----", flush=True)
open("/home/user/tools/gfx-target-check/test-record-20261211.txt", "w").write("\n\n".join(report))
print("DONE_CHECKER_MATRIX", flush=True)
