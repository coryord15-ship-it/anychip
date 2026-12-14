import json, os, subprocess, sys, tempfile, shutil
from pathlib import Path
CHK = os.environ.get("ANYCHIP_CHECKER2") or str(Path(__file__).resolve().parent.parent / "gfx_target_check2.py")
def build_fixture(root):
    os.makedirs(f"{root}/rocm/bin"); os.makedirs(f"{root}/rocm/amdgcn/bitcode")
    os.makedirs(f"{root}/rocm/lib/rocblas/library"); os.makedirs(f"{root}/rocm/lib/hipblaslt/library")
    os.makedirs(f"{root}/rocm/.info")
    open(f"{root}/rocm/.info/version", "w").write("7.2.4-fixture\n")
    stub = '#!/bin/sh\nfor a in "$@"; do case "$a" in *gfx1201*) exit 0;; *gfx*) exit 1;; esac; done\nexit 0\n'
    p = f"{root}/rocm/bin/clang++"; open(p, "w").write(stub); os.chmod(p, 0o755)
    open(f"{root}/rocm/amdgcn/bitcode/oclc_isa_version_1201.bc", "w").write("x")
    open(f"{root}/rocm/lib/rocblas/library/Kernels.so-000-gfx1201.hsaco", "w").write("x")
    open(f"{root}/rocm/lib/hipblaslt/library/TensileLibrary_gfx1201.dat", "w").write("x")
    t = f"{root}/tree"
    os.makedirs(f"{t}/projects/rocblas"); os.makedirs(f"{t}/shared/tensile/Tensile/Source/cmake")
    open(f"{t}/projects/rocblas/CMakeLists.txt", "w").write('set( TARGET_LIST_ROCM_7.2 "gfx1201")\n')
    open(f"{t}/shared/tensile/Tensile/Source/cmake/TensileSupportedArchitectures.cmake", "w").write('"gfx1201"\n')
    open(f"{t}/shared/tensile/Tensile/Common.py", "w").write("SupportedISA = [(12,0,1)]\n")
    open(f"{t}/shared/tensile/Tensile/AsmCaps.py", "w").write("AsmCaps = {\n(12, 0, 1): {},\n}\n")
    return f"{root}/rocm", t
def run(rocm, tree, target="gfx1201", extra=None):
    cmd = [sys.executable, CHK, "--target", target, "--rocm-path", rocm, "--tree", tree, "--json"] + (extra or [])
    p = subprocess.run(cmd, capture_output=True, text=True)
    return p.returncode, json.loads(p.stdout)
def layer(rep, name):
    return next(l["status"] for l in rep["layers"] if l["name"] == name)
fails = []
def expect(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond: fails.append(msg)


def test_checker2_end_to_end():
    base = tempfile.mkdtemp()
    rocm, tree = build_fixture(base)
    rc, rep = run(rocm, tree)
    expect(rc == 0 and rep["build_ship"] == "build/ship ready", "fixture gfx1201 all-pass, rc=0")
    expect(rep["rocm_version"].startswith("7.2.4"), "version stamped")
    # mutation 1: AsmCaps entry removed -> tensile FAIL only
    shutil.copytree(base, base + "m1"); 
    open(f"{base}m1/tree/shared/tensile/Tensile/AsmCaps.py", "w").write("AsmCaps = {\n(11, 0, 0): {},\n}\n")
    rc, rep = run(f"{base}m1/rocm", f"{base}m1/tree")
    expect(rc == 1 and layer(rep, "tensile-gates") == "fail" and layer(rep, "compiler") == "pass", "mutation AsmCaps -> tensile fails alone")
    # mutation 2: bitcode removed -> devlibs FAIL only
    shutil.copytree(base, base + "m2"); os.remove(f"{base}m2/rocm/amdgcn/bitcode/oclc_isa_version_1201.bc")
    rc, rep = run(f"{base}m2/rocm", f"{base}m2/tree")
    expect(rc == 1 and layer(rep, "devlibs") == "fail" and layer(rep, "tensile-gates") == "pass", "mutation bitcode -> devlibs fails alone")
    # mutation 3: CMake target removed -> rocblas-gate FAIL only
    shutil.copytree(base, base + "m3")
    open(f"{base}m3/tree/projects/rocblas/CMakeLists.txt", "w").write('set( TARGET_LIST_ROCM_7.2 "gfx1100")\n')
    rc, rep = run(f"{base}m3/rocm", f"{base}m3/tree")
    expect(rc == 1 and layer(rep, "rocblas-gate") == "fail" and layer(rep, "devlibs") == "pass", "mutation CMake -> rocblas-gate fails alone")
    # mutation 4: installed hsaco removed -> installed FAIL only
    shutil.copytree(base, base + "m4"); os.remove(f"{base}m4/rocm/lib/rocblas/library/Kernels.so-000-gfx1201.hsaco")
    rc, rep = run(f"{base}m4/rocm", f"{base}m4/tree")
    expect(rc == 1 and layer(rep, "installed-rocblas") == "fail" and layer(rep, "rocblas-gate") == "pass", "mutation installed -> installed fails alone")
    # binary mode: no tree -> gates UNKNOWN, not FAIL
    rc, rep = run(rocm, tree, extra=["--mode", "binary"])
    expect(layer(rep, "rocblas-gate") == "unknown" and layer(rep, "tensile-gates") == "unknown", "binary mode -> source gates UNKNOWN")
    # wrong target on fixture
    rc, rep = run(rocm, tree, target="gfx1310")
    expect(rc == 1 and layer(rep, "compiler") == "fail" and layer(rep, "devlibs") == "fail", "gfx1310 on gfx1201 fixture fails compiler+devlibs")

    print("RESULT:", "ALL PASS" if not fails else f"{len(fails)} FAILURES")
    assert not fails, f"{len(fails)} check(s) failed: {fails}"


if __name__ == "__main__":
    try:
        test_checker2_end_to_end()
    except AssertionError:
        sys.exit(1)
    sys.exit(0)
