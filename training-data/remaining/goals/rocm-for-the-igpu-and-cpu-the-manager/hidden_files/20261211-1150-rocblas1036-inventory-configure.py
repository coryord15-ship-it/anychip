#!/usr/bin/env python3
"""rocBLAS for gfx1036, stage A: inventory + configure.
Mirrors the proven R1 (gfx1010) recipe: amdclang++ (never
g++), msgpack-cxx dev present, side prefix install, stock
/opt/rocm untouched, upstream tree unmodified. Configure
with GPU_TARGETS=gfx1036 and report whether Tensile finds
or generates logic for the arch."""
import subprocess, os

SRC = "~/src/rocm-libraries/projects/rocblas"
BLD = "~/rocblas-gfx1036-build"
PFX = "~/rocblas-gfx1036-install"

def run(cmd, timeout=120, extra_env=None):
    env = dict(os.environ)
    env["PATH"] = "/opt/rocm/bin:" + env.get("PATH", "")
    if extra_env:
        env.update(extra_env)
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
        return p.returncode, (p.stdout + p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"

print("TREE: " + run(f"cd ~/src/rocm-libraries && git status --porcelain | head -5; git rev-parse --short HEAD", 60)[1].replace("\n", " | "), flush=True)
print("COMPILER: " + run("ls /opt/rocm/bin/amdclang++ && /opt/rocm/bin/amdclang++ --version | head -1", 30)[1].replace("\n", " | "), flush=True)
print("MSGPACK: " + run("dpkg -l libmsgpack-cxx-dev 2>/dev/null | tail -1; ls /usr/include/msgpack.hpp 2>/dev/null", 30)[1].replace("\n", " | "), flush=True)
print("TARGET_LISTS: " + run(f"grep -n 'gfx1036' {SRC}/CMakeLists.txt | head -3; grep -c 'gfx1036' {SRC}/CMakeLists.txt", 30)[1].replace("\n", " | "), flush=True)
print("LOGIC_DIRS: " + run(f"ls {SRC}/library/src/blas3/Tensile/Logic/asm_full/ 2>/dev/null | tr '\\n' ' '", 30)[1], flush=True)
print("LOGIC_GFX1036: " + run(f"grep -rl 'gfx1036' {SRC}/library/src/blas3/Tensile/Logic/ 2>/dev/null | head -5", 60)[1].replace("\n", " | "), flush=True)
print("LOGIC_GFX1030_FILES: " + run(f"find {SRC}/library/src/blas3/Tensile/Logic -iname '*navi21*' -o -iname '*gfx1030*' 2>/dev/null | head -6", 30)[1].replace("\n", " | "), flush=True)
print("R1_INSTALL_LAYOUT: " + run("ls ~/rocblas-gfx1010-install/lib/ 2>/dev/null | head -8; ls ~/rocblas-gfx1010-install/lib/rocblas/library/ 2>/dev/null | head -4", 30)[1].replace("\n", " | "), flush=True)
print("DISK: " + run("df -h ~ | tail -1", 30)[1], flush=True)

os.makedirs(BLD, exist_ok=True)
cfg = (f"cd {BLD} && cmake {SRC} "
       f"-DCMAKE_CXX_COMPILER=/opt/rocm/bin/amdclang++ "
       f"-DCMAKE_C_COMPILER=/opt/rocm/bin/amdclang "
       f"-DGPU_TARGETS=gfx1036 -DAMDGPU_TARGETS=gfx1036 "
       f"-DCMAKE_INSTALL_PREFIX={PFX} "
       f"-DCMAKE_BUILD_TYPE=Release -DBUILD_CLIENTS_TESTS=OFF -DBUILD_CLIENTS_BENCHMARKS=OFF "
       f"-DBUILD_CLIENTS_SAMPLES=OFF -DROCM_DIR=/opt/rocm 2>&1 | tail -30")
rc, out = run(cfg, 1200)
print(f"CONFIGURE rc={rc}:\n" + out[-2200:], flush=True)
print("DONE_STAGE_A", flush=True)
