#!/usr/bin/env python3
"""gfx1201 client build, FIX 4.
Fix 3 died: clang++ 'unsupported HIP gpu architecture: gfx1170' — the
client build compiled for a default arch list despite --gpu-targets.
This job: (1) locate the client CMake project + how it takes arch
targets, (2) configure+build in a FRESH dir with gfx1201 forced via
-DGPU_TARGETS and -DCMAKE_HIP_ARCHITECTURES and AMDGPU_TARGETS env,
(3) if the binary appears, stage it where Tensile looks and run the
M=1024 smoke in the same job. Real exit codes, loud failures.
"""
import subprocess, os

WORK = "~/joe-link/gap-probe"
PYLIBS = "~/joe-link/gap-probe/pylibs"
TDIR = "~/src/rocm-libraries/shared/tensile"
SMOKE = "~/joe-link/gap-probe/tune-smoke"

def run(cmd, timeout=300, cwd=WORK, env_extra=None):
    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, cwd=cwd, env=env)
        return r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return -99, f"HANG after {timeout}s"

print("=== locate client cmake project ===", flush=True)
rc, out = run("""grep -rl 'tensile-client' ~/src/rocm-libraries/shared/tensile --include='CMakeLists.txt' 2>/dev/null | head -5;
echo ---INVOKE-TASK---;
grep -rn 'build-client\\|build_client' ~/src/rocm-libraries/shared/tensile/tasks.py 2>/dev/null | head -10;
ls ~/src/rocm-libraries/shared/tensile/*.py ~/src/rocm-libraries/shared/tensile/*.md 2>/dev/null | head;
echo ---ARCH-CONTROL---;
grep -rn 'GPU_TARGETS\\|CMAKE_HIP_ARCHITECTURES\\|AMDGPU_TARGETS' ~/src/rocm-libraries/shared/tensile/CMakeLists.txt ~/src/rocm-libraries/shared/tensile/next-cmake/CMakeLists.txt 2>/dev/null | head -15""", 240)
print(out, flush=True)
print("DONE_FIX4_PART1", flush=True)
