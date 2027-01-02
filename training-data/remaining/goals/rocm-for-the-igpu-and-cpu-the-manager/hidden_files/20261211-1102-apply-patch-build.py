#!/usr/bin/env python3
"""Stage 2: apply the manager patch to ggml-cuda.cu and
build build-hip-mgr (gfx1201+gfx1036). The patch is three
count-verified edits, all behind the GGML_MGR_IGPU env
flag; a backup is taken first and restored on any failure.
  1. helper ggml_mgr_igpu_enabled() before needs_sync
  2. needs_sync returns true when the flag is set
  3. the fast-path gate in ggml_cuda_mul_mat_id is skipped
     when the flag is set -> control falls to the built-in
     host-sorted per-expert fallback (dense matmuls)
Then mirror the gfx1036 build's cmake flags for the new
build dir and compile llama-bench + llama-server."""
import subprocess, time, os, shutil, sys

SRC = "~/src/llama.cpp"
CU = os.path.join(SRC, "ggml/src/ggml-cuda/ggml-cuda.cu")
BAK = CU + ".orig-mgr"

def run(cmd, timeout=120):
    env = dict(os.environ)
    env["PATH"] = "/opt/rocm/bin:" + env.get("PATH", "")
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
        return p.returncode, (p.stdout + p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"

print("GIT_STATUS: " + run(f"git -C {SRC} status --porcelain | head -5", 30)[1], flush=True)
shutil.copy2(CU, BAK)
text = open(CU).read()

EDITS = [
    # 1. helper + needs_sync gate: anchor on needs_sync's unique first check
    ("""    if ((src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) || dst->type != GGML_TYPE_F32) {
        return true;
    }""",
     """    if (ggml_mgr_igpu_enabled()) {
        return true;
    }

    if ((src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) || dst->type != GGML_TYPE_F32) {
        return true;
    }"""),
    # helper definition, placed right before needs_sync's comment line
    ("""// returns true when ggml_cuda_mul_mat_id takes the fallback path that requires stream synchronization""",
     """// [MGR] manager mode (Cory's iGPU dispatcher): when GGML_MGR_IGPU is set,
// MUL_MAT_ID is forced onto the host-sorted per-expert fallback - dense
// matmuls the iGPU is verified on - instead of the grouped kernels.
static bool ggml_mgr_igpu_enabled() {
    static const bool enabled = getenv("GGML_MGR_IGPU") != nullptr;
    return enabled;
}

// returns true when ggml_cuda_mul_mat_id takes the fallback path that requires stream synchronization"""),
    # 3. fast-path gate
    ("""    // [TAG_MUL_MAT_ID_CUDA_GRAPHS]
    if ((src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16) && dst->type == GGML_TYPE_F32) {""",
     """    // [TAG_MUL_MAT_ID_CUDA_GRAPHS]
    if (!ggml_mgr_igpu_enabled() && (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16) && dst->type == GGML_TYPE_F32) {"""),
]

ok = True
for i, (old, new) in enumerate(EDITS):
    n = text.count(old)
    print(f"EDIT {i}: anchor count = {n}", flush=True)
    if n != 1:
        ok = False
        break
    text = text.replace(old, new)
if not ok:
    shutil.copy2(BAK, CU)
    print("PATCH_ABORTED: backup restored", flush=True)
    print("DONE_PATCH_BUILD", flush=True)
    sys.exit(0)
open(CU, "w").write(text)
rc, out = run(f"git -C {SRC} diff --stat", 30)
print("PATCH_APPLIED: " + out.replace("\n", " | ")[:300], flush=True)

# Mirror the gfx1036 build's flags.
rc, cache = run(f"grep -E 'AMDGPU_TARGETS|CMAKE_HIP_ARCHITECTURES|GGML_HIP:|CMAKE_BUILD_TYPE' {SRC}/build-hip-gfx1036/CMakeCache.txt", 30)
print("GFX1036_CACHE: " + cache.replace("\n", " | ")[:400], flush=True)
arch_flag = "-DAMDGPU_TARGETS=gfx1201;gfx1036"
if "CMAKE_HIP_ARCHITECTURES" in cache and "AMDGPU_TARGETS" not in cache:
    arch_flag = "-DCMAKE_HIP_ARCHITECTURES=gfx1201;gfx1036"
bdir = os.path.join(SRC, "build-hip-mgr")
rc, out = run(f"cmake -S {SRC} -B {bdir} -DGGML_HIP=ON '{arch_flag}' -DCMAKE_BUILD_TYPE=Release 2>&1 | tail -4", 600)
print(f"CONFIGURE rc={rc}: " + out.replace("\n", " | ")[:300], flush=True)
if rc == 0:
    t0 = time.time()
    p = subprocess.Popen(f"cmake --build {bdir} -j 8 --target llama-bench llama-server 2>&1 | tail -6",
                         shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         env={**os.environ, "PATH": "/opt/rocm/bin:" + os.environ.get("PATH", "")})
    while p.poll() is None:
        print(f"PROGRESS BUILD {int(time.time()-t0)}s", flush=True)
        try:
            p.wait(timeout=45)
        except subprocess.TimeoutExpired:
            pass
    tail = p.stdout.read() if p.stdout else ""
    print(f"BUILD rc={p.returncode} elapsed={int(time.time()-t0)}s: " + tail.replace("\n", " | ")[:400], flush=True)
    print("BINARIES: " + run(f"ls -la {bdir}/bin/llama-bench {bdir}/bin/llama-server", 30)[1], flush=True)
print("DONE_PATCH_BUILD", flush=True)
