#!/usr/bin/env python3
"""Two more methods for MoE math on the iGPU (iGPU-only
benches; Q-tip's server on the 9070 is not touched):
 A) Vulkan: build-vulkan llama-bench, device Vulkan2 (the
    iGPU), 35B -ngl 10. RADV drives gfx1036 natively - no
    architecture fiction involved.
 B) HIP under the gfx1030 override, with the quantized
    matmuls forced through rocBLAS (GGML_CUDA_FORCE_CUBLAS
    and GGML_HIP_FORCE_ROCBLAS both set; whichever the build
    honors) - rocBLAS is proven working under the override,
    ggml's own grouped kernels are the suspect.
Both streamed with heartbeats, output to log files, hard
caps, so the record survives either way.
"""
import subprocess, time, os

WORK = "~/joe-link/gap-probe"
SRC = "~/src/llama.cpp"
MODEL = "~/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"

def streamed_bench(cmd, logname, cap, label, extra_env=None):
    env = dict(os.environ)
    env["PATH"] = "/opt/rocm/bin:" + env.get("PATH", "")
    if extra_env:
        env.update(extra_env)
    logpath = os.path.join(WORK, logname)
    t0 = time.time()
    with open(logpath, "w") as lf:
        p = subprocess.Popen(cmd, shell=True, stdout=lf, stderr=subprocess.STDOUT, env=env)
        while p.poll() is None:
            el = time.time() - t0
            if el > cap:
                p.kill()
                break
            print(f"PROGRESS {label} {int(el)}s", flush=True)
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                pass
    print(f"{label}_RC: {p.returncode} elapsed={int(time.time()-t0)}s", flush=True)
    try:
        txt = open(logpath).read()
        print(f"{label}_LOG_TAIL: " + txt[-1000:].replace("\n", " | "), flush=True)
    except Exception as e:
        print(f"{label}_LOG_ERR", e, flush=True)

bench_vk = os.path.join(SRC, "build-vulkan/bin/llama-bench")
if os.path.exists(bench_vk):
    streamed_bench(f"timeout 540 {bench_vk} -m \"{MODEL}\" -ngl 10 -p 64 -n 16 -dev Vulkan2",
                   "moe-vulkan-igpu.log", 560, "VULKAN_MOE")
else:
    print("VULKAN_MOE: build-vulkan llama-bench missing", flush=True)

bench_30 = os.path.join(SRC, "build-hip-gfx1030/bin/llama-bench")
env_b = {"HSA_OVERRIDE_GFX_VERSION": "10.3.0", "HIP_VISIBLE_DEVICES": "2",
         "GGML_CUDA_FORCE_CUBLAS": "1", "GGML_HIP_FORCE_ROCBLAS": "1",
         "GGML_CUDA_FORCE_MMQ": "0"}
streamed_bench(f"timeout 540 {bench_30} -m \"{MODEL}\" -ngl 10 -p 64 -n 16",
               "moe-hip-forceblas.log", 560, "HIP_FORCEBLAS_MOE", env_b)
print("DONE_TWO_METHODS", flush=True)
