#!/usr/bin/env python3
"""ROCm first look at the iGPU (gfx1036, RDNA 2, 2 CUs) —
the one seat never given the ROCm treatment. Small pieces:
 1) rocminfo's view of the iGPU agent.
 2) Build llama-bench for gfx1036 (fallback gfx1030) and run
    the 0.5B model on the iGPU ALONE (HIP_VISIBLE_DEVICES=2),
    pp/tg numbers.
 3) PyTorch sighting: torch1201 venv, HIP_VISIBLE_DEVICES=2
    (+ HSA_OVERRIDE_GFX_VERSION=10.3.0), device name + a small
    matmul checked against CPU.
The live Q-tip server on the 9070 is NOT touched.
"""
import subprocess, time, os

HOME = "~"
SRC = os.path.join(HOME, "src/llama.cpp")
WORK = "~/joe-link/gap-probe"
MODEL05 = "~/l2r/models/qwen2.5-0.5b-instruct-q4_k_m.gguf"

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

def streamed(cmd, logpath, cap, label):
    t0 = time.time()
    with open(logpath, "w") as lf:
        p = subprocess.Popen(cmd, shell=True, stdout=lf, stderr=subprocess.STDOUT,
                             env={**os.environ, "PATH": "/opt/rocm/bin:" + os.environ.get("PATH", "")})
        while p.poll() is None:
            el = time.time() - t0
            if el > cap:
                p.kill()
                return -99, int(el)
            print(f"PROGRESS {label} {int(el)}s", flush=True)
            try:
                p.wait(timeout=45)
            except subprocess.TimeoutExpired:
                pass
    return p.returncode, int(time.time() - t0)

print("ROCmINFO_IGPU: " + run("rocminfo 2>/dev/null | grep -B2 -A8 'gfx1036' | head -30", 60)[1].replace("\n", " | ")[:800], flush=True)
print("AGENTS: " + run("rocminfo 2>/dev/null | grep -E 'Marketing Name' | head -5", 60)[1].replace("\n", " | "), flush=True)

built = None
for target in ["gfx1036", "gfx1030"]:
    bld = os.path.join(SRC, f"build-hip-{target}")
    bench = os.path.join(bld, "bin/llama-bench")
    if os.path.exists(bench):
        built = (target, bench)
        print(f"BUILD exists for {target}", flush=True)
        break
    print(f"configuring build-hip-{target}...", flush=True)
    rc, out = run(f"cmake -S {SRC} -B {bld} -DGGML_HIP=ON -DAMDGPU_TARGETS={target} "
                  f"-DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF 2>&1 | tail -3", 300)
    print(f"CONFIG[{target}] rc={rc}: " + out.replace("\n", " | ")[:300], flush=True)
    if rc != 0:
        continue
    rc, secs = streamed(f"cmake --build {bld} --target llama-bench -j 8",
                        os.path.join(WORK, f"llama-bench-{target}-build.log"), 2400, f"build-{target}")
    print(f"BUILD[{target}] rc={rc} secs={secs}", flush=True)
    if rc == 0 and os.path.exists(bench):
        built = (target, bench)
        break

if built:
    target, bench = built
    print("BENCH_TARGET:", target, flush=True)
    env = {"HIP_VISIBLE_DEVICES": "2"}
    if target == "gfx1030":
        env["HSA_OVERRIDE_GFX_VERSION"] = "10.3.0"
    rc, out = run(f"timeout 600 {bench} -m {MODEL05} -ngl 99 -p 512 -n 128 2>&1 | tail -8", 660, env)
    print(f"BENCH_IGPU[{target}] rc={rc}: " + out.replace("\n", " | ")[:900], flush=True)
else:
    print("BENCH_IGPU: no build succeeded", flush=True)

tp = os.path.join(HOME, "torch1201-venv/bin/python")
if os.path.exists(tp):
    code = ("import torch; print('torch', torch.__version__); "
            "print('avail', torch.cuda.is_available()); "
            "print('name', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'); "
            "a=torch.randn(512,512,device='cuda'); b=torch.randn(512,512,device='cuda'); "
            "c=(a@b); ref=(a.cpu()@b.cpu()); "
            "print('matmul_max_err', float((c.cpu()-ref).abs().max()))")
    rc, out = run(f"{tp} -c \"{code}\" 2>&1 | tail -5", 300,
                  {"HIP_VISIBLE_DEVICES": "2", "HSA_OVERRIDE_GFX_VERSION": "10.3.0"})
    print(f"TORCH_IGPU rc={rc}: " + out.replace("\n", " | ")[:600], flush=True)
else:
    print("TORCH_IGPU: torch1201 venv missing", flush=True)
print("DONE_ROCM_IGPU_PROBE", flush=True)
