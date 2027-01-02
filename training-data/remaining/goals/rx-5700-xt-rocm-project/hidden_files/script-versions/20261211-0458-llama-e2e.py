#!/usr/bin/env python3
"""Step 5, second half: one real workload end to end. Run
llama-bench (Qwen2.5-0.5B, all layers on the 9070 XT) stock vs
override. Builds a gfx1201 llama-bench first if no suitable binary
exists. Also greps dmesg for GPU resets around the sweep deaths.
Long phases run in the background with heartbeat prints.
"""
import subprocess, os, time, glob

WORK = "~/joe-link/gap-probe"
SIDE = "~/hipblaslt-override/library"
LLAMA = "~/src/llama.cpp"

def run(cmd, timeout=300, cwd=WORK, extra_env=None):
    env = dict(os.environ)
    env["PATH"] = "/opt/rocm/bin:" + env.get("PATH", "")
    if extra_env:
        env.update(extra_env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, cwd=cwd, env=env)
        return r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return f"HANG after {timeout}s"

def bg_wait(tag, done_file, max_s=2400):
    deadline = time.time() + max_s
    while time.time() < deadline:
        time.sleep(45)
        st = run(f"tail -1 {done_file} 2>/dev/null", 60).strip()
        print("HEARTBEAT", tag, st[:100], flush=True)
        if os.path.exists(done_file + ".done"):
            return True
    return False

print(run("sudo -n dmesg 2>/dev/null | grep -iE 'amdgpu.*(reset|timeout|hang)|ring.*timeout|GPU reset' | tail -6"), flush=True)
print(run("ls ~/src/llama.cpp/build*/bin/llama-bench 2>/dev/null; ls ~/.lmstudio/models/ 2>/dev/null | head"), flush=True)
model = run("find ~/.lmstudio/models ~/src/llama.cpp -iname '*0.5b*.gguf' 2>/dev/null | head -3").strip()
print("model candidates:", model, flush=True)
MODEL = model.split("\n")[0] if model else ""

bench = run("ls ~/src/llama.cpp/build*/bin/llama-bench 2>/dev/null | head -1").strip()
if bench:
    probe = run(f"HIP_VISIBLE_DEVICES=0 timeout 120 {bench} -m '{MODEL}' -ngl 99 -p 64 -n 16 2>&1 | tail -4", 200)
    print("probe existing bench:", probe, flush=True)
    if "error" in probe.lower() or "failed" in probe.lower() or "pp64" not in probe:
        bench = ""
if not bench:
    print("building llama-bench for gfx1201...", flush=True)
    run("rm -rf ~/src/llama.cpp/build-hip1201; mkdir -p ~/src/llama.cpp/build-hip1201", 60)
    log = os.path.join(WORK, "llama-build.log")
    run(f"cd ~/src/llama.cpp/build-hip1201 && nohup sh -c 'cmake .. -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1201 -DCMAKE_BUILD_TYPE=Release > {log} 2>&1 && cmake --build . --target llama-bench -j 8 >> {log} 2>&1; touch {log}.done' > /dev/null 2>&1 & echo bg", 60)
    ok = bg_wait("llama-build", log, 3000)
    print("build done:", ok, run(f"tail -3 {log}", 60), flush=True)
    bench = os.path.join(LLAMA, "build-hip1201/bin/llama-bench")

if MODEL and os.path.exists(bench):
    for tag, extra in (("LLAMA_STOCK", None), ("LLAMA_OVERRIDE", {"HIPBLASLT_TENSILE_LIBPATH": SIDE})):
        out = run(f"HIP_VISIBLE_DEVICES=0 timeout 600 {bench} -m '{MODEL}' -ngl 99 -p 512 -n 128 2>&1 | grep -E 'pp512|tg128|error' | head -4", 700, extra_env=extra)
        print(tag, out, flush=True)
else:
    print("SKIP_BENCH bench:", bench, "model:", MODEL, flush=True)
print("DONE_LLAMA_E2E", flush=True)
