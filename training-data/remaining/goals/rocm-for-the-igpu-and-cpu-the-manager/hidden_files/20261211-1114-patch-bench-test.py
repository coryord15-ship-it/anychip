#!/usr/bin/env python3
"""Stage 3: does the patched build run gpt-oss MoE on the
iGPU? Discipline per the verify-loaded-model skill: pin the
file (path + bytes + sha256), read the flags from the
binary's own help, clean gate first, a no-flag control run
(expected to crash like the stock builds), then a short
canary with GGML_MGR_IGPU=1, then the full bench only if
the canary generates. Memory sampled before/after each run
with the same sampler (rocm-smi)."""
import subprocess, time, os

WORK = "~/joe-link/gap-probe"
BIN = "~/src/llama.cpp/build-hip-mgr/bin/llama-bench"
MODEL = "~/.lmstudio/models/lmstudio-community/gpt-oss-20b-GGUF/gpt-oss-20b-MXFP4.gguf"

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

def gpu_used(idx):
    rc, out = run(f"rocm-smi --showmeminfo vram 2>/dev/null | sed -n 's/.*GPU\\[{idx}\\].*Used Memory.*: \\([0-9]*\\).*/\\1/p' | head -1", 30)
    try:
        return int(out)
    except Exception:
        return -1

def bench(args, logname, cap, label, extra_env):
    env = {"HIP_VISIBLE_DEVICES": "2"}
    if extra_env:
        env.update(extra_env)
    e = dict(os.environ)
    e["PATH"] = "/opt/rocm/bin:" + e.get("PATH", "")
    e.update(env)
    logpath = os.path.join(WORK, logname)
    t0 = time.time()
    with open(logpath, "w") as lf:
        p = subprocess.Popen(f"timeout {cap} {BIN} -m {MODEL} {args}",
                             shell=True, stdout=lf, stderr=subprocess.STDOUT, env=e)
        while p.poll() is None:
            el = time.time() - t0
            if el > cap + 20:
                p.kill()
                break
            print(f"PROGRESS {label} {int(el)}s igpu_used={gpu_used(2)}", flush=True)
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                pass
    print(f"{label}_RC: {p.returncode} elapsed={int(time.time()-t0)}s igpu_used_after={gpu_used(2)}", flush=True)
    try:
        txt = open(logpath).read()
        print(f"{label}_LOG_TAIL: " + txt[-900:].replace("\n", " | "), flush=True)
        return txt
    except Exception as ex:
        print(f"{label}_LOG_ERR", ex, flush=True)
        return ""

# Pin the model.
print("PIN: " + run(f"ls -la {MODEL}", 30)[1], flush=True)
print("SHA256: " + run(f"sha256sum {MODEL}", 900)[1], flush=True)
# Flags from the binary itself.
print("HELP_FLAGS: " + run(f"{BIN} --help 2>&1 | grep -oE '\\-\\-?(ngl|n-gpu-layers|p|n|prompt|n-predict)[ ,]' | sort -u | tr '\\n' ' '", 30)[1], flush=True)
# Clean gate.
u0, u1, u2 = gpu_used(0), gpu_used(1), gpu_used(2)
procs = run("pgrep -a -f '[l]lama|[g]gml-rpc' | head -3", 30)[1]
clean = (0 <= u0 < 1_500_000_000) and (0 <= u1 < 500_000_000) and (0 <= u2 < 500_000_000) and not procs
print(f"BASELINE gpu0={u0} gpu1={u1} gpu2={u2} procs=[{procs}] CLEAN_GATE: {'PASS' if clean else 'DIRTY'}", flush=True)
if clean:
    bench("-ngl 99 -p 128 -n 32", "mgr-control.log", 300, "CONTROL_NOFLAG", None)
    canary = bench("-ngl 99 -p 32 -n 8", "mgr-canary.log", 300, "CANARY_FLAG", {"GGML_MGR_IGPU": "1"})
    if "t/s" in canary and "Aborted" not in canary:
        bench("-ngl 99 -p 128 -n 32", "mgr-full.log", 500, "FULL_FLAG", {"GGML_MGR_IGPU": "1"})
    else:
        print("FULL_SKIPPED: canary did not generate", flush=True)
print("DONE_PATCH_TEST", flush=True)
