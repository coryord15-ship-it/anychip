#!/usr/bin/env python3
"""Small-MoE retry: the first download was a 29-byte stub
(wrong filename). List the candidate repos' real files via
the HF API, pick a Q4_K_M GGUF of 1-3.5 GB, download it,
verify the size, then bench it fully on the iGPU with the
native gfx1036 build and the gfx1030+override build.
Q-tip health printed at the end."""
import subprocess, time, os, json, urllib.request

WORK = "~/joe-link/gap-probe"
SRC = "~/src/llama.cpp"
REPOS = ["Qwen/Qwen1.5-MoE-A2.7B-Chat-GGUF", "bartowski/Qwen1.5-MoE-A2.7B-Chat-GGUF"]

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

def streamed(cmd, logname, cap, label, extra_env=None):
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
        print(f"{label}_LOG_TAIL: " + txt[-900:].replace("\n", " | "), flush=True)
    except Exception as e:
        print(f"{label}_LOG_ERR", e, flush=True)

pick = None
for repo in REPOS:
    try:
        with urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}", timeout=30) as r:
            data = json.load(r)
        sibs = [(s["rfilename"], s.get("size", 0)) for s in data.get("siblings", [])]
        print(f"REPO {repo}: " + json.dumps([f for f, _ in sibs if f.endswith('.gguf')])[:400], flush=True)
        for fname, size in sibs:
            if fname.endswith(".gguf") and "q4_k_m" in fname.lower() and 1_000_000_000 < size < 3_500_000_000:
                pick = (repo, fname, size)
                break
    except Exception as e:
        print(f"REPO {repo}: API error {e}", flush=True)
    if pick:
        break
print("PICK:", pick, flush=True)

dest = None
if pick:
    repo, fname, size = pick
    dest = os.path.join(WORK, "small-moe.gguf")
    if not (os.path.exists(dest) and abs(os.path.getsize(dest) - size) < 1_000_000):
        rc, out = run(f"curl -sL --max-time 1500 -o {dest} \"https://huggingface.co/{repo}/resolve/main/{fname}\" && ls -la {dest}", 1560)
        print(f"DOWNLOAD rc={rc}: " + out.replace("\n", " | ")[:200], flush=True)
    else:
        print("DOWNLOAD: already present", flush=True)

if dest and os.path.exists(dest) and os.path.getsize(dest) > 1_000_000_000:
    b36 = os.path.join(SRC, "build-hip-gfx1036/bin/llama-bench")
    streamed(f"timeout 400 {b36} -m {dest} -ngl 99 -p 128 -n 32",
             "small-moe-native.log", 420, "SMALLMOE_NATIVE", {"HIP_VISIBLE_DEVICES": "2"})
    b30 = os.path.join(SRC, "build-hip-gfx1030/bin/llama-bench")
    streamed(f"timeout 400 {b30} -m {dest} -ngl 99 -p 128 -n 32",
             "small-moe-ovr.log", 420, "SMALLMOE_OVR",
             {"HIP_VISIBLE_DEVICES": "2", "HSA_OVERRIDE_GFX_VERSION": "10.3.0"})
else:
    print("SMALLMOE: no valid model file", flush=True)
print("QTIP_HEALTH: " + run("curl -s --max-time 5 http://127.0.0.1:8080/health", 30)[1], flush=True)
print("DONE_SMALL_MOE2", flush=True)
