# Joe Link job: rocm-libraries #18474 repro on the 9070 XT (Windows).
# Arms: probe (kernel-name logging attempt) -> check stock -> check guarded
# (TENSILE_AUTO_GSU_ALGO=1) -> hang stock -> hang guarded (only if stock hang
# completed clean; if stock hang wedges, we stop per the do-not-retry rule).
# Placeholders __TORCH_PY__ and __REPRO_SRC__ are filled before submission.
import json, os, subprocess, sys

PY = __TORCH_PY__
WORK = r"D:\tools\repro-18474"
os.makedirs(WORK, exist_ok=True)
SCRIPT = os.path.join(WORK, "repro18474.py")
with open(SCRIPT, "w", encoding="utf-8") as f:
    f.write(__REPRO_SRC__)

def emit(kind, **kw):
    print(json.dumps({"kind": kind, **kw}), flush=True)

def kill_tree(pid):
    subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)],
                   capture_output=True, text=True)

def run_arm(name, argv, env_extra, timeout_s):
    env = dict(os.environ)
    env.update(env_extra)
    env.pop("TENSILE_AUTO_GSU_ALGO", None)
    if "TENSILE_AUTO_GSU_ALGO" in env_extra:
        env["TENSILE_AUTO_GSU_ALGO"] = env_extra["TENSILE_AUTO_GSU_ALGO"]
    logp = os.path.join(WORK, f"{name}.log")
    emit("arm_start", arm=name, timeout_s=timeout_s)
    p = subprocess.Popen([PY, SCRIPT] + argv, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, env=env)
    timed_out = False
    try:
        out, _ = p.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        timed_out = True
        kill_tree(p.pid)
        try:
            out, _ = p.communicate(timeout=30)
        except Exception:
            out = ""
    with open(logp, "w") as f:
        f.write(out or "")
    tail = (out or "").strip().splitlines()[-14:]
    emit("arm_done", arm=name, rc=p.returncode, timed_out=timed_out, tail=tail)
    return p.returncode, timed_out, out or ""

# baseline: no llama-server should be running (Q-tip down)
r = subprocess.run(["tasklist"], capture_output=True, text=True)
llama = [ln for ln in r.stdout.splitlines() if "llama" in ln.lower()]
emit("baseline", llama_processes=llama)
for smi in (r"C:\Program Files\AMD\ROCm\7.2\bin\amd-smi.exe",
            r"C:\Program Files\AMD\ROCm\10.2\bin\amd-smi.exe"):
    if os.path.exists(smi):
        rr = subprocess.run([smi, "static", "--asic"], capture_output=True, text=True)
        emit("amd_smi", path=smi, out=(rr.stdout or "")[:400])
        break

# 1) probe with hipBLASLt logging cranked up (kernel identity evidence)
rc, to, out = run_arm("probe", ["--mode", "probe"],
                      {"HIPBLASLT_LOG_MASK": "255", "HIPBLASLT_LOG_LEVEL": "4"}, 300)
hits = [ln[:300] for ln in out.splitlines()
        if any(k in ln for k in ("MT128", "70726", "Cijk", "kernel", "Kernel",
                                 "solution", "hipblaslt", "algo"))]
emit("probe_kernel_lines", lines=hits[:30])

# 2) wrong-results check, stock env
rcA, toA, _ = run_arm("check_stock", ["--mode", "check", "--n", "20000"], {}, 1200)
# 3) wrong-results check, zinc guard on
rcC, toC, _ = run_arm("check_guard", ["--mode", "check", "--n", "20000"],
                      {"TENSILE_AUTO_GSU_ALGO": "1"}, 1200)
# 4) hang attempt, stock env (LAST risky arm; guarded hang only if this completes)
rcB, toB, _ = run_arm("hang_stock", ["--mode", "hang", "--seconds", "600"], {}, 780)
hang_reproduced = bool(toB)
if not hang_reproduced and rcB == 0:
    rcD, toD, _ = run_arm("hang_guard", ["--mode", "hang", "--seconds", "600"],
                          {"TENSILE_AUTO_GSU_ALGO": "1"}, 780)
    emit("hang_guard_result", rc=rcD, timed_out=toD)
else:
    emit("hang_guard_skipped", reason="stock hang wedged or errored; do-not-retry rule")

# post-run device sanity (fresh tiny process)
san = subprocess.run([PY, "-c",
                      "import torch;print([torch.cuda.get_device_name(i) "
                      "for i in range(torch.cuda.device_count())]);"
                      "print(torch.cuda.mem_get_info(0))"],
                     capture_output=True, text=True, timeout=120)
emit("post_sanity", rc=san.returncode, out=(san.stdout or "")[:400],
     err=(san.stderr or "")[-300:])
print("PROGRESS label=repro18474 done=1 total=1 value=done", flush=True)
