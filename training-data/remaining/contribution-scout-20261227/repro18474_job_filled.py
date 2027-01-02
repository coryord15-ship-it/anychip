# Joe Link job: rocm-libraries #18474 repro on the 9070 XT (Windows).
# Arms: probe (kernel-name logging attempt) -> check stock -> check guarded
# (TENSILE_AUTO_GSU_ALGO=1) -> hang stock -> hang guarded (only if stock hang
# completed clean; if stock hang wedges, we stop per the do-not-retry rule).
# Placeholders __TORCH_PY__ and '# Repro for ROCm/rocm-libraries #18474 (gfx1201 hipBLASLt BF16\n# MT128x128x32 DTVB1: wrong results ~1/400 + GPU hang under copy traffic).\n# Protocol re-implemented from the issue text (reporter\'s scripts not run):\n#   GEMM: torch.mm(x[100,5120], W[4096,5120].T, out=y[:, :4096]) in bf16.\n#   check mode: repeat N times, compare every result bit-for-bit vs first.\n#   hang mode: tight loop + a thread copying 4 MiB pageable host->GPU / 20 ms.\n# Usage: repro18474.py --mode probe|check|hang [--n 20000] [--seconds 600]\nimport argparse, json, os, sys, threading, time\n\nap = argparse.ArgumentParser()\nap.add_argument("--mode", required=True)\nap.add_argument("--n", type=int, default=20000)\nap.add_argument("--seconds", type=int, default=600)\nargs = ap.parse_args()\n\nimport torch\n\ndef emit(kind, **kw):\n    print(json.dumps({"kind": kind, **kw}), flush=True)\n\n# pick the gfx1201 (9070 XT) by name, never by assumed index\ndevs = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]\nidx = next((i for i, n in enumerate(devs) if "9070" in n or "1201" in n), None)\nif idx is None:\n    emit("fatal", error="no gfx1201 device by name", devices=devs); sys.exit(2)\ndev = torch.device("cuda", idx)\nfree, total = torch.cuda.mem_get_info(dev)\nemit("device", name=devs[idx], index=idx, vram_free_mib=free // 2**20,\n     vram_total_mib=total // 2**20, torch=torch.__version__, hip=torch.version.hip,\n     guard=os.environ.get("TENSILE_AUTO_GSU_ALGO"))\n\ntorch.manual_seed(20261227)\nx = torch.randn(100, 5120, dtype=torch.bfloat16, device=dev)\nW = torch.randn(4096, 5120, dtype=torch.bfloat16, device=dev)\ny = torch.empty(100, 8192, dtype=torch.bfloat16, device=dev)\nout = y[:, :4096]\n\ndef gemm():\n    return torch.mm(x, W.t(), out=out)\n\nif args.mode == "probe":\n    for _ in range(10):\n        gemm()\n    torch.cuda.synchronize(dev)\n    emit("probe_done")\n    sys.exit(0)\n\n# reference: first result; sanity anchor: fp32 GEMM on CPU (independent of\n# the GPU fp32 path -- on the rocm10.2 Windows build the on-device fp32 mm\n# died with hipErrorOutOfMemory despite 16 GB free; CPU anchor avoids that\n# path entirely and never blocks the protocol if it fails)\nref = gemm().clone()\ntorch.cuda.synchronize(dev)\ntry:\n    ref32 = (x.float().cpu() @ W.float().cpu().t())\n    anchor_maxdiff = (ref.float().cpu() - ref32).abs().max().item()\nexcept Exception as e:\n    anchor_maxdiff = None\n    emit("anchor_failed", error=f"{type(e).__name__}: {e}")\nemit("reference", anchor_fp32_maxdiff=anchor_maxdiff)\n\n# Compare path: torch.equal is broken on this stack (torch 2.15.0+rocm10.2.0\n# Windows nightly) -- it raises hipErrorOutOfMemory on the first call with\n# ~16 GB free (verified by a dedicated diagnostic: GEMM-only loop runs flat\n# for 3000 iters, equal arm dies at iteration 0). Compare bit-for-bit on CPU\n# instead: same sync-per-iteration structure as the reporter\'s loop (equal\n# returns a host bool, so his loop syncs every iteration too).\nref_cpu_i16 = ref.view(torch.int16).cpu()\n\ndef diff_count(r):\n    d = (r.view(torch.int16).cpu() != ref_cpu_i16)\n    return int(d.sum().item())\n\nif args.mode == "check":\n    wrong = 0\n    first_bad = None\n    t0 = time.time()\n    for i in range(args.n):\n        r = gemm()\n        nbad = diff_count(r)\n        if nbad:\n            wrong += 1\n            if first_bad is None:\n                first_bad = {"iter": i, "bad_elems": nbad,\n                             "total_elems": int(ref.numel())}\n                emit("first_bad", **first_bad)\n        if (i + 1) % 5000 == 0:\n            emit("check_progress", done=i + 1, wrong=wrong,\n                 elapsed_s=round(time.time() - t0, 1))\n    torch.cuda.synchronize(dev)\n    emit("check_done", n=args.n, wrong=wrong, elapsed_s=round(time.time() - t0, 1),\n         first_bad=first_bad)\n    sys.exit(0)\n\nif args.mode == "hang":\n    stop = threading.Event()\n    def copier():\n        host = torch.empty(4 * 2**20 // 2, dtype=torch.int16)  # 4 MiB pageable\n        while not stop.is_set():\n            _ = host.to(dev, non_blocking=False)\n            time.sleep(0.02)\n    th = threading.Thread(target=copier, daemon=True)\n    th.start()\n    t0 = time.time()\n    iters = 0\n    wrong = 0\n    while time.time() - t0 < args.seconds:\n        r = gemm()\n        iters += 1\n        if iters % 500 == 0:\n            torch.cuda.synchronize(dev)\n            if diff_count(r):\n                wrong += 1\n            emit("hang_progress", iters=iters, wrong_checks=wrong,\n                 elapsed_s=round(time.time() - t0, 1))\n    stop.set()\n    torch.cuda.synchronize(dev)\n    emit("hang_done", iters=iters, wrong_checks=wrong,\n         elapsed_s=round(time.time() - t0, 1), completed=True)\n    sys.exit(0)\n' are filled before submission.
import json, os, subprocess, sys

import glob
ATTEMPTS = []
def find_torch_python():
    cands = [r"D:\tools\fix193658-nightly-venv\Scripts\python.exe",
             r"D:\tools\issue2-stock-venv\Scripts\python.exe",
             r"D:\YourProject\gpu-driver-research\windows\venv-rocm10\Scripts\python.exe"]
    for pat in (r"D:\tools\*\Scripts\python.exe", r"D:\*\Scripts\python.exe",
                r"C:\Python*\python.exe"):
        cands.extend(glob.glob(pat))
    cands.append(sys.executable)
    seen = set()
    for py in cands:
        if py in seen or not os.path.exists(py):
            continue
        seen.add(py)
        try:
            out = subprocess.run(
                [py, "-c", "import torch, json; print(json.dumps({'v': torch.__version__, 'hip': torch.version.hip}))"],
                capture_output=True, text=True, timeout=180)
            tail = ((out.stderr or "").strip().splitlines() or [""])[-1][:200]
            info = None
            if out.returncode == 0:
                try:
                    info = json.loads(out.stdout.strip().splitlines()[-1])
                except Exception:
                    info = None
            ATTEMPTS.append({"path": py, "rc": out.returncode, "info": info, "err_tail": tail})
            if info and info.get("hip"):
                return py
        except Exception as e:
            ATTEMPTS.append({"path": py, "rc": None, "info": None,
                             "err_tail": f"{type(e).__name__}: {e}"[:200]})
    return None

PY = None  # resolved after emit() is defined, below
WORK = r"D:\tools\repro-18474"
os.makedirs(WORK, exist_ok=True)
SCRIPT = os.path.join(WORK, "repro18474.py")
with open(SCRIPT, "w", encoding="utf-8") as f:
    f.write('# Repro for ROCm/rocm-libraries #18474 (gfx1201 hipBLASLt BF16\n# MT128x128x32 DTVB1: wrong results ~1/400 + GPU hang under copy traffic).\n# Protocol re-implemented from the issue text (reporter\'s scripts not run):\n#   GEMM: torch.mm(x[100,5120], W[4096,5120].T, out=y[:, :4096]) in bf16.\n#   check mode: repeat N times, compare every result bit-for-bit vs first.\n#   hang mode: tight loop + a thread copying 4 MiB pageable host->GPU / 20 ms.\n# Usage: repro18474.py --mode probe|check|hang [--n 20000] [--seconds 600]\nimport argparse, json, os, sys, threading, time\n\nap = argparse.ArgumentParser()\nap.add_argument("--mode", required=True)\nap.add_argument("--n", type=int, default=20000)\nap.add_argument("--seconds", type=int, default=600)\nargs = ap.parse_args()\n\nimport torch\n\ndef emit(kind, **kw):\n    print(json.dumps({"kind": kind, **kw}), flush=True)\n\n# pick the gfx1201 (9070 XT) by name, never by assumed index\ndevs = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]\nidx = next((i for i, n in enumerate(devs) if "9070" in n or "1201" in n), None)\nif idx is None:\n    emit("fatal", error="no gfx1201 device by name", devices=devs); sys.exit(2)\ndev = torch.device("cuda", idx)\nfree, total = torch.cuda.mem_get_info(dev)\nemit("device", name=devs[idx], index=idx, vram_free_mib=free // 2**20,\n     vram_total_mib=total // 2**20, torch=torch.__version__, hip=torch.version.hip,\n     guard=os.environ.get("TENSILE_AUTO_GSU_ALGO"))\n\ntorch.manual_seed(20261227)\nx = torch.randn(100, 5120, dtype=torch.bfloat16, device=dev)\nW = torch.randn(4096, 5120, dtype=torch.bfloat16, device=dev)\ny = torch.empty(100, 8192, dtype=torch.bfloat16, device=dev)\nout = y[:, :4096]\n\ndef gemm():\n    return torch.mm(x, W.t(), out=out)\n\nif args.mode == "probe":\n    for _ in range(10):\n        gemm()\n    torch.cuda.synchronize(dev)\n    emit("probe_done")\n    sys.exit(0)\n\n# reference: first result; sanity anchor: fp32 GEMM on CPU (independent of\n# the GPU fp32 path -- on the rocm10.2 Windows build the on-device fp32 mm\n# died with hipErrorOutOfMemory despite 16 GB free; CPU anchor avoids that\n# path entirely and never blocks the protocol if it fails)\nref = gemm().clone()\ntorch.cuda.synchronize(dev)\ntry:\n    ref32 = (x.float().cpu() @ W.float().cpu().t())\n    anchor_maxdiff = (ref.float().cpu() - ref32).abs().max().item()\nexcept Exception as e:\n    anchor_maxdiff = None\n    emit("anchor_failed", error=f"{type(e).__name__}: {e}")\nemit("reference", anchor_fp32_maxdiff=anchor_maxdiff)\n\n# Compare path: torch.equal is broken on this stack (torch 2.15.0+rocm10.2.0\n# Windows nightly) -- it raises hipErrorOutOfMemory on the first call with\n# ~16 GB free (verified by a dedicated diagnostic: GEMM-only loop runs flat\n# for 3000 iters, equal arm dies at iteration 0). Compare bit-for-bit on CPU\n# instead: same sync-per-iteration structure as the reporter\'s loop (equal\n# returns a host bool, so his loop syncs every iteration too).\nref_cpu_i16 = ref.view(torch.int16).cpu()\n\ndef diff_count(r):\n    d = (r.view(torch.int16).cpu() != ref_cpu_i16)\n    return int(d.sum().item())\n\nif args.mode == "check":\n    wrong = 0\n    first_bad = None\n    t0 = time.time()\n    for i in range(args.n):\n        r = gemm()\n        nbad = diff_count(r)\n        if nbad:\n            wrong += 1\n            if first_bad is None:\n                first_bad = {"iter": i, "bad_elems": nbad,\n                             "total_elems": int(ref.numel())}\n                emit("first_bad", **first_bad)\n        if (i + 1) % 5000 == 0:\n            emit("check_progress", done=i + 1, wrong=wrong,\n                 elapsed_s=round(time.time() - t0, 1))\n    torch.cuda.synchronize(dev)\n    emit("check_done", n=args.n, wrong=wrong, elapsed_s=round(time.time() - t0, 1),\n         first_bad=first_bad)\n    sys.exit(0)\n\nif args.mode == "hang":\n    stop = threading.Event()\n    def copier():\n        host = torch.empty(4 * 2**20 // 2, dtype=torch.int16)  # 4 MiB pageable\n        while not stop.is_set():\n            _ = host.to(dev, non_blocking=False)\n            time.sleep(0.02)\n    th = threading.Thread(target=copier, daemon=True)\n    th.start()\n    t0 = time.time()\n    iters = 0\n    wrong = 0\n    while time.time() - t0 < args.seconds:\n        r = gemm()\n        iters += 1\n        if iters % 500 == 0:\n            torch.cuda.synchronize(dev)\n            if diff_count(r):\n                wrong += 1\n            emit("hang_progress", iters=iters, wrong_checks=wrong,\n                 elapsed_s=round(time.time() - t0, 1))\n    stop.set()\n    torch.cuda.synchronize(dev)\n    emit("hang_done", iters=iters, wrong_checks=wrong,\n         elapsed_s=round(time.time() - t0, 1), completed=True)\n    sys.exit(0)\n')

def emit(kind, **kw):
    print(json.dumps({"kind": kind, **kw}), flush=True)
PY = find_torch_python()
emit("torch_search", attempts=ATTEMPTS)
if PY is None:
    emit("fatal", error="no Windows python with torch+HIP found; nothing installed, stopping")
    print("PROGRESS label=repro18474 done=1 total=1 value=blocked", flush=True)
    sys.exit(3)
emit("torch_python", path=PY)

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
        rr = subprocess.run([smi, "static", "--asic"], capture_output=True, text=True, timeout=60)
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
try:
    san = subprocess.run([PY, "-c",
                          "import torch;print([torch.cuda.get_device_name(i) "
                          "for i in range(torch.cuda.device_count())]);"
                          "print(torch.cuda.mem_get_info(0))"],
                         capture_output=True, text=True, timeout=120)
    emit("post_sanity", rc=san.returncode, out=(san.stdout or "")[:400],
         err=(san.stderr or "")[-300:])
except Exception as e:
    emit("post_sanity", error=f"{type(e).__name__}: {e} (GPU may be wedged)")
print("PROGRESS label=repro18474 done=1 total=1 value=done", flush=True)
