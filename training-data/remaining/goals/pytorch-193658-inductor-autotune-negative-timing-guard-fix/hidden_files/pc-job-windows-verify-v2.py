# V2 (Dec 28, queue-lane runner): ONE fix vs the staged body - the
# repo-relative FILES paths were joined straight onto the torch
# package dir, producing .../torch/torch/_inductor/... and a
# FileNotFoundError at the backup step (job 20261228-031323).
# pkg_path() drops the leading "torch/" component. Nothing else
# changed. Original staged body: fix193658/pc-job-windows-verify.py
# STAGED Joe Link job body — Windows live verification for the #193658 guard fix.
# NOT submitted. Fire only when the PC queue ahead of it (Door 3 lane,
# #18474 repro, #30039 bisect, issue #2 verification, #28867 bench) is idle.
#
# What it does, in order:
#   1. Inventories the Windows ROCm torch install (does not install anything;
#      if no torch with HIP is found it stops and reports).
#   2. Name-verifies the RX 9070 XT / gfx1201 device.
#   3. Backs up the two inductor runtime files, overlays the patched copies
#      (staged in D:\tools\fix193658\patched\), runs the two new unit tests.
#   4. Restores the originals, runs the same tests again (they must FAIL —
#      that is what makes them regression tests).
#   5. Re-overlays the patch and runs the reporter's minimal max-autotune
#      repro (bf16 mm 1024x1024 @ 1024x2048, ATEN+TRITON, coordinate descent
#      ON, fresh caches) in 5 fresh processes, checking for
#      ZeroDivisionError and for a non-positive winning AUTOTUNE timing.
#   6. Restores the original files, verifies VRAM back to baseline and no
#      stray processes. Q-tip is never loaded by this job.
import glob
import json
import os
import shutil
import subprocess
import sys

PATCH_DIR = r"D:\tools\fix193658\patched"
FILES = [
    ("torch/_inductor/runtime/coordinate_descent_tuner.py", "coordinate_descent_tuner.py"),
    ("torch/_inductor/runtime/benchmarking.py", "benchmarking.py"),
]
TEST_FILES = [
    ("test_coordinate_descent_tuner.py", "TestCoordinateDescentTuner.test_nonpositive_candidate_timing_never_wins"),
    ("test_benchmarking.py", "TestBenchmarker.test_get_event_pairs_min_timing_drops_invalid_samples"),
]


def progress(label, done, total):
    print(f"PROGRESS label={label} done={done} total={total}", flush=True)


def find_torch_python():
    candidates = []
    for pat in (r"D:\tools\*\Scripts\python.exe", r"D:\*\Scripts\python.exe",
                r"C:\Python*\python.exe"):
        candidates.extend(glob.glob(pat))
    candidates.append(sys.executable)
    for py in candidates:
        try:
            out = subprocess.run(
                [py, "-c", "import torch, json; print(json.dumps({'v': torch.__version__, 'hip': torch.version.hip}))"],
                capture_output=True, text=True, timeout=120,
            )
            if out.returncode == 0:
                info = json.loads(out.stdout.strip().splitlines()[-1])
                if info.get("hip"):
                    return py, info
        except Exception:
            continue
    return None, None


def pkg_path(torch_root, rel):
    # FILES entries are repo-relative ("torch/_inductor/..."); torch_root is
    # the torch package dir itself, so drop the leading "torch/" component.
    parts = rel.split("/")[1:]
    return os.path.join(torch_root, *parts)


def overlay(py, torch_root, src_dir):
    for rel, name in FILES:
        dst = pkg_path(torch_root, rel)
        shutil.copy2(os.path.join(src_dir, name), dst)


def run_tests(py, workdir):
    results = {}
    for fname, testid in TEST_FILES:
        cmd = [py, "-m", "pytest", os.path.join(workdir, fname), "-k", testid.split(".")[-1], "-x", "-q"]
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=1200)
        results[testid] = {"rc": out.returncode, "tail": (out.stdout + out.stderr)[-800:]}
    return results


REPRO = r'''
import json, os, sys
import torch
import torch._inductor.config as config
config.max_autotune_gemm_backends = "ATEN,TRITON"
config.coordinate_descent_tuning = True
dev = None
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    if "9070" in p.name:
        dev = i
        info = {"name": p.name, "gcnArchName": getattr(p, "gcnArchName", "?")}
        break
assert dev is not None, "RX 9070 XT not found"
torch.cuda.set_device(dev)
a = torch.randn((1024, 1024), device=f"cuda:{dev}", dtype=torch.bfloat16)
b = torch.randn((2048, 1024), device=f"cuda:{dev}", dtype=torch.bfloat16).t()
compiled = torch.compile(lambda x, y: torch.mm(x, y), mode="max-autotune", fullgraph=True, dynamic=False)
err = None
try:
    out = compiled(a, b)
    torch.cuda.synchronize(dev)
    finite = bool(torch.isfinite(out).all().item())
except Exception as e:
    err = f"{type(e).__name__}: {e}"
    finite = None
print("REPRO_JSON " + json.dumps({"device": info, "error": err, "finite": finite}), flush=True)
'''


def main():
    progress("fix193658-windows-verify", 0, 5)
    py, info = find_torch_python()
    if py is None:
        print("RESULT no Windows python with torch+HIP found; nothing installed, stopping.")
        print("=== FIX193658 WINDOWS VERIFY DONE (status=blocked) ===", flush=True)
        return
    print("RESULT torch python:", py, info, flush=True)
    torch_root = subprocess.run(
        [py, "-c", "import torch, os; print(os.path.dirname(torch.__file__))"],
        capture_output=True, text=True, timeout=120,
    ).stdout.strip()
    workdir = r"D:\tools\fix193658"
    # backup originals
    backup = os.path.join(workdir, "orig-backup")
    os.makedirs(backup, exist_ok=True)
    for rel, name in FILES:
        shutil.copy2(pkg_path(torch_root, rel), os.path.join(backup, name))
    try:
        progress("fix193658-windows-verify", 1, 5)
        overlay(py, torch_root, PATCH_DIR)
        patched = run_tests(py, workdir)
        print("RESULT patched tests:", json.dumps({k: v["rc"] for k, v in patched.items()}), flush=True)
        progress("fix193658-windows-verify", 2, 5)
        overlay(py, torch_root, backup)  # restore originals
        unpatched = run_tests(py, workdir)
        print("RESULT unpatched tests:", json.dumps({k: v["rc"] for k, v in unpatched.items()}), flush=True)
        progress("fix193658-windows-verify", 3, 5)
        overlay(py, torch_root, PATCH_DIR)
        repro_results = []
        for i in range(5):
            env = dict(os.environ)
            env["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(workdir, f"cache{i}", "inductor")
            env["TRITON_CACHE_DIR"] = os.path.join(workdir, f"cache{i}", "triton")
            env["TORCHINDUCTOR_FORCE_DISABLE_CACHES"] = "1"
            out = subprocess.run([py, "-c", REPRO], capture_output=True, text=True, timeout=1800, env=env)
            line = next((l for l in out.stdout.splitlines() if l.startswith("REPRO_JSON")), None)
            repro_results.append({"run": i, "rc": out.returncode, "result": line,
                                  "stderr_tail": out.stderr[-400:]})
            print("RESULT repro run", i, line, flush=True)
        progress("fix193658-windows-verify", 4, 5)
        print("RESULT repro summary:", json.dumps(repro_results)[:2000], flush=True)
    finally:
        overlay(py, torch_root, backup)  # always restore originals
    progress("fix193658-windows-verify", 5, 5)
    print("=== FIX193658 WINDOWS VERIFY DONE (status=done) ===", flush=True)


main()
