# Diagnostic 2 for fix193658: the PC's Python312 has torch but NO pytest,
# which is why every test in verify v2 returned rc=1. Build a scratch venv
# (system-site-packages, so it sees the installed torch), install pytest
# into the venv ONLY, and run the two new repo tests patched vs unpatched
# with full output. Originals restored in a finally; restore re-verified.
import hashlib
import os
import shutil
import subprocess
import sys

SYS_PY = r"~\AppData\Local\Programs\Python\Python312\python.exe"
VENV = r"D:\tools\fix193658\venv"
VENV_PY = os.path.join(VENV, "Scripts", "python.exe")
PATCH_DIR = r"D:\tools\fix193658\patched"
BACKUP = r"D:\tools\fix193658\orig-backup"
WORKDIR = r"D:\tools\fix193658"
FILES = [
    ("_inductor/runtime/coordinate_descent_tuner.py", "coordinate_descent_tuner.py"),
    ("_inductor/runtime/benchmarking.py", "benchmarking.py"),
]
TESTS = [
    ("test_benchmarking.py",
     "test_get_event_pairs_min_timing_drops_invalid_samples"),
    ("test_coordinate_descent_tuner.py",
     "test_nonpositive_candidate_timing_never_wins"),
]


def sha(p):
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


def run(cmd, timeout, **kw):
    return subprocess.run(cmd, capture_output=True, text=True,
                          timeout=timeout, **kw)


def main():
    torch_root = run([SYS_PY, "-c",
                      "import torch, os; print(os.path.dirname(torch.__file__))"],
                     120).stdout.strip()
    print("RESULT torch_root:", torch_root, flush=True)

    if not os.path.exists(VENV_PY):
        out = run([SYS_PY, "-m", "venv", "--system-site-packages", VENV], 600)
        print("RESULT venv create rc:", out.returncode,
              (out.stderr or "")[-300:], flush=True)
    out = run([VENV_PY, "-m", "pip", "install", "-q", "pytest"], 900)
    print("RESULT pip install pytest rc:", out.returncode,
          (out.stderr or "")[-300:], flush=True)
    out = run([VENV_PY, "-m", "pytest", "--version"], 120)
    print("RESULT pytest version:", (out.stdout or out.stderr).strip()[:200],
          flush=True)
    if out.returncode != 0:
        print("=== FIX193658 DIAG2 DONE (status=blocked) ===", flush=True)
        return

    def installed(rel):
        return os.path.join(torch_root, *rel.split("/"))

    def overlay(src_dir):
        for rel, name in FILES:
            shutil.copy2(os.path.join(src_dir, name), installed(rel))

    def pytest(fname, kexpr):
        cmd = [VENV_PY, "-m", "pytest", os.path.join(WORKDIR, fname),
               "-k", kexpr, "-q", "--no-header", "-p", "no:cacheprovider"]
        out = run(cmd, 1200)
        return out.returncode, (out.stdout + "\n" + out.stderr)

    try:
        overlay(PATCH_DIR)
        for fname, testname in TESTS:
            rc, txt = pytest(fname, testname)
            print(f"RESULT patched {fname}::{testname} rc={rc}", flush=True)
            print(f"TAIL_BEGIN patched {fname}", flush=True)
            print(txt[-2500:], flush=True)
            print(f"TAIL_END patched {fname}", flush=True)
        overlay(BACKUP)
        for fname, testname in TESTS:
            rc, txt = pytest(fname, testname)
            print(f"RESULT unpatched {fname}::{testname} rc={rc}", flush=True)
            print(f"TAIL_BEGIN unpatched {fname}", flush=True)
            print(txt[-2500:], flush=True)
            print(f"TAIL_END unpatched {fname}", flush=True)
        rc, txt = pytest("test_benchmarking.py",
                         "TestBenchmarker and not drops_invalid")
        print(f"RESULT control unpatched TestBenchmarker rc={rc}", flush=True)
        print("TAIL_BEGIN control", flush=True)
        print(txt[-1500:], flush=True)
        print("TAIL_END control", flush=True)
    finally:
        overlay(BACKUP)
    for rel, name in FILES:
        ok = sha(installed(rel)) == sha(os.path.join(BACKUP, name))
        print(f"RESULT final-restore {name}: {'ORIGINAL' if ok else 'MISMATCH'}",
              flush=True)
    print("=== FIX193658 DIAG2 DONE (status=done) ===", flush=True)


main()
