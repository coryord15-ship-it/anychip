# Diagnostic for fix193658 verify v2: WHY did the repo tests fail on the PC?
# 1. Confirm originals were restored (installed files vs orig-backup hashes).
# 2. Overlay patch, run each new test with FULL pytest output printed.
# 3. Restore; run one pre-existing test from the benchmarking file as a
#    control (does the repo test file run at all on this build?).
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys

PATCH_DIR = r"D:\tools\fix193658\patched"
BACKUP = r"D:\tools\fix193658\orig-backup"
WORKDIR = r"D:\tools\fix193658"
FILES = [
    ("_inductor/runtime/coordinate_descent_tuner.py", "coordinate_descent_tuner.py"),
    ("_inductor/runtime/benchmarking.py", "benchmarking.py"),
]


def sha(p):
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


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
                capture_output=True, text=True, timeout=120)
            if out.returncode == 0:
                info = json.loads(out.stdout.strip().splitlines()[-1])
                if info.get("hip"):
                    return py, info
        except Exception:
            continue
    return None, None


def main():
    py, info = find_torch_python()
    print("RESULT torch python:", py, info, flush=True)
    torch_root = subprocess.run(
        [py, "-c", "import torch, os; print(os.path.dirname(torch.__file__))"],
        capture_output=True, text=True, timeout=120).stdout.strip()

    def installed(rel):
        return os.path.join(torch_root, *rel.split("/"))

    # 1. restore check
    for rel, name in FILES:
        cur = sha(installed(rel))
        bak = sha(os.path.join(BACKUP, name))
        pat = sha(os.path.join(PATCH_DIR, name))
        state = "ORIGINAL" if cur == bak else ("PATCHED" if cur == pat else "UNKNOWN")
        print(f"RESULT restore-check {name}: installed={cur} backup={bak} -> {state}",
              flush=True)

    def overlay(src_dir):
        for rel, name in FILES:
            shutil.copy2(os.path.join(src_dir, name), installed(rel))

    def pytest(fname, kexpr):
        cmd = [py, "-m", "pytest", os.path.join(WORKDIR, fname),
               "-k", kexpr, "-q", "--no-header", "-p", "no:cacheprovider"]
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=1200)
        return out.returncode, (out.stdout + "\n" + out.stderr)

    try:
        overlay(PATCH_DIR)
        for fname, testname in (
            ("test_benchmarking.py",
             "test_get_event_pairs_min_timing_drops_invalid_samples"),
            ("test_coordinate_descent_tuner.py",
             "test_nonpositive_candidate_timing_never_wins"),
        ):
            rc, txt = pytest(fname, testname)
            print(f"RESULT patched {fname} rc={rc}", flush=True)
            print(f"PYTEST_TAIL_BEGIN {fname}", flush=True)
            print(txt[-3500:], flush=True)
            print(f"PYTEST_TAIL_END {fname}", flush=True)
    finally:
        overlay(BACKUP)
    # 3. control: a pre-existing benchmarking test on the unpatched tree
    rc, txt = pytest("test_benchmarking.py",
                     "TestBenchmarker and not drops_invalid")
    print(f"RESULT control unpatched TestBenchmarker rc={rc}", flush=True)
    print("CONTROL_TAIL_BEGIN", flush=True)
    print(txt[-2000:], flush=True)
    print("CONTROL_TAIL_END", flush=True)
    print("=== FIX193658 DIAG DONE (status=done) ===", flush=True)


main()
