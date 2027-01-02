# Joe Link job body: fix193658-nightly-verify2 (Dec 28, Cory's upgrade order)
# V2 vs V1: GPU subprocesses run with HIP_VISIBLE_DEVICES=1 (only the
# 9070 XT visible - multi-GPU enumeration on this 3-GPU box made kernel
# launches flaky: sporadic hipErrorOutOfMemory on tiny ops despite
# 15.77 GB free), and gate 2 tries up to 5 fresh processes, passing if
# at least one completes fully; the attempt distribution is reported.
# Gates 2+3 for the #193658 guard fix, run ONLY against the isolated
# nightly venv built by fix193658-nightly-install:
#   D:\tools\fix193658-nightly-venv\Scripts\python.exe
# Gate 2: fresh-process device probe - torch.cuda.device_count(), name-
#   assert the RX 9070 XT / gfx1201, trivial bf16 matmul on the card.
#   If device init access-violates here too, the job stops after gate 2.
# Gate 3 (only if gate 2 passes), all inside the venv's own torch tree:
#   - snapshot the venv's two original inductor runtime files (hash them)
#   - control: one PRE-EXISTING repo test, no overlay (must pass/collect)
#   - overlay patched files -> new repo tests + standalone harness (pass)
#   - restore originals   -> new repo tests + harness (must FAIL with the
#     #193658 signatures: benchmarking min returns -1.0; tuner scenarios
#     raise ZeroDivisionError / crown the bogus config)
#   - re-overlay patch -> reporter's GPU max-autotune repro x5 fresh
#     processes (bf16 mm 1024x1024 @ 1024x2048, ATEN+TRITON, coordinate
#     descent ON, fresh caches), checking REPRO_JSON + error strings
#   - restore originals, verify hashes, done. Q-tip never loaded.
import hashlib
import json
import os
import shutil
import subprocess
import sys

VPY = r"D:\tools\fix193658-nightly-venv\Scripts\python.exe"
WORKDIR = r"D:\tools\fix193658"
PATCH_DIR = os.path.join(WORKDIR, "patched")
FILES = [
    ("_inductor/runtime/coordinate_descent_tuner.py", "coordinate_descent_tuner.py"),
    ("_inductor/runtime/benchmarking.py", "benchmarking.py"),
]
NEW_TESTS = [
    ("test_coordinate_descent_tuner.py", "test_nonpositive_candidate_timing_never_wins"),
    ("test_benchmarking.py", "test_get_event_pairs_min_timing_drops_invalid_samples"),
]
CONTROL_TEST = ("test_benchmarking.py", "test_benchmark_warmup_and_rep_defaults")

HARNESS = r'''
import sys
from types import SimpleNamespace


def make_config(xblock):
    return SimpleNamespace(kwargs={"XBLOCK": xblock}, num_warps=4, num_stages=1)


def main():
    failures = []
    from torch._inductor.runtime.coordinate_descent_tuner import CoordescTuner
    baseline = make_config(16)

    def zero_func(config):
        return 1.0 if config.kwargs["XBLOCK"] == 16 else 0.0

    def negative_func(config):
        return 1.0 if config.kwargs["XBLOCK"] == 16 else -0.5

    for name, func in (("zero", zero_func), ("negative", negative_func)):
        for meta in ({}, {"coordinate_descent_check_all_directions": True}):
            tuner = CoordescTuner(size_hints={"x": 2**20}, inductor_meta=meta)
            try:
                best = tuner.autotune(func, baseline)
                ok = best.kwargs["XBLOCK"] == 16
                detail = f"best XBLOCK={best.kwargs['XBLOCK']}"
            except Exception as e:
                ok = False
                detail = f"raised {type(e).__name__}: {e}"
            print(f"tuner {name} meta={bool(meta)}: {'PASS' if ok else 'FAIL'} ({detail})")
            if not ok:
                failures.append(f"tuner-{name}-{bool(meta)}")

    def positive_func(config):
        return {16: 2.0, 32: 1.0}.get(config.kwargs["XBLOCK"], 3.0)

    tuner = CoordescTuner(size_hints={"x": 2**20})
    try:
        best = tuner.autotune(positive_func, baseline)
        ok = best.kwargs["XBLOCK"] == 32
        detail = f"best XBLOCK={best.kwargs['XBLOCK']}"
    except Exception as e:
        ok = False
        detail = f"raised {type(e).__name__}: {e}"
    print(f"tuner positive-control: {'PASS' if ok else 'FAIL'} ({detail})")
    if not ok:
        failures.append("tuner-positive-control")

    from torch._inductor.runtime.benchmarking import InductorBenchmarker

    class FakeEvent:
        def __init__(self, timing):
            self._timing = timing

        def elapsed_time(self, _other):
            return self._timing

    def pairs(timings):
        return [(FakeEvent(t), FakeEvent(0.0)) for t in timings]

    benchmarker = InductorBenchmarker()
    cases = [
        ([-1.0, 0.5, 0.25], 0.25),
        ([0.0, 0.5, 0.25], 0.25),
        ([0.0, 0.0], 0.0),
        ([-2.0, -1.0], float("inf")),
    ]
    for timings, expected in cases:
        got = benchmarker.get_event_pairs_min_timing(pairs(timings))
        ok = got == expected
        print(f"benchmarking {timings}: {'PASS' if ok else 'FAIL'} (got {got}, want {expected})")
        if not ok:
            failures.append(f"bench-{timings}")
    print("RESULT:", "ALL PASS" if not failures else f"FAILURES: {failures}")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
'''

DEVICE_PROBE = r'''
import json
import torch
info = {"torch": torch.__version__, "hip": torch.version.hip}
info["device_count"] = torch.cuda.device_count()
dev = None
for i in range(info["device_count"]):
    p = torch.cuda.get_device_properties(i)
    if "9070" in p.name:
        dev = i
        info["device"] = {"index": i, "name": p.name,
                          "gcnArchName": getattr(p, "gcnArchName", "?")}
        break
assert dev is not None, "RX 9070 XT not found among devices"
torch.cuda.set_device(dev)
a = torch.randn((1024, 1024), device=f"cuda:{dev}", dtype=torch.bfloat16)
b = torch.randn((1024, 1024), device=f"cuda:{dev}", dtype=torch.bfloat16)
c = a @ b
torch.cuda.synchronize(dev)
info["matmul_finite"] = bool(torch.isfinite(c.float()).all().item())
free, total = torch.cuda.mem_get_info(dev)
info["vram_free_gb"] = round(free / 2**30, 2)
info["vram_total_gb"] = round(total / 2**30, 2)
print("DEVICE_JSON " + json.dumps(info), flush=True)
'''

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


def progress(label, done, total):
    print(f"PROGRESS label={label} done={done} total={total}", flush=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run(cmd, timeout=1200, env=None):
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
    return out.returncode, (out.stdout or "") + (out.stderr or "")


def run_pytest(testfile, kexpr, timeout=1200):
    cmd = [VPY, "-m", "pytest", os.path.join(WORKDIR, testfile),
           "-k", kexpr, "-x", "-q", "-p", "no:cacheprovider"]
    rc, out = run(cmd, timeout=timeout)
    return rc, out[-1200:]


def main():
    progress("fix193658-nightly-verify", 0, 6)
    if not os.path.exists(VPY):
        print("RESULT venv python missing:", VPY, flush=True)
        print("=== FIX193658 NIGHTLY VERIFY DONE (status=blocked) ===", flush=True)
        return
    # ---- Gate 1 (recheck): import + versions, fresh process
    rc, out = run([VPY, "-c",
                   "import torch, json; print('TORCH_JSON ' + json.dumps({'v': torch.__version__, 'hip': torch.version.hip}))"],
                  timeout=300)
    line = next((l for l in out.splitlines() if l.startswith("TORCH_JSON")), None)
    print("RESULT gate1 import rc", rc, line, flush=True)
    if rc != 0 or line is None:
        print("RESULT gate1 FAILED; tail:", out[-600:], flush=True)
        print("=== FIX193658 NIGHTLY VERIFY DONE (status=blocked) ===", flush=True)
        return
    # ---- Gate 2: device probe, fresh processes, 9070 isolated
    progress("fix193658-nightly-verify", 1, 6)
    iso_env = dict(os.environ)
    iso_env["HIP_VISIBLE_DEVICES"] = "1"
    gate2_pass = None
    attempts = []
    for attempt in range(5):
        rc, out = run([VPY, "-c", DEVICE_PROBE], timeout=600, env=iso_env)
        line = next((l for l in out.splitlines() if l.startswith("DEVICE_JSON")), None)
        err = None
        if line is None:
            tails = [l for l in out.splitlines() if "Error" in l or "error" in l]
            err = tails[-1][:160] if tails else out.strip()[-160:]
        attempts.append({"attempt": attempt, "rc": rc, "json": line, "err": err})
        print(f"RESULT gate2 attempt {attempt} rc={rc} json={line} err={err}", flush=True)
        if rc == 0 and line is not None:
            gate2_pass = line
            break
    print("RESULT gate2 attempts:", json.dumps(attempts)[:1200], flush=True)
    if gate2_pass is None:
        print("=== FIX193658 NIGHTLY VERIFY DONE (status=gate2-failed) ===", flush=True)
        return
    # ---- Gate 3 setup: locate venv torch, snapshot originals
    progress("fix193658-nightly-verify", 2, 6)
    rc, out = run([VPY, "-c", "import torch, os; print(os.path.dirname(torch.__file__))"],
                  timeout=300)
    torch_root = out.strip().splitlines()[-1]
    print("RESULT torch_root:", torch_root, flush=True)
    backup = os.path.join(WORKDIR, "nightly-orig-backup")
    os.makedirs(backup, exist_ok=True)
    orig_hash = {}
    for rel, name in FILES:
        src = os.path.join(torch_root, *rel.split("/"))
        shutil.copy2(src, os.path.join(backup, name))
        orig_hash[name] = sha256(src)
    print("RESULT venv original hashes:", json.dumps(orig_hash), flush=True)
    harness_path = os.path.join(WORKDIR, "verify_harness.py")
    with open(harness_path, "w", encoding="utf-8") as f:
        f.write(HARNESS)

    def overlay(src_dir):
        for rel, name in FILES:
            shutil.copy2(os.path.join(src_dir, name),
                         os.path.join(torch_root, *rel.split("/")))

    def pytest_suite(tag):
        res = {}
        for fname, testname in NEW_TESTS:
            rc, tail = run_pytest(fname, testname)
            res[testname] = {"rc": rc, "tail": tail}
            print(f"RESULT {tag} repo-test {testname} rc={rc}", flush=True)
            print(f"TAIL {tag} {testname}:", tail[-500:], flush=True)
        return res

    def harness(tag):
        rc, out = run([VPY, harness_path], timeout=600)
        keep = [l for l in out.splitlines()
                if l.startswith(("tuner ", "benchmarking ", "RESULT:"))]
        print(f"RESULT {tag} harness rc={rc}", flush=True)
        for l in keep:
            print(f"HARNESS {tag}:", l, flush=True)
        return rc, keep

    try:
        # control, no overlay
        rc, tail = run_pytest(*CONTROL_TEST)
        print(f"RESULT control (stock venv, pre-existing test) rc={rc}", flush=True)
        print("TAIL control:", tail[-500:], flush=True)
        progress("fix193658-nightly-verify", 3, 6)
        # patched
        overlay(PATCH_DIR)
        patched_tests = pytest_suite("patched")
        patched_harness_rc, _ = harness("patched")
        progress("fix193658-nightly-verify", 4, 6)
        # unpatched
        overlay(backup)
        unpatched_tests = pytest_suite("unpatched")
        unpatched_harness_rc, _ = harness("unpatched")
        progress("fix193658-nightly-verify", 5, 6)
        # repro with patch overlaid
        overlay(PATCH_DIR)
        repro = []
        for i in range(5):
            env = dict(os.environ)
            env["HIP_VISIBLE_DEVICES"] = "1"
            env["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(WORKDIR, f"nightly-cache{i}", "inductor")
            env["TRITON_CACHE_DIR"] = os.path.join(WORKDIR, f"nightly-cache{i}", "triton")
            env["TORCHINDUCTOR_FORCE_DISABLE_CACHES"] = "1"
            rc, out = run([VPY, "-c", REPRO], timeout=900, env=env)
            line = next((l for l in out.splitlines() if l.startswith("REPRO_JSON")), None)
            repro.append({"run": i, "rc": rc, "result": line,
                          "zde": "ZeroDivisionError" in out,
                          "tail": out[-300:]})
            print("RESULT repro run", i, "rc", rc, line, flush=True)
        print("RESULT repro summary:", json.dumps(repro)[:1500], flush=True)
    finally:
        overlay(backup)  # always restore the venv's own originals
    restored = {name: (sha256(os.path.join(torch_root, *rel.split("/"))) == orig_hash[name])
                for rel, name in FILES}
    print("RESULT restored-original hashes match:", json.dumps(restored), flush=True)
    progress("fix193658-nightly-verify", 6, 6)
    print("=== FIX193658 NIGHTLY VERIFY DONE (status=done) ===", flush=True)


main()
