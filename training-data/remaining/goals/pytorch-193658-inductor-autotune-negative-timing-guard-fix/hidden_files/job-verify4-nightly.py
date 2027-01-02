# Joe Link job body: fix193658-nightly-verify4 (Dec 28)
# Follow-up to verify3, whose gate 2 PASSED (9070 XT isolated via
# HIP_VISIBLE_DEVICES=1: bf16 matmul finite, no crash) but whose repo
# tests could not collect: the Dec-2026-main test files and the patched
# runtime files import symbols absent from the 2.15.0 wheel
# (_triton_benchmarking_context, triton_compile_iq_collect_enabled) -
# and verify3's job then died when the unpatched harness hung >600s.
# This job, all against the venv's STOCK (unpatched) 2.15.0 code:
#   1. hash-check the two runtime files are the venv originals again
#      (verify3's finally-restore ran during its crash unwind).
#   2. scenario-isolated harness: each #193658 scenario in its OWN
#      subprocess with a 180s timeout, so one hang cannot kill the run.
#      (Benchmarking cases on Windows+HIP are expected to return the
#      filtered values even unpatched - PR #209863's platform-gated
#      filter is active on this platform; the TUNER scenarios are the
#      discriminating ones for #193658.)
#   3. the reporter's GPU max-autotune repro x5 fresh processes, stock
#      code, 9070 isolated, fresh caches, scanning for ZeroDivisionError.
# No overlay is attempted in this job (main-era files cannot import on
# the 2.15 wheel). Q-tip never loaded.
import hashlib
import json
import os
import subprocess

VPY = r"D:\tools\fix193658-nightly-venv\Scripts\python.exe"
WORKDIR = r"D:\tools\fix193658"
EXPECTED_ORIG = {
    "coordinate_descent_tuner.py": "c45b43946fb15fa233e01f08031dafe1329df511df65f054733632dec25aed8d",
    "benchmarking.py": "7a915c6cf5afe55111acfa7fd9321546846dd7fbd16f993df714b4f22c47d962",
}

SCENARIO = r'''
import json, sys
from types import SimpleNamespace

def make_config(xblock):
    return SimpleNamespace(kwargs={"XBLOCK": xblock}, num_warps=4, num_stages=1)

name = sys.argv[1]
baseline = make_config(16)
result = {"scenario": name}
try:
    if name.startswith("tuner"):
        from torch._inductor.runtime.coordinate_descent_tuner import CoordescTuner
        if "zero" in name:
            func = lambda c: 1.0 if c.kwargs["XBLOCK"] == 16 else 0.0
        elif "negative" in name:
            func = lambda c: 1.0 if c.kwargs["XBLOCK"] == 16 else -0.5
        else:
            func = lambda c: {16: 2.0, 32: 1.0}.get(c.kwargs["XBLOCK"], 3.0)
        meta = {"coordinate_descent_check_all_directions": True} if name.endswith("alldir") else {}
        tuner = CoordescTuner(size_hints={"x": 2**20}, inductor_meta=meta)
        best = tuner.autotune(func, baseline)
        result["best_xblock"] = best.kwargs["XBLOCK"]
        result["outcome"] = "returned"
    else:
        from torch._inductor.runtime.benchmarking import InductorBenchmarker
        class FakeEvent:
            def __init__(self, t):
                self._timing = t
            def elapsed_time(self, _o):
                return self._timing
        cases = {"bench-mixed-neg": [-1.0, 0.5, 0.25], "bench-mixed-zero": [0.0, 0.5, 0.25],
                 "bench-all-zero": [0.0, 0.0], "bench-all-neg": [-2.0, -1.0]}
        timings = cases[name]
        got = InductorBenchmarker().get_event_pairs_min_timing([(FakeEvent(t), FakeEvent(0.0)) for t in timings])
        result["got"] = got
        result["outcome"] = "returned"
except Exception as e:
    result["outcome"] = "raised"
    result["error"] = f"{type(e).__name__}: {e}"
print("SCEN_JSON " + json.dumps(result), flush=True)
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


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run(cmd, timeout=600, env=None):
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
        return out.returncode, (out.stdout or "") + (out.stderr or "")
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"


def main():
    print("PROGRESS label=fix193658-nightly-verify4 done=0 total=4 value=hashcheck", flush=True)
    rc, out = run([VPY, "-c", "import torch, os; print(os.path.dirname(torch.__file__))"], timeout=300)
    torch_root = out.strip().splitlines()[-1]
    rel = {"coordinate_descent_tuner.py": "_inductor/runtime/coordinate_descent_tuner.py",
           "benchmarking.py": "_inductor/runtime/benchmarking.py"}
    hashes = {name: sha256(os.path.join(torch_root, *rel[name].split("/"))) for name in rel}
    match = {name: hashes[name] == EXPECTED_ORIG[name] for name in rel}
    print("RESULT runtime-file hashes:", json.dumps(hashes), flush=True)
    print("RESULT files-are-venv-originals:", json.dumps(match), flush=True)

    scen_path = os.path.join(WORKDIR, "scenario_runner.py")
    with open(scen_path, "w", encoding="utf-8") as f:
        f.write(SCENARIO)
    print("PROGRESS label=fix193658-nightly-verify4 done=1 total=4 value=scenarios", flush=True)
    scenarios = ["tuner-zero", "tuner-zero-alldir", "tuner-negative", "tuner-negative-alldir",
                 "tuner-positive", "bench-mixed-neg", "bench-mixed-zero", "bench-all-zero",
                 "bench-all-neg"]
    for s in scenarios:
        rc, out = run([VPY, scen_path, s], timeout=180)
        line = next((l for l in out.splitlines() if l.startswith("SCEN_JSON")), None)
        print(f"RESULT scenario {s} rc={rc} {line if line else 'tail: ' + out[-200:]}", flush=True)

    print("PROGRESS label=fix193658-nightly-verify4 done=2 total=4 value=repro", flush=True)
    repro = []
    for i in range(5):
        env = dict(os.environ)
        env["HIP_VISIBLE_DEVICES"] = "1"
        env["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(WORKDIR, f"stock-cache{i}", "inductor")
        env["TRITON_CACHE_DIR"] = os.path.join(WORKDIR, f"stock-cache{i}", "triton")
        env["TORCHINDUCTOR_FORCE_DISABLE_CACHES"] = "1"
        rc, out = run([VPY, "-c", REPRO], timeout=900, env=env)
        line = next((l for l in out.splitlines() if l.startswith("REPRO_JSON")), None)
        repro.append({"run": i, "rc": rc, "result": line,
                      "zde": "ZeroDivisionError" in out, "tail": out[-260:]})
        print("RESULT repro run", i, "rc", rc, line, flush=True)
    print("RESULT repro summary:", json.dumps(repro)[:1800], flush=True)
    print("PROGRESS label=fix193658-nightly-verify4 done=3 total=4 value=finalcheck", flush=True)
    hashes2 = {name: sha256(os.path.join(torch_root, *rel[name].split("/"))) for name in rel}
    print("RESULT final hashes unchanged:", json.dumps(hashes2 == hashes), flush=True)
    print("PROGRESS label=fix193658-nightly-verify4 done=4 total=4 value=done", flush=True)
    print("=== FIX193658 NIGHTLY VERIFY4 DONE (status=done) ===", flush=True)


main()
