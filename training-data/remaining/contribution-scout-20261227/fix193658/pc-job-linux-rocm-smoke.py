# STAGED job body — Linux ROCm regression smoke for the #193658 guard fix.
# NOT submitted. Runs on Cory's Linux box agent (<tailscale-ip>:8801) only
# when its queue is idle. Purpose: the autotune code touched by the patch is
# shared across platforms; this shows a Linux ROCm torch.compile max-autotune
# run on the RX 9070 XT (Linux ROCm GPU0, gfx1201 — name-verify, never
# assume) behaves the same with the patch overlaid: sane positive timings,
# correct output, no crash. Restores the original files afterwards.
import json
import os
import shutil
import subprocess
import sys

PATCH_DIR = os.path.expanduser("~/fix193658/patched")
FILES = [
    ("torch/_inductor/runtime/coordinate_descent_tuner.py", "coordinate_descent_tuner.py"),
    ("torch/_inductor/runtime/benchmarking.py", "benchmarking.py"),
]

SMOKE = r'''
import json
import torch
assert torch.version.hip, "not a ROCm build"
props = torch.cuda.get_device_properties(0)
info = {"name": props.name, "gcnArchName": getattr(props, "gcnArchName", "?")}
assert "9070" in props.name, f"unexpected device: {props.name}"
import torch._inductor.config as config
config.max_autotune_gemm_backends = "ATEN,TRITON"
config.coordinate_descent_tuning = True
a = torch.randn((1024, 1024), device="cuda:0", dtype=torch.bfloat16)
b = torch.randn((2048, 1024), device="cuda:0", dtype=torch.bfloat16).t()
compiled = torch.compile(lambda x, y: torch.mm(x, y), mode="max-autotune", fullgraph=True, dynamic=False)
out = compiled(a, b)
torch.cuda.synchronize()
ref = torch.mm(a, b)
print("SMOKE_JSON " + json.dumps({
    "device": info,
    "max_abs_diff": (out.float() - ref.float()).abs().max().item(),
    "finite": bool(torch.isfinite(out).all().item()),
}), flush=True)
'''


def main():
    print("PROGRESS label=fix193658-linux-smoke done=0 total=3", flush=True)
    py = sys.executable
    torch_root = subprocess.run(
        [py, "-c", "import torch, os; print(os.path.dirname(torch.__file__))"],
        capture_output=True, text=True, timeout=120,
    ).stdout.strip()
    if not torch_root:
        print("RESULT no torch importable from the job interpreter; stopping.")
        print("=== FIX193658 LINUX SMOKE DONE (status=blocked) ===", flush=True)
        return
    backup = os.path.expanduser("~/fix193658/orig-backup")
    os.makedirs(backup, exist_ok=True)
    for rel, name in FILES:
        shutil.copy2(os.path.join(torch_root, *rel.split("/")), os.path.join(backup, name))
    try:
        for rel, name in FILES:
            shutil.copy2(os.path.join(PATCH_DIR, name), os.path.join(torch_root, *rel.split("/")))
        print("PROGRESS label=fix193658-linux-smoke done=1 total=3", flush=True)
        env = dict(os.environ)
        env["TORCHINDUCTOR_FORCE_DISABLE_CACHES"] = "1"
        out = subprocess.run([py, "-c", SMOKE], capture_output=True, text=True, timeout=1800, env=env)
        line = next((l for l in out.stdout.splitlines() if l.startswith("SMOKE_JSON")), None)
        print("RESULT smoke:", line, flush=True)
        print("RESULT stderr tail:", out.stderr[-500:], flush=True)
        print("PROGRESS label=fix193658-linux-smoke done=2 total=3", flush=True)
    finally:
        for rel, name in FILES:
            shutil.copy2(os.path.join(backup, name), os.path.join(torch_root, *rel.split("/")))
    print("PROGRESS label=fix193658-linux-smoke done=3 total=3", flush=True)
    print("=== FIX193658 LINUX SMOKE DONE (status=done) ===", flush=True)


main()
