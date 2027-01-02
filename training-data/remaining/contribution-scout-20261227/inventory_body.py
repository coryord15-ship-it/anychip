# Joe Link job: inventory Windows PC for a torch+ROCm python usable for the
# rocm-libraries #18474 repro. Read-only. Prints JSON lines.
import glob, json, os, subprocess, sys

def run(cmd, timeout=40):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout or "")[-2000:], (r.stderr or "")[-500:]
    except Exception as e:
        return -1, "", repr(e)

cands = set()
for pat in (r"C:\Python*\python.exe", r"C:\Program Files\Python*\python.exe"):
    cands.update(glob.glob(pat))
# venv / tool pythons in the places Cory's work lives (bounded depth)
for root in (r"D:\tools", r"D:\strata-test-20261220", r"D:\Joe", r"C:\Users"):
    for dirpath, dirnames, filenames in os.walk(root):
        if dirpath.count(os.sep) - root.count(os.sep) > 4:
            dirnames[:] = []
            continue
        dirnames[:] = [d for d in dirnames if d not in ("node_modules", ".git")]
        if "python.exe" in filenames:
            cands.add(os.path.join(dirpath, "python.exe"))
print(json.dumps({"kind": "candidates", "n": len(cands)}), flush=True)

probe = ("import torch,sys;"
         "print('TORCH', torch.__version__, 'HIP', torch.version.hip);"
         "print('DEVICES', [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])")
found = []
for py in sorted(cands):
    rc, out, err = run([py, "-c", probe], timeout=60)
    if "TORCH" in out:
        info = {"python": py, "out": out.strip().splitlines()}
        found.append(info)
        print(json.dumps({"kind": "torch_found", **info}), flush=True)
print(json.dumps({"kind": "summary", "torch_envs": found}), flush=True)

# ROCm SDK locations seen before on this box
for p in (r"D:\strata-test-20261220\.rocm-win", r"C:\Program Files\AMD\ROCm"):
    print(json.dumps({"kind": "sdk_path", "path": p, "exists": os.path.exists(p)}), flush=True)
print("PROGRESS label=repro18474-inventory done=1 total=1 value=done", flush=True)
