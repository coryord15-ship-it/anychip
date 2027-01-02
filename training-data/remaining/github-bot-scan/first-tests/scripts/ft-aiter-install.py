# Job: aiter install for gfx1201 coverage test (test 2, part 1)
# Run ONLY when the FP8-2000 campaign is finished (Cory's priority order).
# CPU-side work: venv + torch + aiter source install (JIT mode, no kernel prebuild).
import subprocess, os, sys, threading, time

HOME = os.path.expanduser("~")
VENV = os.path.join(HOME, "aiter-test-venv")
SRC = os.path.join(HOME, "aiter-src")

def run_hb(cmd, timeout=3600, env=None, cwd=None):
    """Run a long command, printing a heartbeat every 60 s."""
    e = dict(os.environ); e.update(env or {})
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, env=e, cwd=cwd)
    t0 = time.time()
    def hb():
        while p.poll() is None:
            time.sleep(60)
            print(f"  ...heartbeat {int(time.time()-t0)}s :: {cmd[:80]}", flush=True)
    threading.Thread(target=hb, daemon=True).start()
    out, _ = p.communicate(timeout=timeout)
    print(out[-3000:], flush=True)
    return p.returncode

print("== venv ==", flush=True)
rc = run_hb(f"python3 -m venv {VENV} && {VENV}/bin/pip install -U pip -q", 600)
print("venv rc", rc, flush=True)

print("== torch 2.11.0 rocm7.2 (matches system ROCm 7.2.4; pip cache may serve it) ==", flush=True)
rc = run_hb(f"{VENV}/bin/pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/rocm7.2", 3600)
print("torch rc", rc, flush=True)
rc = run_hb(f"{VENV}/bin/python -c \"import torch; print(torch.__version__, torch.version.hip, torch.cuda.get_device_name(0))\"", 300)
print("torch check rc", rc, flush=True)

print("== clone aiter ==", flush=True)
if not os.path.isdir(SRC):
    rc = run_hb(f"git clone --depth 1 https://github.com/ROCm/aiter {SRC}", 1200)
    print("clone rc", rc, flush=True)
print(run_hb(f"cd {SRC} && git log --oneline -3 && git rev-parse HEAD", 120), flush=True)

print("== arch support evidence (for issue #3294) ==", flush=True)
print(run_hb(f"grep -rn 'gfx1201' {SRC}/aiter --include='*.py' | head -20; "
             f"grep -rn 'gfx1201' {SRC}/setup.py {SRC}/aiter/utility/*.py 2>/dev/null | head -20; "
             f"grep -rn 'SUPPORTED_ARCH\\|supported_arch\\|GFX_LIST\\|GPU_ARCHS' {SRC}/setup.py | head -10", 120), flush=True)

print("== install aiter (JIT, no prebuild) ==", flush=True)
rc = run_hb(f"{VENV}/bin/pip install -e . ", 3600,
            env={"GPU_ARCHS": "gfx1201", "PREBUILD_KERNELS": "0", "MAX_JOBS": "8"},
            cwd=SRC)
print("aiter install rc", rc, flush=True)
rc = run_hb(f"{VENV}/bin/python -c \"import aiter; print('aiter ok', aiter.__file__)\"", 600)
print("import rc", rc, flush=True)
print("FTAITER_INSTALL_DONE", flush=True)
