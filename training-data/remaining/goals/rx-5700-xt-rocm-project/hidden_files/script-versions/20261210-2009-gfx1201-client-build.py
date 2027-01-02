#!/usr/bin/env python3
"""gfx1201 tuning smoke, prep: build the Tensile benchmark client.
Fix 2 cleared the msgpack crash; Tensile then died with:
  FileNotFoundError: Tensile client executable not found at
  '.../tune-smoke/build/client/tensile-client' ... To build, run:
  `invoke build-client`.
This job: search for an existing client binary first; if none, install
`invoke` into pylibs and run the build from the Tensile tree; report the
resulting binary path. CPU compile work, time-boxed.
"""
import subprocess, os

WORK = "~/joe-link/gap-probe"
PYLIBS = "~/joe-link/gap-probe/pylibs"
TDIR = "~/src/rocm-libraries/shared/tensile"

def run(cmd, timeout=300, cwd=WORK, env_extra=None):
    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, cwd=cwd, env=env)
        return r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return -99, f"HANG after {timeout}s"

print("=== search for existing client ===", flush=True)
rc, out = run("find /opt/rocm ~/src -name 'tensile-client' -type f 2>/dev/null | head; ls ~/src/rocm-libraries/shared/tensile | head -20; ls ~/src/rocm-libraries/shared/tensile/next-cmake 2>/dev/null | head", 240)
print(out, flush=True)

print("PROGRESS label=client-build done=0 total=2 value=invoke-install", flush=True)
rc, out = run("pip install --target pylibs invoke 2>&1 | tail -1", 300)
print(out, flush=True)

print("PROGRESS label=client-build done=1 total=2 value=building", flush=True)
rc, out = run("python3 -m invoke --list 2>&1 | head -20", 120, cwd=TDIR, env_extra={"PYTHONPATH": PYLIBS})
print(out, flush=True)
rc, out = run("python3 -m invoke build-client 2>&1 | tail -30", 2400, cwd=TDIR, env_extra={"PYTHONPATH": PYLIBS})
print(out[-5000:], flush=True)
print("rc:", rc, flush=True)

rc, out = run("find ~/src/rocm-libraries/shared/tensile ~/joe-link -name 'tensile-client' -type f 2>/dev/null | head; find ~ -maxdepth 4 -name 'tensile-client' -type f 2>/dev/null | head", 240)
print("client binary:", out, flush=True)
print("DONE_CLIENT_BUILD", flush=True)
