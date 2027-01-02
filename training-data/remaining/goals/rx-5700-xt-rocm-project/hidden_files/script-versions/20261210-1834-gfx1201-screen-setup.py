#!/usr/bin/env python3
"""gfx1201 screening, stage 2a: stand up the Tensile benchmark client.
Goal: find and build Tensile's candidate-benchmarking route from the
rocm-libraries source tree on this box, for arch gfx1201, so stage 2b can
screen every shipped FP16 GEMM candidate for the band shapes.
Archaeology first, build attempt second, everything time-boxed.
"""
import subprocess, os, time

HOME = "~"
WORK = os.path.join(HOME, "joe-link", "gap-probe")
os.makedirs(WORK, exist_ok=True)

def run(cmd, timeout=300, label=""):
    t0 = time.time()
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, cwd=WORK)
        return r.returncode, (r.stdout + r.stderr), time.time() - t0
    except subprocess.TimeoutExpired:
        return -99, f"HANG after {timeout}s", timeout

print("=== ENV ===", flush=True)
rc, out, _ = run("ls /opt/rocm/lib/rocblas/library/TensileLibrary_lazy_gfx1201.dat && python3 --version && git -C ~/src/rocm-libraries log --oneline -1", 60)
print(out, flush=True)

print("PROGRESS label=archaeology done=0 total=3 value=tensile-layout", flush=True)
rc, out, _ = run("""T=~/src/rocm-libraries/shared/tensile
ls $T; echo ---BIN---; ls $T/Tensile/bin 2>/dev/null | head -20; echo ---CONFIGS---; find $T -maxdepth 3 -name '*.yaml' -path '*onfig*' 2>/dev/null | head -10; echo ---CLIENT---; find $T -maxdepth 3 -iname '*client*' 2>/dev/null | head -15; echo ---SOURCE---; ls $T/Tensile/Source 2>/dev/null | head""", 120)
print(out, flush=True)

rc, out, _ = run("""T=~/src/rocm-libraries/shared/tensile
python3 $T/Tensile/bin/Tensile --help 2>&1 | head -40""", 120)
print("Tensile --help:", out, flush=True)

print("PROGRESS label=client-build done=1 total=3 value=attempt", flush=True)
# Tensile benchmark mode: a config YAML drives it. Look at an example config first.
rc, out, _ = run("""T=~/src/rocm-libraries/shared/tensile
find $T -name '*.yaml' | xargs grep -l 'ProblemSizes' 2>/dev/null | head -5""", 120)
print("example configs with ProblemSizes:", out, flush=True)
for f in out.split():
    if f.endswith(".yaml"):
        rc2, out2, _ = run(f"head -60 {f}", 30)
        print(f"--- {f} ---"); print(out2, flush=True)
        break

print("PROGRESS label=report done=2 total=3 value=done", flush=True)
print("DONE_SCREEN_SETUP", flush=True)
