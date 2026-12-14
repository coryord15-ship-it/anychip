import re, statistics, collections, subprocess, os
slog = open("/home/user/tools/hipblaslt-kernel-pick/ab-sampler-20261211.log", errors="replace").read()
sclk, mclk, pwr = [], [], []
for b in slog.split("=== "):
    m = re.search(r"sclk clock level: \S+ \((\d+)Mhz\)", b)
    if m: sclk.append(int(m.group(1)))
    m = re.search(r"mclk clock level: \d+ \((\d+)Mhz\)", b)
    if m: mclk.append(int(m.group(1)))
    m = re.search(r"Average Graphics Package Power \(W\): ([0-9.]+)", b)
    if m: pwr.append(float(m.group(1)))
def summ(n, xs):
    if not xs: print(n, "none"); return
    s = sorted(xs); print(f"{n}: n={len(s)} min={s[0]} median={s[len(s)//2]} max={s[-1]}")
summ("SCLK", sclk); summ("MCLK", mclk); summ("POWER", pwr)
print("SCLK top:", collections.Counter(sclk).most_common(4), flush=True)
# libraries layer: what do the real per-lib dirs look like?
for lib in ("rocsparse", "rocfft", "rocsolver", "miopen", "rccl", "hipblas"):
    d = f"/opt/rocm-7.2.4/lib/{lib}"
    if os.path.isdir(d):
        subs = [e for e in sorted(os.listdir(d))][:14]
        print(f"LIB {lib}: {subs}", flush=True)
CHK = "python3 /home/user/tools/gfx-target-check/gfx_target_check2.py"
for name, cmd in [("gfx1310 STOCK", f"{CHK} --target gfx1310 --rocm-path /opt/rocm-7.2.4 --tree /home/user/src/rocm-libraries"),
                  ("gfx1310 STAGING", f"{CHK} --target gfx1310 --rocm-path /home/user/rocm-staging-root --tree /home/user/src/rocm-libraries-1310 --install /home/user/rocblas-gfx1310-install"),
                  ("gfx1201 FULL", f"{CHK} --target gfx1201 --rocm-path /opt/rocm-7.2.4 --tree /home/user/src/rocm-libraries")]:
    p = subprocess.run(cmd + "; true", shell=True, capture_output=True, text=True, timeout=300)
    print(f"===== {name} ====="); print((p.stdout + p.stderr)[:1100], flush=True)
print("DONE_PHASE1B", flush=True)
