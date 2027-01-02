# fp8-int8-aotriton.py -- overnight chain link: Bob #16 (FP8), #17 (int8),
# #14 (AOTriton / SDPA) torch microbenches on the RX 9070 XT (gfx1201).
# The Joe Link agent runs this launcher under the system Python (no torch);
# the launcher gates on a clean machine, then runs the payload under the
# ROCm venv Python and streams its output through as this job's own.
import os
import subprocess
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

VENV = r"D:\YourProject\gpu-driver-research\windows\venv-rocm10\Scripts\python.exe"
HERE = os.path.dirname(os.path.abspath(__file__))
PAYLOAD_PATH = os.path.join(HERE, "fp8_int8_aotriton_payload.py")


def log(*a):
    print(*a, flush=True)


def ps(cmd, timeout=120):
    r = subprocess.run(["powershell", "-NoProfile", "-Command", cmd],
                       capture_output=True, text=True, timeout=timeout)
    return r.stdout


def gpu_mem():
    out = ps("$d=(Get-Counter '\\GPU Adapter Memory(*)\\Dedicated Usage')"
             ".CounterSamples|Measure-Object -Property CookedValue -Sum;"
             "$s=(Get-Counter '\\GPU Adapter Memory(*)\\Shared Usage')"
             ".CounterSamples|Measure-Object -Property CookedValue -Sum;"
             "Write-Output ([math]::Round($d.Sum/1MB,1));"
             "Write-Output ([math]::Round($s.Sum/1MB,1))")
    lines = [x.strip() for x in out.strip().splitlines() if x.strip()]
    return float(lines[0]), float(lines[1])


def free_ram_gb():
    out = ps("$o=Get-CimInstance Win32_OperatingSystem;"
             "Write-Output ([math]::Round($o.FreePhysicalMemory/1MB,2))")
    return float(out.strip().splitlines()[-1])


def llama_procs():
    out = subprocess.run(["tasklist"], capture_output=True, text=True,
                         timeout=60).stdout.lower()
    return [n for n in ("llama-bench.exe", "llama-server.exe",
                        "llama-cli.exe") if n in out]


def gate(tag):
    try:
        ram = free_ram_gb()
        ded, shr = gpu_mem()
        procs = llama_procs()
    except Exception as e:
        log(f"GATE {tag}: ERROR {e}")
        return False
    ok = ram > 8.0 and shr < 400 and ded < 2500 and not procs
    log(f"GATE {tag}: {'PASS' if ok else 'FAIL'} "
        f"ram_free_gb={ram} ded_mb={ded} shr_mb={shr} llama_procs={procs}")
    return ok


def wait_gate(tag, max_s=600):
    t0 = time.time()
    while True:
        if gate(tag):
            return True
        if time.time() - t0 > max_s:
            log(f"GATE {tag}: gave up after {max_s}s")
            return False
        time.sleep(30)


PAYLOAD = r'''
import glob
import os
import sys
import traceback

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def log(*a):
    print(*a, flush=True)


def err_str(ex):
    s = f"{type(ex).__name__}: {ex}"
    return s if len(s) <= 600 else s[:600] + " ...[truncated]"


try:
    import torch
except Exception as ex:
    log("FATAL: torch import failed:", err_str(ex))
    sys.exit(1)

log("=" * 68)
log("ENVIRONMENT")
log("=" * 68)
log("torch:", torch.__version__)
log("torch.version.hip:", getattr(torch.version, "hip", None))
log("cuda available (HIP):", torch.cuda.is_available())
if not torch.cuda.is_available():
    log("FATAL: no GPU device visible to torch")
    sys.exit(1)
dev = torch.device("cuda", 0)
props = torch.cuda.get_device_properties(0)
log("device:", torch.cuda.get_device_name(0))
log("gcnArchName:", getattr(props, "gcnArchName", "?"))
log("total VRAM GB:", round(props.total_memory / 1e9, 2))
torch.manual_seed(1234)


def bench(fn, warmup=5, reps=30):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
    times.sort()
    return times[len(times) // 2]


def tflops(n, ms):
    return 2.0 * n ** 3 / (ms / 1000.0) / 1e12


SHAPES = [2048, 4096, 6144, 8192]

# ---------------------------------------------------------------- FP16 base
log()
log("=" * 68)
log("ITEM 16a: FP16 torch.mm baseline (tonight, same protocol as FP8/int8)")
log("=" * 68)
fp16 = {}
for n in SHAPES:
    a = torch.randn(n, n, device=dev, dtype=torch.float16)
    b = torch.randn(n, n, device=dev, dtype=torch.float16)
    ms = bench(lambda: torch.mm(a, b))
    fp16[n] = tflops(n, ms)
    log(f"FP16  N={n}: {ms:.3f} ms  {fp16[n]:.2f} TFLOPS")
    del a, b
    torch.cuda.empty_cache()

# ---------------------------------------------------------------- plain FP8
log()
log("=" * 68)
log("ITEM 16b: plain torch.mm on FP8 dtypes")
log("=" * 68)
for dt_name in ("float8_e4m3fn", "float8_e5m2"):
    dt = getattr(torch, dt_name)
    n = 4096
    a = torch.randn(n, n, device=dev, dtype=torch.float16).to(dt)
    b = torch.randn(n, n, device=dev, dtype=torch.float16).to(dt)
    try:
        c = torch.mm(a, b)
        torch.cuda.synchronize()
        log(f"plain mm {dt_name}: RAN, out dtype={c.dtype}")
        ms = bench(lambda: torch.mm(a, b))
        log(f"plain mm {dt_name} N={n}: {ms:.3f} ms  {tflops(n, ms):.2f} TFLOPS")
    except Exception as ex:
        log(f"plain mm {dt_name}: ERROR {err_str(ex)}")
    del a, b
    torch.cuda.empty_cache()

# ------------------------------------------------------------- scaled FP8
log()
log("=" * 68)
log("ITEM 16c: torch._scaled_mm")
log("=" * 68)
log("hasattr(torch, '_scaled_mm'):", hasattr(torch, "_scaled_mm"))
fp8_best = {}
for dt_name in ("float8_e4m3fn", "float8_e5m2"):
    dt = getattr(torch, dt_name)
    for n in SHAPES:
        a16 = torch.randn(n, n, device=dev, dtype=torch.float16)
        b16 = torch.randn(n, n, device=dev, dtype=torch.float16)
        a8 = a16.to(dt)
        b8 = b16.to(dt)
        sa = torch.tensor(1.0, device=dev, dtype=torch.float32)
        sb = torch.tensor(1.0, device=dev, dtype=torch.float32)
        done = False
        for out_dt in (torch.float16, torch.bfloat16):
            try:
                c = torch._scaled_mm(a8, b8.t(), scale_a=sa, scale_b=sb,
                                     out_dtype=out_dt)
                torch.cuda.synchronize()
                ms = bench(lambda: torch._scaled_mm(
                    a8, b8.t(), scale_a=sa, scale_b=sb, out_dtype=out_dt))
                tf = tflops(n, ms)
                fp8_best.setdefault(dt_name, {})[n] = tf
                log(f"_scaled_mm {dt_name} out={str(out_dt).split('.')[-1]} "
                    f"N={n}: {ms:.3f} ms  {tf:.2f} TFLOPS")
                done = True
                break
            except Exception as ex:
                log(f"_scaled_mm {dt_name} out={str(out_dt).split('.')[-1]} "
                    f"N={n}: ERROR {err_str(ex)}")
        if done and n == 4096:
            try:
                ref = a8.float() @ b8.float()
                rel = ((c.float() - ref).norm() / ref.norm()).item()
                log(f"_scaled_mm {dt_name} N=4096 rel err vs fp32 dequant "
                    f"reference: {rel:.5f}")
            except Exception as ex:
                log(f"_scaled_mm {dt_name} accuracy check ERROR {err_str(ex)}")
        del a16, b16, a8, b8
        torch.cuda.empty_cache()

# ------------------------------------------------------------------- int8
log()
log("=" * 68)
log("ITEM 17: torch._int_mm")
log("=" * 68)
log("hasattr(torch, '_int_mm'):", hasattr(torch, "_int_mm"))
int8_best = {}
for n in SHAPES:
    a = torch.randint(-8, 9, (n, n), device=dev, dtype=torch.int8)
    w = torch.randint(-8, 9, (n, n), device=dev, dtype=torch.int8)
    # _int_mm wants (M,K) row-major x (K,N) column-major: pass w.t()
    try:
        c = torch._int_mm(a, w.t())
        torch.cuda.synchronize()
        ms = bench(lambda: torch._int_mm(a, w.t()))
        tf = tflops(n, ms)
        int8_best[n] = tf
        log(f"_int_mm N={n}: {ms:.3f} ms  {tf:.2f} TOPS  out dtype={c.dtype}")
        if n == 2048:
            ref = a.int() @ w.t().contiguous().int()
            same = torch.equal(c, ref)
            md = (c - ref).abs().max().item()
            log(f"_int_mm N=2048 exact vs int32 reference: equal={same} "
                f"max_abs_diff={md}")
    except Exception as ex:
        log(f"_int_mm N={n}: ERROR {err_str(ex)}")
    del a, w
    torch.cuda.empty_cache()
try:
    a = torch.randint(-8, 9, (256, 256), device=dev, dtype=torch.int8)
    b = torch.randint(-8, 9, (256, 256), device=dev, dtype=torch.int8)
    c = torch.mm(a, b)
    torch.cuda.synchronize()
    log("plain torch.mm int8: RAN, out dtype=", c.dtype)
except Exception as ex:
    log(f"plain torch.mm int8: ERROR {err_str(ex)}")

# --------------------------------------------------------------- AOTriton
log()
log("=" * 68)
log("ITEM 14: AOTriton presence + SDPA backends")
log("=" * 68)
cfg = torch.__config__.show()
for line in cfg.splitlines():
    if "AOTRITON" in line.upper() or "ROCM" in line.upper():
        log("config:", line.strip())
tdir = os.path.dirname(torch.__file__)
hits = []
for pat in ("aotriton.images", "aotriton"):
    hits += glob.glob(os.path.join(tdir, "**", pat), recursive=True)[:10]
for h in sorted(set(hits))[:15]:
    log("aotriton path:", h)
img_dir = os.path.join(tdir, "lib", "aotriton.images")
log("aotriton.images dir exists:", os.path.isdir(img_dir))
if os.path.isdir(img_dir):
    subs = sorted(os.listdir(img_dir))
    log("aotriton.images subdirs:", subs)
    for s in subs:
        p = os.path.join(img_dir, s)
        if os.path.isdir(p):
            log(f"  {s}:", sorted(os.listdir(p))[:20])
try:
    import aotriton as _aot
    log("import aotriton: OK, version:", getattr(_aot, "__version__", "?"))
except Exception as ex:
    log(f"import aotriton: {err_str(ex)}")
try:
    log("flash_sdp_enabled:", torch.backends.cuda.flash_sdp_enabled())
    log("mem_efficient_sdp_enabled:",
        torch.backends.cuda.mem_efficient_sdp_enabled())
    log("math_sdp_enabled:", torch.backends.cuda.math_sdp_enabled())
except Exception as ex:
    log("sdpa flag read ERROR:", err_str(ex))

log()
log("SDPA bench: B=1 H=16 D=128 fp16 causal=True")
try:
    from torch.nn.attention import SDPBackend, sdpa_kernel
    backends = [("FLASH_ATTENTION", SDPBackend.FLASH_ATTENTION),
                ("EFFICIENT_ATTENTION", SDPBackend.EFFICIENT_ATTENTION),
                ("MATH", SDPBackend.MATH)]
    new_api = True
except Exception as ex:
    log("torch.nn.attention import ERROR:", err_str(ex))
    backends = []
    new_api = False

sdpa_results = {}
if new_api:
    for seq in (512, 4096, 16384):
        reps = 50 if seq <= 512 else (20 if seq <= 4096 else 5)
        for bname, bk in backends:
            q = torch.randn(1, 16, seq, 128, device=dev, dtype=torch.float16)
            k = torch.randn(1, 16, seq, 128, device=dev, dtype=torch.float16)
            v = torch.randn(1, 16, seq, 128, device=dev, dtype=torch.float16)
            try:
                with sdpa_kernel(bk):
                    ms = bench(
                        lambda: torch.nn.functional.scaled_dot_product_attention(
                            q, k, v, is_causal=True),
                        warmup=3, reps=reps)
                sdpa_results[(seq, bname)] = ms
                log(f"SDPA seq={seq} {bname}: {ms:.3f} ms/iter")
            except Exception as ex:
                log(f"SDPA seq={seq} {bname}: ERROR {err_str(ex)}")
            del q, k, v
            torch.cuda.empty_cache()

log()
log("=" * 68)
log("SUMMARY")
log("=" * 68)
log("FP16 TFLOPS by N:", {n: round(v, 2) for n, v in fp16.items()})
log("FP8 _scaled_mm TFLOPS by dtype/N:",
    {d: {n: round(v, 2) for n, v in r.items()} for d, r in fp8_best.items()})
log("int8 _int_mm TOPS by N:", {n: round(v, 2) for n, v in int8_best.items()})
log("SDPA ms by (seq, backend):",
    {f"{s}/{b}": round(m, 3) for (s, b), m in sdpa_results.items()})
log("DONE")
'''


def main():
    log("fp8-int8-aotriton launcher: gate first (clean machine rule)")
    if not wait_gate("pre"):
        log("RESULT: gate never passed; nothing ran")
        return 1
    if not os.path.isfile(VENV):
        log("RESULT: venv python missing at", VENV)
        return 1
    with open(PAYLOAD_PATH, "w", encoding="utf-8") as f:
        f.write(PAYLOAD)
    log("payload interpreter:", VENV)
    log("payload file:", PAYLOAD_PATH)
    r = subprocess.run([VENV, "-u", PAYLOAD_PATH], cwd=HERE)
    log("payload exit code:", r.returncode)
    gate("post")
    return 0 if r.returncode == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
