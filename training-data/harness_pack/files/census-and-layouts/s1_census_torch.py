import json, os, subprocess, sys, time
VENV_PY = os.path.expanduser("~/torch211-venv/bin/python")
if "torch211-venv" not in sys.executable and os.path.exists(VENV_PY):
    os.execv(VENV_PY, [VENV_PY, os.path.abspath(__file__)] + sys.argv[1:])
import torch

OUT = os.path.expanduser("~/battery-out")
os.makedirs(OUT, exist_ok=True)
res = {"boundary": {"device": "RX 9070 XT gfx1201", "rocm": "7.2.4",
                    "stack": "torch 2.11.0+rocm7.2",
                    "date": time.strftime("%Y-%m-%d %H:%M %Z")}}
F = {}

def beat(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def smi_clocks():
    try:
        r = subprocess.run(["rocm-smi", "--showclocks", "--showpower", "--showtemp"],
                           capture_output=True, text=True, timeout=20)
        return r.stdout.replace("\n", " ")[:400]
    except Exception as e:
        return f"ERR {e}"

def pin(level):
    try:
        r = subprocess.run(["sudo", "-n", "rocm-smi", f"--setperflevel={level}"],
                           capture_output=True, text=True, timeout=30)
        return (r.stdout + r.stderr).strip()[:200]
    except Exception as e:
        return f"ERR {e}"

def bench(fn, warmup=3, reps=7):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record(); torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
    times.sort()
    return times[len(times) // 2]  # median ms

torch.cuda.set_device(0)
beat("census start; pinning clocks")
res["pin_high"] = pin("high")
time.sleep(2)
res["clocks_at_start"] = smi_clocks()

M = 4096
flops = 2.0 * M ** 3

def gemm_rate(dt, name, scaled=False):
    try:
        a = torch.randn(M, M, device="cuda", dtype=torch.float32).to(dt)
        b = torch.randn(M, M, device="cuda", dtype=torch.float32).to(dt)
        if scaled:
            sa = torch.tensor(1.0, device="cuda"); sb = torch.tensor(1.0, device="cuda")
            ms = bench(lambda: torch._scaled_mm(a, b.t(), scale_a=sa, scale_b=sb, out_dtype=torch.float32))
        else:
            ms = bench(lambda: a @ b.t())
        F[name] = {"gemm_4096_ms": ms, "tflops": flops / ms / 1e9}
        del a, b
        torch.cuda.empty_cache()
        return True
    except Exception as ex:
        F[name] = {"gemm_error": str(ex)[:300]}
        torch.cuda.empty_cache()
        return False

# --- plain floats ---
beat("FP64/FP32 rates")
gemm_rate(torch.float64, "FP64")
gemm_rate(torch.float32, "FP32")
if "tflops" in F.get("FP64", {}) and "tflops" in F.get("FP32", {}):
    F["FP64"]["rate_ratio_vs_FP32"] = F["FP64"]["tflops"] / F["FP32"]["tflops"]

# --- TF32: does the flag change anything on gfx1201? ---
beat("TF32 probe")
try:
    torch.backends.cuda.matmul.allow_tf32 = False
    a32 = torch.randn(2048, 2048, device="cuda", dtype=torch.float32)
    b32 = torch.randn(2048, 2048, device="cuda", dtype=torch.float32)
    ref = (a32.double() @ b32.double())
    out_off = a32 @ b32
    torch.backends.cuda.matmul.allow_tf32 = True
    out_on = a32 @ b32
    ms_on = bench(lambda: a32 @ b32)
    torch.backends.cuda.matmul.allow_tf32 = False
    ms_off = bench(lambda: a32 @ b32)
    F["TF32"] = {
        "flag_bitwise_identical": bool(torch.equal(out_off, out_on)),
        "err_vs_fp64_off": float((out_off.double() - ref).norm() / ref.norm()),
        "err_vs_fp64_on": float((out_on.double() - ref).norm() / ref.norm()),
        "ms_off": ms_off, "ms_on": ms_on,
    }
    del a32, b32, ref, out_off, out_on
    torch.cuda.empty_cache()
except Exception as ex:
    F["TF32"] = {"error": str(ex)[:300]}

beat("FP16/BF16 rates")
gemm_rate(torch.float16, "FP16")
gemm_rate(torch.bfloat16, "BF16")

beat("FP8 OCP scaled_mm rates")
gemm_rate(torch.float8_e4m3fn, "FP8_E4M3", scaled=True)
gemm_rate(torch.float8_e5m2, "FP8_E5M2", scaled=True)

# --- FNUZ ---
beat("FNUZ probes")
fnuz = {}
for nm, dt in (("e4m3fnuz", getattr(torch, "float8_e4m3fnuz", None)),
               ("e5m2fnuz", getattr(torch, "float8_e5m2fnuz", None))):
    if dt is None:
        fnuz[nm] = {"dtype_exists": False}
        continue
    d = {"dtype_exists": True}
    # cast-lane semantics: values where FN and FNUZ disagree
    probe_vals = [300.0, 448.0, 240.0, 2.0 ** -9, 2.0 ** -10, 2.0 ** -11,
                  0.0, -0.0, float("inf"), float("nan"), 1.0, -1.0]
    cpu = torch.tensor(probe_vals, dtype=torch.float32).to(dt).float()
    gpu = torch.tensor(probe_vals, dtype=torch.float32, device="cuda").to(dt).float().cpu()
    d["cpu_cast_readback"] = [None if v != v else v for v in cpu.tolist()]
    d["gpu_cast_readback"] = [None if v != v else v for v in gpu.tolist()]
    d["cpu_gpu_cast_agree"] = bool(torch.equal(
        cpu.view(torch.uint8) if cpu.dtype != torch.float32 else cpu,
        gpu.view(torch.uint8) if gpu.dtype != torch.float32 else gpu)) if False else (
        [x == y or (x != x and y != y) for x, y in zip(cpu.tolist(), gpu.tolist())])
    # _scaled_mm acceptance + semantics: subnormal-heavy small GEMM
    try:
        A = (torch.rand(64, 64) * (2.0 ** -7) + 2.0 ** -10).to(dt)
        B = (torch.rand(64, 64) * (2.0 ** -7) + 2.0 ** -10).to(dt)
        Ag, Bg = A.cuda(), B.cuda()
        sa = torch.tensor(1.0, device="cuda"); sb = torch.tensor(1.0, device="cuda")
        out = torch._scaled_mm(Ag, Bg.t(), scale_a=sa, scale_b=sb, out_dtype=torch.float32).cpu()
        ref_fnuz = A.float().double() @ B.float().double().t()
        d["scaled_mm_runs"] = True
        d["scaled_mm_rel_err_vs_fnuz_dequant"] = float(
            (out.double() - ref_fnuz).norm() / ref_fnuz.norm())
    except Exception as ex:
        d["scaled_mm_runs"] = False
        d["scaled_mm_error"] = str(ex)[:300]
    fnuz[nm] = d
F["FNUZ"] = fnuz

# --- INT8 / integer family ---
beat("integer probes")
try:
    ai = torch.randint(-8, 8, (M, M), device="cuda", dtype=torch.int8)
    bi = torch.randint(-8, 8, (M, M), device="cuda", dtype=torch.int8)
    ms = bench(lambda: torch._int_mm(ai, bi.t()))
    F["INT8"] = {"int_mm_4096_ms": ms, "tops": flops / ms / 1e9}
    del ai, bi
    torch.cuda.empty_cache()
except Exception as ex:
    F["INT8"] = {"int_mm_error": str(ex)[:300]}
for nm, dt in (("INT32", torch.int32), ("INT64", torch.int64),
               ("INT16", torch.int16), ("UINT8", torch.uint8)):
    try:
        x = torch.randint(0, 5, (512, 512), device="cuda", dtype=dt)
        y = torch.randint(0, 5, (512, 512), device="cuda", dtype=dt)
        z = x @ y
        torch.cuda.synchronize()
        F[nm] = {"matmul_runs": True, "result_dtype": str(z.dtype)}
    except Exception as ex:
        F[nm] = {"matmul_runs": False, "error": str(ex)[:200]}

# --- sub-byte / block formats: torch dtype census ---
beat("sub-byte and block-format dtype census")
census = {}
for nm in ("float8_e4m3fn", "float8_e5m2", "float8_e4m3fnuz", "float8_e5m2fnuz",
           "float6_e3m2", "float6_e2m3", "float4_e2m1", "mxfp8", "mxfp4", "nvfp4"):
    census[nm] = hasattr(torch, nm)
try:
    import torchao
    census["torchao_present"] = True
    census["torchao_version"] = getattr(torchao, "__version__", "?")
except Exception:
    census["torchao_present"] = False
F["dtype_census"] = census

# --- memory placement spot checks ---
beat("memory placement spot checks")
mem = {}
try:
    t = torch.empty(256 * 1024 * 1024, device="cuda", dtype=torch.uint8)
    mem["alloc_256MB_ok"] = True
    src = torch.randn(64 * 1024 * 1024, device="cuda", dtype=torch.float32)  # 256MB
    dst = torch.empty_like(src)
    ms = bench(lambda: dst.copy_(src), warmup=2, reps=5)
    mem["d2d_copy_256MB_ms"] = ms
    mem["d2d_copy_GBps"] = 2 * src.numel() * 4 / ms / 1e6
    del t, src, dst
    torch.cuda.empty_cache()
    host = torch.empty(64 * 1024 * 1024, dtype=torch.float32, pin_memory=True)
    dev = torch.empty_like(host, device="cuda")
    ms = bench(lambda: dev.copy_(host, non_blocking=False), warmup=2, reps=5)
    mem["h2d_pinned_256MB_ms"] = ms
    mem["h2d_pinned_GBps"] = host.numel() * 4 / ms / 1e6
    del host, dev
    torch.cuda.empty_cache()
except Exception as ex:
    mem["error"] = str(ex)[:300]
F["memory"] = mem

res["clocks_at_end"] = smi_clocks()
res["unpin"] = pin("auto")
res["formats"] = F
with open(os.path.join(OUT, "s1_census_torch.json"), "w") as f:
    json.dump(res, f, indent=1)
print(json.dumps(res, indent=1)[:7000], flush=True)
beat("census torch lane complete")
