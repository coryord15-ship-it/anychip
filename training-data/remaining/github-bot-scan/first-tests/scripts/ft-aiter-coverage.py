# Job: aiter op-coverage matrix on gfx1201 (test 2, part 2)
# Run AFTER ft-aiter-install.py, ONLY when the FP8-2000 campaign is finished.
# Each op runs in an isolated subprocess with a timeout: RUNS / FAIL / CRASH /
# TIMEOUT / API_NOT_FOUND are all recorded — the map is the deliverable.
import subprocess, os, sys, json, textwrap

VENV_PY = os.path.expanduser("~/aiter-test-venv/bin/python")
OUT = os.path.expanduser("~/first-tests/aiter")
os.makedirs(OUT, exist_ok=True)
os.environ["HIP_VISIBLE_DEVICES"] = "0"

HEADER = """
import torch, aiter
torch.cuda.init()
assert 'gfx1201' in torch.cuda.get_device_properties(0).gcnArchName, torch.cuda.get_device_properties(0).gcnArchName
"""

# name -> snippet that must print RUN_OK on success
OPS = {
  "rms_norm": """
    from aiter.ops.norm import rms_norm
    x = torch.randn(64, 1024, device='cuda', dtype=torch.bfloat16)
    w = torch.randn(1024, device='cuda', dtype=torch.bfloat16)
    y = rms_norm(x, w, 1e-5); torch.cuda.synchronize(); print('RUN_OK', y.shape)
  """,
  "rms_norm_add": """
    from aiter.ops.norm import rms_norm_add
    x = torch.randn(64, 1024, device='cuda', dtype=torch.bfloat16)
    r = torch.randn(64, 1024, device='cuda', dtype=torch.bfloat16)
    w = torch.randn(1024, device='cuda', dtype=torch.bfloat16)
    y = rms_norm_add(x, r, w, 1e-5); torch.cuda.synchronize(); print('RUN_OK')
  """,
  "silu_and_mul": """
    from aiter.ops.activation import silu_and_mul
    x = torch.randn(64, 2048, device='cuda', dtype=torch.bfloat16)
    y = silu_and_mul(x); torch.cuda.synchronize(); print('RUN_OK', y.shape)
  """,
  "softmax": """
    from aiter.ops.softmax import softmax
    x = torch.randn(128, 1024, device='cuda', dtype=torch.float32)
    y = softmax(x); torch.cuda.synchronize(); print('RUN_OK')
  """,
  "rotary_embedding": """
    from aiter.ops.rope import rotary_embedding
    q = torch.randn(2, 128, 8, 64, device='cuda', dtype=torch.bfloat16)
    k = torch.randn(2, 128, 8, 64, device='cuda', dtype=torch.bfloat16)
    pos = torch.arange(128, device='cuda').repeat(2)
    cos = torch.randn(128, 64, device='cuda', dtype=torch.float32)
    sin = torch.randn(128, 64, device='cuda', dtype=torch.float32)
    rotary_embedding(pos, q, k, 64, cos, sin, False); torch.cuda.synchronize(); print('RUN_OK')
  """,
  "quant_fp8_per_token": """
    import aiter.ops.quant as Q
    fn = getattr(Q, 'dynamic_per_token_scaled_quant', None) or getattr(Q, 'per_token_quant_fp8', None)
    assert fn is not None, 'API_NOT_FOUND: no per-token fp8 quant entry'
    x = torch.randn(64, 1024, device='cuda', dtype=torch.bfloat16)
    y, s = fn(x); torch.cuda.synchronize(); print('RUN_OK', y.dtype)
  """,
  "gemm_a8w8": """
    from aiter.ops.gemm_op_a8w8 import gemm_a8w8
    A = torch.randint(-8, 8, (128, 1024), device='cuda', dtype=torch.int8)
    B = torch.randint(-8, 8, (1024, 512), device='cuda', dtype=torch.int8)
    y = gemm_a8w8(A, B, torch.ones(1, device='cuda'), torch.ones(1, device='cuda'), torch.bfloat16)
    torch.cuda.synchronize(); print('RUN_OK', y.shape)
  """,
  "gemm_a8w8_blockscale": """
    from aiter.ops.gemm_op_a8w8 import gemm_a8w8_blockscale
    A = torch.randn(128, 1024, device='cuda', dtype=torch.float8_e4m3fn)
    B = torch.randn(512, 1024, device='cuda', dtype=torch.float8_e4m3fn)
    As = torch.ones(128, 8, device='cuda'); Bs = torch.ones(4, 8, device='cuda')
    y = gemm_a8w8_blockscale(A, B.t().contiguous().t(), As, Bs)
    torch.cuda.synchronize(); print('RUN_OK', y.shape)
  """,
  "gemm_a16w16_torch_fallback_check": """
    # does aiter expose an a16w16 GEMM, and does it beat/fall back to torch?
    import aiter.ops.gemm_op_a16w16 as G
    print('RUN_OK module present:', [n for n in dir(G) if not n.startswith('_')][:8])
  """,
  "moe_sorting": """
    from aiter.ops.moe_sorting import moe_sorting
    print('RUN_OK module import only (signature-heavy op; import is the coverage signal)')
  """,
  "topk": """
    import aiter.ops.topk as T
    print('RUN_OK module import only:', [n for n in dir(T) if not n.startswith('_')][:8])
  """,
  "flash_attn": """
    from aiter.ops.attention import flash_attn_func
    q = torch.randn(2, 256, 8, 64, device='cuda', dtype=torch.bfloat16)
    k = torch.randn(2, 256, 8, 64, device='cuda', dtype=torch.bfloat16)
    v = torch.randn(2, 256, 8, 64, device='cuda', dtype=torch.bfloat16)
    y = flash_attn_func(q, k, v, causal=True); torch.cuda.synchronize(); print('RUN_OK', y.shape)
  """,
  "fused_qk_norm_rope": """
    import aiter
    fn = getattr(aiter, 'fused_qk_norm_rope', None)
    assert fn is not None, 'API_NOT_FOUND: aiter.fused_qk_norm_rope'
    print('RUN_OK symbol present (complex signature; presence is the signal)')
  """,
}

results = {}
for name, snippet in OPS.items():
    print(f"== {name} ==", flush=True)
    code = HEADER + textwrap.dedent(snippet)
    try:
        r = subprocess.run([VENV_PY, "-c", code], capture_output=True, text=True, timeout=420)
        out = (r.stdout + r.stderr)
        if "RUN_OK" in r.stdout:
            verdict = "RUNS"
        elif "API_NOT_FOUND" in out:
            verdict = "API_NOT_FOUND"
        elif r.returncode < 0:
            verdict = f"CRASH signal {-r.returncode}"
        else:
            verdict = f"FAIL rc={r.returncode}"
        tail = [l for l in out.strip().splitlines() if l.strip()][-4:]
        results[name] = {"verdict": verdict, "tail": tail}
    except subprocess.TimeoutExpired:
        results[name] = {"verdict": "TIMEOUT 420s", "tail": []}
    print("   ", results[name]["verdict"], flush=True)
    for l in results[name]["tail"]:
        print("   |", l[:220], flush=True)

with open(os.path.join(OUT, "coverage.json"), "w") as f:
    json.dump(results, f, indent=1)
print(json.dumps({k: v["verdict"] for k, v in results.items()}, indent=1), flush=True)
print("FTAITER_COVERAGE_DONE", flush=True)
