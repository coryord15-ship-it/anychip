#!/usr/bin/env python3
"""FP8 Hammer torch-side families: F4 scale modes, F6 role splits.
Runs under ~/torch211-venv (torch 2.11.0+rocm7.2) on the PC.
Vehicle: torch._scaled_mm (the wave-3 census FP8 route). Emulated paths
(row-folded, block-split) are labelled as such in every record.
Reference: FP32 matmul of the unquantized operands; operand quantization
error and GEMM error both recorded per cell."""
import os, sys, json, time, math
import torch

DIR = os.path.expanduser("~/fp8-hammer")
RES = os.path.join(DIR, "results")
os.makedirs(RES, exist_ok=True)
FAMILY = sys.argv[1]  # f4 | f6

# select 9070 XT by name
dev = None
for i in range(torch.cuda.device_count()):
    if "9070 XT" in torch.cuda.get_device_name(i):
        dev = i; break
if dev is None:
    print(json.dumps({"mode": "torch_header", "error": "9070 XT not found"}), flush=True); sys.exit(1)
torch.cuda.set_device(dev)
DEV = f"cuda:{dev}"
print(json.dumps({"mode": "torch_header", "family": FAMILY, "device": torch.cuda.get_device_name(dev)}), flush=True)
torch.backends.cuda.matmul.allow_tf32 = False

DT = {"e4m3": torch.float8_e4m3fn, "e5m2": torch.float8_e5m2}
MAXV = {"e4m3": 448.0, "e5m2": 57344.0}

def gen(shape, dist, seed):
    g = torch.Generator(device=DEV).manual_seed(seed)
    if dist == "gauss":
        return torch.randn(shape, generator=g, device=DEV)
    if dist == "uniform":
        return (torch.rand(shape, generator=g, device=DEV) - 0.5) * 8.0
    if dist == "student":
        gg = torch.randn(shape, generator=g, device=DEV)
        c = sum(torch.randn(shape, generator=g, device=DEV) ** 2 for _ in range(3))
        return gg / torch.sqrt(c / 3.0)
    if dist == "outlier":
        x = torch.randn(shape, generator=g, device=DEV)
        k = shape[-1]
        nch = max(1, k // 100)
        idx = torch.randperm(k, generator=g, device=DEV)[:nch]
        x[..., idx] *= 30.0
        return x
    raise ValueError(dist)

def q_per_tensor(x, fmt):
    s = (x.abs().max() / MAXV[fmt]).clamp(min=1e-12)
    q = (x / s).to(DT[fmt])
    return q, s.reshape(()), q.float() * s

def timeit(fn, warm=3, reps=5):
    for _ in range(warm): fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    ts.sort(); return ts[len(ts) // 2]

def scaled_mm(aq, bq, sa, sb):
    # aq: (M,K) row-major float8; bq: (K,N) column-major float8
    return torch._scaled_mm(aq, bq, scale_a=sa, scale_b=sb, out_dtype=torch.float32)

def prep_b(b_q_tensor):
    # b_q_tensor: (K,N) row-major float8 -> column-major view for _scaled_mm
    return b_q_tensor.t().contiguous().t()

def run_cell_f4(mode, dist, shape, fmt):
    M, N, K = shape
    A = gen((M, K), dist, 1234 + M + K)
    B = gen((K, N), dist, 987 + N + K)
    ref = (A @ B)
    rec = {"mode": "f4", "scale_mode": mode, "dist": dist, "M": M, "N": N, "K": K, "fmt": fmt}
    try:
        if mode == "tensor":
            aq, sa, a_deq = q_per_tensor(A, fmt)
            bq, sb, b_deq = q_per_tensor(B, fmt)
            out = scaled_mm(aq, prep_b(bq), sa, sb)
            ms = timeit(lambda: scaled_mm(aq, prep_b(bq), sa, sb))
            rec["path"] = "native _scaled_mm scalar scales"
        elif mode == "row":
            sa_r = (A.abs().amax(dim=1, keepdim=True) / MAXV[fmt]).clamp(min=1e-12)  # (M,1)
            sb_c = (B.abs().amax(dim=0, keepdim=True) / MAXV[fmt]).clamp(min=1e-12)  # (1,N)
            aq = (A / sa_r).to(DT[fmt]); a_deq = aq.float() * sa_r
            bq = (B / sb_c).to(DT[fmt]); b_deq = bq.float() * sb_c
            one = torch.tensor(1.0, device=DEV)
            out = scaled_mm(aq, prep_b(bq), one, one) * (sa_r @ sb_c)
            ms = timeit(lambda: scaled_mm(aq, prep_b(bq), one, one))
            rec["path"] = "emulated rowwise (folded scales, unit-scale _scaled_mm + outer rescale)"
        else:
            blk = 32 if mode == "block32" else 128
            assert K % blk == 0
            nb = K // blk
            aq_l, sa_l, bq_l, sb_l = [], [], [], []
            a_deq = torch.empty_like(A); b_deq = torch.empty_like(B)
            for j in range(nb):
                sl = slice(j * blk, (j + 1) * blk)
                q1, s1, d1 = q_per_tensor(A[:, sl], fmt); aq_l.append(q1); sa_l.append(s1); a_deq[:, sl] = d1
                q2, s2, d2 = q_per_tensor(B[sl, :], fmt); bq_l.append(q2); sb_l.append(s2); b_deq[sl, :] = d2
            def block_gemm():
                acc = None
                for j in range(nb):
                    o = scaled_mm(aq_l[j], prep_b(bq_l[j]), sa_l[j], sb_l[j])
                    acc = o if acc is None else acc + o
                return acc
            out = block_gemm()
            ms = timeit(block_gemm, warm=1, reps=3)
            rec["path"] = f"emulated block-split _scaled_mm ({nb} blocks of {blk})"
        rec["a_quant_rel_l2"] = float(torch.linalg.vector_norm(a_deq - A) / torch.linalg.vector_norm(A))
        rec["b_quant_rel_l2"] = float(torch.linalg.vector_norm(b_deq - B) / torch.linalg.vector_norm(B))
        rec["gemm_rel_l2"] = float(torch.linalg.vector_norm(out - ref) / torch.linalg.vector_norm(ref))
        rec["max_abs_err"] = float((out - ref).abs().max())
        rec["ms"] = ms
        rec["tflops"] = 2.0 * M * N * K / (ms * 1e-3) / 1e12
    except Exception as e:
        rec["error"] = str(e)[:240]
    return rec

def run_cell_f6(fmta, fmtb, dist, shape):
    M, N, K = shape
    A = gen((M, K), dist, 555 + M + K)          # weights operand
    B = gen((K, N), dist, 777 + N + K)          # activations operand
    ref = A @ B
    rec = {"mode": "f6", "fmt_a": fmta, "fmt_b": fmtb, "dist": dist, "M": M, "N": N, "K": K}
    try:
        aq, sa, a_deq = q_per_tensor(A, fmta)
        bq, sb, b_deq = q_per_tensor(B, fmtb)
        out = scaled_mm(aq, prep_b(bq), sa, sb)
        ms = timeit(lambda: scaled_mm(aq, prep_b(bq), sa, sb))
        rec["a_quant_rel_l2"] = float(torch.linalg.vector_norm(a_deq - A) / torch.linalg.vector_norm(A))
        rec["b_quant_rel_l2"] = float(torch.linalg.vector_norm(b_deq - B) / torch.linalg.vector_norm(B))
        rec["gemm_rel_l2"] = float(torch.linalg.vector_norm(out - ref) / torch.linalg.vector_norm(ref))
        rec["max_abs_err"] = float((out - ref).abs().max())
        rec["ms"] = ms
        rec["tflops"] = 2.0 * M * N * K / (ms * 1e-3) / 1e12
    except Exception as e:
        rec["error"] = str(e)[:240]
    return rec

def main():
    t0 = time.time()
    out = open(os.path.join(RES, FAMILY + ".jsonl"), "a")
    n = 0
    if FAMILY == "f4":
        shapes = [(512,512,4096),(2048,2048,4096),(128,128,16384),(1024,4096,2048),(4096,11008,4096),(256,256,8192)]
        for mode in ("tensor","row","block32","block128"):
            for dist in ("gauss","outlier","uniform","student"):
                for shape in shapes:
                    for fmt in ("e4m3","e5m2"):
                        rec = run_cell_f4(mode, dist, shape, fmt)
                        out.write(json.dumps(rec) + "\n"); out.flush(); n += 1
                        if n % 8 == 0: print(f"[f4] {n}/192 {time.time()-t0:.0f}s", flush=True)
    elif FAMILY == "f6":
        shapes = [(512,512,4096),(2048,2048,4096),(128,128,16384),(1024,4096,2048),
                  (4096,11008,4096),(256,256,8192),(1,4096,6656),(512,19968,6656)]
        combos = [("e4m3","e4m3"),("e5m2","e5m2"),("e4m3","e5m2"),("e5m2","e4m3")]
        for (fa, fb) in combos:
            for dist in ("gauss","outlier","student"):
                for shape in shapes:
                    rec = run_cell_f6(fa, fb, dist, shape)
                    out.write(json.dumps(rec) + "\n"); out.flush(); n += 1
                    if n % 8 == 0: print(f"[f6] {n}/96 {time.time()-t0:.0f}s", flush=True)
    out.close()
    print(json.dumps({"mode": "torch_footer", "family": FAMILY, "cells": n, "seconds": round(time.time()-t0, 1)}), flush=True)

main()
