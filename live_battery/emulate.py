"""Emulated GEMM with a float64 reference and a ULP/K tolerance."""
from __future__ import annotations

from live_battery.codec import (
    can_emulate,
    decode_matrix,
    encode_tensor,
    float_spec,
    int_spec,
    quantize_matrix,
)


def _torch():
    import torch
    return torch


def matmul_f64(a, b):
    torch = _torch()
    return a.to(torch.float64) @ b.to(torch.float64)


def ulp_tensor(values, spec):
    torch = _torch()
    mag = values.abs()
    mant = spec["mantissa"]
    bias = spec["bias"]
    min_normal = 2.0 ** (1 - bias)
    sub_ulp = 2.0 ** (1 - bias - mant)
    exp = torch.floor(torch.log2(mag.clamp_min(min_normal)))
    normal_ulp = torch.pow(2.0, exp - mant)
    return torch.where(mag < min_normal, torch.full_like(mag, sub_ulp), normal_ulp)


def tolerance_tensor(fmt, reference, k_depth):
    spec = float_spec(fmt)
    if spec is None:
        if int_spec(fmt) is None:
            raise KeyError(f"{fmt} has no complete anatomy")
        torch = _torch()
        return torch.zeros_like(reference, dtype=torch.float64)
    # Half an ULP of the format, plus the float64 accumulation bound.
    # A one-ULP bias is larger than this limit.
    ulp = ulp_tensor(reference, spec)
    scale = reference.abs().clamp_min(ulp)
    accum = float(k_depth) * (2.0 ** -52) * scale
    return 0.5 * ulp + accum


def _check_block(fmt, got, reference, k_depth):
    limit = tolerance_tensor(fmt, reference, k_depth)
    err = (got - reference).abs()
    finite = reference.isfinite() & got.isfinite()
    bad = finite & (err > limit)
    # NaN must stay NaN. Inf must stay Inf with the same sign.
    special_bad = (reference.isnan() != got.isnan()) | (
        reference.isinf() & ((got != reference) | got.isnan()))
    # A finite reference with a non-finite output is a failed check,
    # unless the reference itself overflowed the format.
    spec = float_spec(fmt)
    if spec is None:
        overflow = reference.new_zeros(reference.shape, dtype=_torch().bool)
    else:
        overflow = reference.abs() > spec["max_finite"]
    nonfinite_bad = reference.isfinite() & ~got.isfinite() & ~overflow
    max_abs = float(err[finite].max()) if finite.any() else 0.0
    max_tol = float(limit[finite].max()) if finite.any() else 0.0
    ok = (not bool(bad.any())) and (not bool(special_bad.any())) and (
        not bool(nonfinite_bad.any()))
    return ok, max_abs, max_tol


def sample_slices(rows, cols):
    """Full compare at size <= 512. Larger outputs use 64x64 tiles and full rows."""
    if rows <= 512 and cols <= 512:
        return None
    torch = _torch()
    gen = torch.Generator(device="cpu")
    gen.manual_seed(rows * 1000003 + cols)
    tiles = []
    for _ in range(4):
        r0 = int(torch.randint(0, max(1, rows - 63), (1,), generator=gen))
        c0 = int(torch.randint(0, max(1, cols - 63), (1,), generator=gen))
        tiles.append((r0, min(rows, r0 + 64), c0, min(cols, c0 + 64)))
    row_ids = torch.randint(0, rows, (min(4, rows),), generator=gen).tolist()
    return {"tiles": tiles, "rows": row_ids}


def verify_against_reference(fmt, a_codes, b_codes, out_codes):
    if not can_emulate(fmt):
        return {
            "verified": False,
            "reason": f"{fmt} lacks complete registry anatomy",
            "reference": "torch-float64",
        }
    a = decode_matrix(fmt, a_codes)
    b = decode_matrix(fmt, b_codes)
    got = decode_matrix(fmt, out_codes)
    reference = matmul_f64(a, b)
    k_depth = int(a.shape[1])
    plan = sample_slices(int(reference.shape[0]), int(reference.shape[1]))
    blocks = []
    if plan is None:
        blocks.append((got, reference))
        coverage = "full"
    else:
        coverage = "sampled"
        for r0, r1, c0, c1 in plan["tiles"]:
            blocks.append((got[r0:r1, c0:c1], reference[r0:r1, c0:c1]))
        for row in plan["rows"]:
            blocks.append((got[row:row + 1, :], reference[row:row + 1, :]))
    verified = True
    max_abs = 0.0
    max_tol = 0.0
    for got_b, ref_b in blocks:
        ok, err, tol = _check_block(fmt, got_b, ref_b, k_depth)
        verified = verified and ok
        max_abs = max(max_abs, err)
        max_tol = max(max_tol, tol)
    return {
        "verified": verified,
        "max_abs_err": max_abs,
        "tolerance": max_tol,
        "reference": "torch-float64",
        "coverage": coverage,
        "k": k_depth,
    }


def emulated_gemm(fmt, a, b):
    if not can_emulate(fmt):
        raise KeyError(f"no codec for {fmt}")
    torch = _torch()
    a_t = a if torch.is_tensor(a) else torch.tensor(a, dtype=torch.float64)
    b_t = b if torch.is_tensor(b) else torch.tensor(b, dtype=torch.float64)
    qa = quantize_matrix(fmt, a_t)
    qb = quantize_matrix(fmt, b_t)
    if int_spec(fmt) is not None:
        product = qa.to(torch.int32) @ qb.to(torch.int32)
        encoded = product
    else:
        product = decode_matrix(fmt, qa).to(torch.float32) @ decode_matrix(fmt, qb).to(torch.float32)
        encoded = encode_tensor(fmt, product)
    verdict = verify_against_reference(fmt, qa, qb, encoded)
    return {"inputs": (qa, qb), "output": encoded, "verdict": verdict}
