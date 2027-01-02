"""Emulated GEMM: decode, native GEMM, encode, verify against float64."""
from __future__ import annotations

from live_battery.codec import can_emulate, decode_matrix, quantize_matrix, registry_entry


def matmul_f64(a, b):
    rows = len(a)
    inner = len(a[0]) if a else 0
    cols = len(b[0]) if b else 0
    out = []
    for i in range(rows):
        row = []
        for j in range(cols):
            total = 0.0
            for k in range(inner):
                total += float(a[i][k]) * float(b[k][j])
            row.append(total)
        out.append(row)
    return out


def tolerance_for(fmt, scale):
    entry = registry_entry(fmt) or {}
    anatomy = entry.get("anatomy") or {}
    mant = int(anatomy.get("mantissa") or 2)
    return max(1e-6, abs(scale) * (2.0 ** (-mant)) * 4.0)


def verify_against_reference(fmt, a, b, encoded_out):
    reference = matmul_f64(decode_matrix(a), decode_matrix(b))
    decoded_out = decode_matrix(encoded_out)
    max_abs = 0.0
    scale = 0.0
    for i, row in enumerate(reference):
        for j, expected in enumerate(row):
            got = decoded_out[i][j]
            max_abs = max(max_abs, abs(got - expected))
            scale = max(scale, abs(expected))
    limit = tolerance_for(fmt, scale)
    return {
        "verified": max_abs <= limit,
        "max_abs_err": max_abs,
        "tolerance": limit,
        "reference": "cpu-float64",
    }


def emulated_gemm(fmt, a, b):
    if not can_emulate(fmt):
        raise KeyError(f"no codec for {fmt}")
    qa = quantize_matrix(fmt, a)
    qb = quantize_matrix(fmt, b)
    product = matmul_f64(decode_matrix(qa), decode_matrix(qb))
    encoded = quantize_matrix(fmt, product)
    verdict = verify_against_reference(fmt, qa, qb, encoded)
    return {"inputs": (qa, qb), "output": encoded, "verdict": verdict}
