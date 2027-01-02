"""Registry-driven codecs. Encode and decode are vectorized torch ops."""
from __future__ import annotations

import dtype_registry

FLOAT_KINDS = frozenset({
    "float", "float-stochastic", "split-float", "accumulation-view",
})
INT_KINDS = frozenset({
    "int", "int-saturating", "int-modular", "ternary", "fixed-point",
})
FLOAT_ANATOMY = ("sign", "exponent", "mantissa", "bias", "max_finite", "special")

_TABLES = {}


def _torch():
    import torch
    return torch


def registry_entry(fmt, registry=None):
    registry = registry or dtype_registry.load_registry()
    for entry in registry["types"]:
        if entry.get("name") == fmt:
            return entry
    return None


def float_spec(fmt, registry=None):
    entry = registry_entry(fmt, registry)
    if not entry or entry.get("kind") not in FLOAT_KINDS:
        return None
    anatomy = entry.get("anatomy") or {}
    if any(key not in anatomy for key in FLOAT_ANATOMY):
        return None
    bits = entry.get("bits")
    if not bits or int(bits) > 16:
        return None
    special = anatomy["special"]
    if not isinstance(special, dict) or "inf" not in special or "nan" not in special:
        return None
    return {
        "name": fmt,
        "bits": int(bits),
        "sign": int(anatomy["sign"]),
        "exponent": int(anatomy["exponent"]),
        "mantissa": int(anatomy["mantissa"]),
        "bias": int(anatomy["bias"]),
        "max_finite": float(anatomy["max_finite"]),
        "special": special,
    }


def int_spec(fmt, registry=None):
    entry = registry_entry(fmt, registry)
    if not entry or entry.get("kind") not in INT_KINDS:
        return None
    anatomy = entry.get("anatomy") or {}
    bits = entry.get("bits")
    if not bits or int(bits) > 16 or "signed" not in anatomy:
        return None
    bits = int(bits)
    if anatomy["signed"]:
        lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    else:
        lo, hi = 0, (1 << bits) - 1
    if entry.get("name") == "ternary":
        lo, hi = -1, 1
    return {"name": fmt, "bits": bits, "lo": lo, "hi": hi, "accumulator": "int32"}


def can_emulate(fmt, registry=None):
    return float_spec(fmt, registry) is not None or int_spec(fmt, registry) is not None


def supported_formats(registry=None):
    registry = registry or dtype_registry.load_registry()
    return [
        entry["name"] for entry in registry["types"]
        if can_emulate(entry["name"], registry)
    ]


def _decode_code(code, spec):
    bits = spec["bits"]
    exp_bits = spec["exponent"]
    mant_bits = spec["mantissa"]
    sign_bit = (code >> (bits - 1)) & 1
    exp = (code >> mant_bits) & ((1 << exp_bits) - 1)
    mant = code & ((1 << mant_bits) - 1)
    sign = -1.0 if sign_bit else 1.0
    max_exp = (1 << exp_bits) - 1
    special = spec["special"]
    if exp == max_exp:
        if special.get("nan") == "e4m3fn" and mant == (1 << mant_bits) - 1:
            return float("nan")
        if special.get("inf") and mant == 0:
            return sign * float("inf")
        if special.get("nan") == "ieee" and mant != 0:
            return float("nan")
        if not special.get("inf"):
            # Remaining all-ones exponents are finite in e4m3fn.
            pass
        elif mant != 0:
            return float("nan")
    if exp == 0:
        if mant == 0:
            return sign * 0.0
        return sign * (mant / (1 << mant_bits)) * (2.0 ** (1 - spec["bias"]))
    return sign * (1.0 + mant / (1 << mant_bits)) * (2.0 ** (exp - spec["bias"]))


def decode_table(fmt, device=None):
    spec = float_spec(fmt)
    if spec is None:
        raise KeyError(f"no float codec for {fmt}")
    torch = _torch()
    key = (fmt, str(device))
    cached = _TABLES.get(key)
    if cached is not None:
        return cached
    values = [_decode_code(code, spec) for code in range(1 << spec["bits"])]
    table = torch.tensor(values, dtype=torch.float64, device=device)
    _TABLES[key] = table
    return table


def decode_tensor(fmt, codes):
    torch = _torch()
    table = decode_table(fmt, device=codes.device)
    return table[codes.to(torch.int64)]


def encode_tensor(fmt, values):
    """Round a float tensor to format codes with vectorized torch ops."""
    torch = _torch()
    spec = float_spec(fmt)
    if spec is None:
        ints = int_spec(fmt)
        if ints is None:
            raise KeyError(f"no codec for {fmt}")
        rounded = torch.round(values.to(torch.float64))
        return rounded.clamp(ints["lo"], ints["hi"]).to(torch.int32)

    table = decode_table(fmt, device=values.device)
    codes = torch.arange(table.numel(), device=values.device)
    sign_mask = 1 << (spec["bits"] - 1)
    nonnegative = (codes & sign_mask) == 0
    finite = torch.isfinite(table) & nonnegative
    finite_codes = codes[finite]
    finite_vals = table[finite]
    order = torch.argsort(finite_vals)
    sorted_vals = finite_vals[order]
    sorted_codes = finite_codes[order]

    flat = values.to(torch.float64).reshape(-1)
    out = torch.zeros(flat.shape, dtype=torch.int64, device=values.device)
    nan_mask = torch.isnan(flat)
    inf_mask = torch.isinf(flat)
    finite_mask = torch.isfinite(flat)

    mag = flat.abs()
    # Nearest finite code. Ties go to the even code.
    idx = torch.searchsorted(sorted_vals, mag.clamp(max=spec["max_finite"]))
    idx = idx.clamp(1, sorted_vals.numel() - 1)
    left = sorted_vals[idx - 1]
    right = sorted_vals[idx]
    pick_right = (mag - left) > (right - mag)
    tie = (mag - left) == (right - mag)
    left_code = sorted_codes[idx - 1]
    right_code = sorted_codes[idx]
    even_right = (right_code & 1) == 0
    chosen = torch.where(pick_right | (tie & even_right), right_code, left_code)
    # Values above max finite saturate, except IEEE formats that overflow to Inf.
    over = mag > spec["max_finite"]
    if spec["special"].get("inf"):
        inf_code = _inf_code(spec, negative=False)
        chosen = torch.where(over, torch.full_like(chosen, inf_code), chosen)
    else:
        max_code = sorted_codes[-1]
        chosen = torch.where(over, torch.full_like(chosen, int(max_code)), chosen)
    sign = flat < 0
    signed = torch.where(sign, chosen | (1 << (spec["bits"] - 1)), chosen)
    out = torch.where(finite_mask, signed, out)

    nan_code = _nan_code(spec)
    out = torch.where(nan_mask, torch.full_like(out, nan_code), out)
    if spec["special"].get("inf"):
        pos_inf = _inf_code(spec, negative=False)
        neg_inf = _inf_code(spec, negative=True)
        out = torch.where(inf_mask & (flat > 0), torch.full_like(out, pos_inf), out)
        out = torch.where(inf_mask & (flat < 0), torch.full_like(out, neg_inf), out)
    else:
        max_pos = int(sorted_codes[-1])
        out = torch.where(inf_mask & (flat > 0), torch.full_like(out, max_pos), out)
        out = torch.where(
            inf_mask & (flat < 0),
            torch.full_like(out, max_pos | (1 << (spec["bits"] - 1))),
            out)
    return out.reshape(values.shape)


def _nan_code(spec):
    if spec["special"].get("nan") == "e4m3fn":
        return (1 << spec["bits"]) - 1
    # Quiet NaN: exponent all ones, mantissa high bit set.
    return ((1 << spec["exponent"]) - 1) << spec["mantissa"] | (1 << (spec["mantissa"] - 1))


def _inf_code(spec, negative):
    code = ((1 << spec["exponent"]) - 1) << spec["mantissa"]
    if negative:
        code |= 1 << (spec["bits"] - 1)
    return code


def encode_value(fmt, value, registry=None):
    if not can_emulate(fmt, registry):
        raise KeyError(f"no codec for {fmt}")
    torch = _torch()
    tensor = torch.tensor([float(value)], dtype=torch.float64)
    code = encode_tensor(fmt, tensor)
    if int_spec(fmt, registry) is not None:
        return int(code[0])
    return float(decode_tensor(fmt, code)[0])


def quantize_matrix(fmt, matrix, registry=None):
    torch = _torch()
    values = matrix if torch.is_tensor(matrix) else torch.tensor(matrix, dtype=torch.float64)
    return encode_tensor(fmt, values)


def decode_matrix(fmt, codes):
    if int_spec(fmt) is not None:
        return codes.to(_torch().float64)
    return decode_tensor(fmt, codes)
