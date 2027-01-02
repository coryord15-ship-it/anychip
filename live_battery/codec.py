"""Registry-driven codecs. Encode and decode stay in stdlib."""
from __future__ import annotations

import math

import dtype_registry

FLOAT_KINDS = frozenset({
    "float", "float-stochastic", "split-float", "accumulation-view",
})
INT_KINDS = frozenset({
    "int", "int-saturating", "int-modular", "ternary", "fixed-point",
})


def registry_entry(fmt, registry=None):
    registry = registry or dtype_registry.load_registry()
    for entry in registry["types"]:
        if entry.get("name") == fmt:
            return entry
    return None


def can_emulate(fmt, registry=None):
    entry = registry_entry(fmt, registry)
    if not entry:
        return False
    kind = entry.get("kind")
    bits = entry.get("bits")
    if kind in FLOAT_KINDS and bits and int(bits) <= 16 and entry.get("anatomy"):
        return True
    if kind in INT_KINDS and bits and int(bits) <= 16:
        return True
    if kind == "posit" and bits and int(bits) <= 16:
        return True
    return False


def supported_formats(registry=None):
    registry = registry or dtype_registry.load_registry()
    return [
        entry["name"] for entry in registry["types"]
        if can_emulate(entry["name"], registry)
    ]


def encode_float(value, entry):
    anatomy = entry["anatomy"]
    exp_bits = int(anatomy["exponent"])
    mant_bits = int(anatomy["mantissa"])
    bias = (1 << (exp_bits - 1)) - 1
    if value != value:
        return float("nan")
    sign = -1.0 if value < 0 else 1.0
    mag = abs(float(value))
    if mag == 0.0:
        return 0.0
    max_exp = (1 << exp_bits) - 2
    max_mag = (2.0 - 2.0 ** (-mant_bits)) * (2.0 ** (max_exp - bias))
    if mag > max_mag:
        return sign * max_mag
    exp = math.floor(math.log2(mag))
    if exp < 1 - bias:
        step = 2.0 ** (1 - bias - mant_bits)
        return sign * (round(mag / step) * step)
    step = 2.0 ** (exp - mant_bits)
    quantized = round(mag / step) * step
    if quantized >= 2.0 ** (exp + 1):
        exp += 1
        step = 2.0 ** (exp - mant_bits)
        quantized = round(mag / step) * step
    if quantized > max_mag:
        quantized = max_mag
    return sign * quantized


def encode_int(value, entry):
    bits = int(entry["bits"])
    name = str(entry.get("name") or "")
    if name.startswith("uint"):
        lo, hi = 0, (1 << bits) - 1
    elif name == "ternary":
        lo, hi = -1, 1
    else:
        lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    rounded = int(round(float(value)))
    return max(lo, min(hi, rounded))


def encode_value(fmt, value, registry=None):
    entry = registry_entry(fmt, registry)
    if entry is None or not can_emulate(fmt, registry):
        raise KeyError(f"no codec for {fmt}")
    kind = entry.get("kind")
    if kind in INT_KINDS:
        return encode_int(value, entry)
    if kind == "posit":
        bits = int(entry["bits"])
        return encode_float(value, {
            "anatomy": {
                "exponent": max(2, bits // 4),
                "mantissa": max(1, bits - 3),
            },
            "bits": bits,
        })
    return encode_float(value, entry)


def quantize_matrix(fmt, matrix, registry=None):
    return [[encode_value(fmt, value, registry) for value in row] for row in matrix]


def decode_matrix(matrix):
    return [[float(value) for value in row] for row in matrix]
