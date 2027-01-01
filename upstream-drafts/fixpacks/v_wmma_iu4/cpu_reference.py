# DRAFT - NOT POSTED
"""CPU reference for INT4 WMMA tiles. Stdlib only.

Used by fixture tests and copied into the gfx1201 INT4 fix pack.
The GPU builtin is not required here: this module is the answer key.
"""
from __future__ import annotations

TILE_M = 16
TILE_N = 16
TILE_K = 32


def decode_iu4(nibble, signed):
    n = int(nibble) & 0xF
    if signed and n >= 8:
        return n - 16
    return n


def encode_iu4(value, signed):
    v = int(value)
    if signed:
        if v < -8 or v > 7:
            raise ValueError(f"signed INT4 out of range: {v}")
        return v & 0xF
    if v < 0 or v > 15:
        raise ValueError(f"unsigned INT4 out of range: {v}")
    return v


def pack_nibbles(nibbles):
    """Pack INT4 values, low nibble first, two per byte."""
    vals = [int(n) & 0xF for n in nibbles]
    if len(vals) % 2:
        vals.append(0)
    out = bytearray()
    for i in range(0, len(vals), 2):
        out.append(vals[i] | (vals[i + 1] << 4))
    return bytes(out)


def unpack_nibbles(blob, count):
    vals = []
    for byte in blob:
        vals.append(byte & 0xF)
        vals.append((byte >> 4) & 0xF)
        if len(vals) >= count:
            break
    return vals[:count]


def pack8_nibbles_in_int(nibble):
    """Eight identical INT4 values in one 32-bit word (low nibble first)."""
    v = int(nibble) & 0xF
    out = 0
    for i in range(8):
        out |= v << (4 * i)
    return out


def constant_fill_expected(a_nibble, b_nibble, c0, *, signed_a, signed_b,
                           k=TILE_K):
    a = decode_iu4(a_nibble, signed_a)
    b = decode_iu4(b_nibble, signed_b)
    return int(k) * a * b + int(c0)


def gemm_int4(a_mat, b_mat, c0=None, *, signed_a=False, signed_b=False):
    """Dense INT4 GEMM: C = A @ B + C0. Inputs are nibble matrices."""
    m = len(a_mat)
    k = len(a_mat[0]) if m else 0
    n = len(b_mat[0]) if b_mat else 0
    if len(b_mat) != k:
        raise ValueError("A cols must equal B rows")
    out = []
    for i in range(m):
        row = []
        for j in range(n):
            acc = 0 if c0 is None else int(c0[i][j])
            for kk in range(k):
                acc += (decode_iu4(a_mat[i][kk], signed_a)
                        * decode_iu4(b_mat[kk][j], signed_b))
            row.append(acc)
        out.append(row)
    return out


def constant_fill_matrices(a_nibble, b_nibble, c0,
                           m=TILE_M, n=TILE_N, k=TILE_K):
    a = [[int(a_nibble) & 0xF] * k for _ in range(m)]
    b = [[int(b_nibble) & 0xF] * n for _ in range(k)]
    c = [[int(c0)] * n for _ in range(m)]
    return a, b, c


# Constant-fill arms recorded in campaigns/fp8-2000/WHY-PHASE-LOG.md
# (added item INT4, Jan 1, 2027). Values are exact integers.
WHY_CONSTANT_FILL_CASES = (
    {"a": 1, "b": 1, "c0": 0, "signed_a": False, "signed_b": False,
     "expected": 32, "label": "(1,1,0) unsigned"},
    {"a": 3, "b": 2, "c0": 0, "signed_a": False, "signed_b": False,
     "expected": 192, "label": "(3,2,0) unsigned"},
    {"a": 15, "b": 15, "c0": 0, "signed_a": False, "signed_b": False,
     "expected": 7200, "label": "(15,15,0) unsigned"},
    {"a": 0, "b": 5, "c0": 0, "signed_a": False, "signed_b": False,
     "expected": 0, "label": "(0,5,0) unsigned"},
    {"a": 2, "b": 3, "c0": 7, "signed_a": False, "signed_b": False,
     "expected": 199, "label": "(2,3,C0=7) unsigned"},
    {"a": 0xF, "b": 0xF, "c0": 0, "signed_a": True, "signed_b": True,
     "expected": 32, "label": "signed 0xF x 0xF -> 32*(-1)*(-1)"},
    {"a": 0xF, "b": 15, "c0": 0, "signed_a": True, "signed_b": False,
     "expected": -480, "label": "signA=1 signB=0 -> 32*(-1)*15"},
)


def run_why_constant_fill_cases():
    results = []
    for case in WHY_CONSTANT_FILL_CASES:
        got = constant_fill_expected(
            case["a"], case["b"], case["c0"],
            signed_a=case["signed_a"], signed_b=case["signed_b"])
        a, b, c = constant_fill_matrices(case["a"], case["b"], case["c0"])
        tile = gemm_int4(
            a, b, c, signed_a=case["signed_a"], signed_b=case["signed_b"])
        flat = [v for row in tile for v in row]
        ok = (
            got == case["expected"]
            and min(flat) == case["expected"]
            and max(flat) == case["expected"]
        )
        results.append({
            "label": case["label"],
            "expected": case["expected"],
            "got": got,
            "ok": ok,
        })
    return results


def pack_unpack_roundtrip(nibbles):
    blob = pack_nibbles(nibbles)
    return unpack_nibbles(blob, len(nibbles)) == [int(n) & 0xF for n in nibbles]


def main():
    rows = run_why_constant_fill_cases()
    failed = [r for r in rows if not r["ok"]]
    for r in rows:
        status = "PASS" if r["ok"] else "FAIL"
        print(f"{status} {r['label']}: got {r['got']} expected {r['expected']}")
    if not pack_unpack_roundtrip(list(range(16))):
        print("FAIL pack/unpack roundtrip")
        return 1
    print("PASS pack/unpack roundtrip")
    if failed:
        return 1
    print(f"CPU INT4 reference: {len(rows)} constant-fill cases exact")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
