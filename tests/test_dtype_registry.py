#!/usr/bin/env python3
"""Tests for dtype_registry.py / dtype_registry.json (schema v1)."""
import copy
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import dtype_registry as dr

PASS = FAIL = 0


def check(label, cond):
    global PASS, FAIL
    if cond:
        PASS += 1
    else:
        FAIL += 1
        print(f"FAIL: {label}")


def test_dtype_registry_end_to_end():
    data = dr.load_registry()
    types = {e["name"]: e for e in data["types"]}

    # Registry shape
    check("schema is 1", data["schema"] == 1)
    check("working set >= 15 types", len(types) >= 15)
    check("shipped registry validates clean", dr.validate(data) == [])

    # Every entry carries the first-class fields the project owner required.
    # v4 (Dec 26 2026): candidate entries are labeled candidate, never
    # published - the label must match the entry's actual status.
    for name, e in types.items():
        check(f"{name} has purpose", bool(e.get("created_for")))
        if e.get("status") == "candidate_unmeasured":
            check(f"{name} source labeled candidate", e.get("source", "").startswith("candidate"))
            check(f"{name} candidate states grading route",
                  e.get("grading_route") in ("emulation_simulation", "device_probe"))
        else:
            check(f"{name} source labeled published", e.get("source", "").startswith("published"))

    # Anatomy sums to bits for plain floats
    for name in ("fp64", "fp32", "fp16", "bf16", "fp8_e4m3", "fp8_e5m2", "fp4_e2m1"):
        a = types[name]["anatomy"]
        check(f"{name} anatomy sums", a["sign"] + a["exponent"] + a["mantissa"] == types[name]["bits"])

    # Published anchor facts
    check("bf16 is fp32-range: exp 8, mantissa 7",
          types["bf16"]["anatomy"]["exponent"] == 8 and types["bf16"]["anatomy"]["mantissa"] == 7)
    check("fp16 exp 5 mantissa 10",
          types["fp16"]["anatomy"]["exponent"] == 5 and types["fp16"]["anatomy"]["mantissa"] == 10)
    check("e4m3 favours precision over e5m2",
          types["fp8_e4m3"]["anatomy"]["mantissa"] > types["fp8_e5m2"]["anatomy"]["mantissa"]
          and types["fp8_e4m3"]["anatomy"]["exponent"] < types["fp8_e5m2"]["anatomy"]["exponent"])
    check("tf32 keeps fp32 exponent, storage 32",
          types["tf32"]["anatomy"]["exponent"] == 8 and types["tf32"]["anatomy"]["storage_bits"] == 32)
    check("complex_fp32 is 2x fp32 = 64 bits",
          types["complex_fp32"]["bits"] == 64 and types["complex_fp32"]["anatomy"]["component"] == "fp32")

    # Alias lookup (case-insensitive, incl. ROCm enum spellings from the file itself)
    check("alias double -> fp64", dr.lookup("double", data)["name"] == "fp64")
    check("alias ROC_R_16B -> bf16", dr.lookup("roc_r_16b", data)["name"] == "bf16")
    check("unknown type -> None", dr.lookup("fp128_nope", data) is None)

    # Purpose-driven substitution reasoning: range peers share exponent width
    check("bf16 range peers include fp32 and tf32, not fp16",
          set(dr.range_peers("bf16", data)) >= {"fp32", "tf32"}
          and "fp16" not in dr.range_peers("bf16", data))
    check("fp16 range peer is fp8_e5m2 (both exp 5)",
          "fp8_e5m2" in dr.range_peers("fp16", data))
    check("int type has no range peers", dr.range_peers("int8", data) == [])

    # CPU types (the project owner, Dec 12 05:56: throw CPU types in too)
    for cpu_name in ("fp80_x87", "fp128", "decimal32", "decimal64", "decimal128",
                     "avx512_fp16_vector", "cpu_bf16_dot_vector", "cpu_int8_vnni_vector",
                     "amx_tile_int8", "amx_tile_bf16"):
        check(f"cpu type present: {cpu_name}", cpu_name in types)
    check("fp80 anatomy sums 1+15+64=80",
          types["fp80_x87"]["anatomy"] == {"sign": 1, "exponent": 15, "mantissa": 64})
    check("fp128 anatomy sums 1+15+112=128",
          types["fp128"]["anatomy"]["mantissa"] == 112 and types["fp128"]["bits"] == 128)
    for dname, dbits in (("decimal32", 32), ("decimal64", 64), ("decimal128", 128)):
        a = types[dname]["anatomy"]
        check(f"{dname} decimal layout sums to {dbits}",
              a["sign"] + a["combination"] + a["trailing_significand"] == dbits
              and a["encoding"] == "decimal")
        check(f"{dname} has no binary range peers", dr.range_peers(dname, data) == [])
    check("avx512 fp16 vector is 32x fp16 = 512 bits",
          types["avx512_fp16_vector"]["anatomy"] == {"components": 32, "component": "fp16"})
    check("amx int8 tile is 1024x int8 = 8192 bits max",
          types["amx_tile_int8"]["anatomy"]["components"] * 8 == types["amx_tile_int8"]["bits"])
    check("alias __float128 -> fp128", dr.lookup("__float128", data)["name"] == "fp128")
    check("alias _Decimal64 -> decimal64", dr.lookup("_Decimal64", data)["name"] == "decimal64")
    bad4 = copy.deepcopy(data)
    for e in bad4["types"]:
        if e["name"] == "amx_tile_bf16":
            e["anatomy"]["components"] = 7
    check("composite size mismatch refused", dr.validate(bad4) != [])
    bad5 = copy.deepcopy(data)
    for e in bad5["types"]:
        if e["name"] == "decimal64":
            e["anatomy"]["trailing_significand"] = 99
    check("decimal layout mismatch refused", dr.validate(bad5) != [])

    # v2: every entry carries domain + fetched source URLs (+ hip_name where ROCm gives one)
    # v4: candidates are exempt from the fetched-URL rule until promotion;
    # their traceability is the candidate label plus the grading route.
    for name, e in types.items():
        check(f"{name} has domain", e.get("domain") in ("gpu", "cpu", "both"))
        if e.get("status") == "candidate_unmeasured":
            check(f"{name} candidate sources pending", isinstance(e.get("sources"), list))
        else:
            check(f"{name} has source urls",
                  isinstance(e.get("sources"), list) and e["sources"]
                  and all(s.get("label") and str(s.get("url", "")).startswith("http") for s in e["sources"]))
    check("registry grew to >= 39 types", len(types) >= 39)
    check("fp8_e4m3 hip_name", types["fp8_e4m3"].get("hip_name") == "__hip_fp8_e4m3")
    check("bf16 hip_name", types["bf16"].get("hip_name") == "bfloat16")

    # v2: AMD FNUZ FP8 variants (CDNA3: no inf, no signed zero, NaN as negative zero)
    for fnuz in ("fp8_e4m3_fnuz", "fp8_e5m2_fnuz"):
        check(f"fnuz present: {fnuz}", fnuz in types)
        a = types[fnuz]["anatomy"]
        check(f"{fnuz} anatomy sums", a["sign"] + a["exponent"] + a["mantissa"] == 8)
        check(f"{fnuz} states the FNUZ deal",
              "negative zero" in (types[fnuz].get("notes", "") + types[fnuz]["created_for"]))
    check("e4m3_fnuz hip_name", types["fp8_e4m3_fnuz"].get("hip_name") == "__hip_fp8_e4m3_fnuz")
    check("alias float8_e5m2_fnuz resolves", dr.lookup("float8_e5m2_fnuz", data)["name"] == "fp8_e5m2_fnuz")
    check("e4m3_fnuz is a range peer of e4m3 (both exp 4)",
          "fp8_e4m3" in dr.range_peers("fp8_e4m3_fnuz", data))

    # v2: FP6 element types (OCP MX encodings, no inf/NaN)
    for fp6, ex, ma in (("fp6_e3m2", 3, 2), ("fp6_e2m3", 2, 3)):
        check(f"fp6 present: {fp6}", fp6 in types)
        a = types[fp6]["anatomy"]
        check(f"{fp6} anatomy sums to 6", a["sign"] + a["exponent"] + a["mantissa"] == 6
              and a["exponent"] == ex and a["mantissa"] == ma)

    # v2: block-scaled formats (MX family + NVFP4)
    for bs, blk in (("mxfp8", 32), ("mxfp6", 32), ("mxfp4", 32), ("mxint8", 32), ("nvfp4", 16)):
        check(f"block-scaled present: {bs}", bs in types and types[bs]["kind"] == "block-scaled")
        a = types[bs]["anatomy"]
        check(f"{bs} block anatomy", a["block_size"] == blk and a["element_bits"] == types[bs]["bits"]
              and bool(a["scale_type"]))
    check("mxfp4 scale is E8M0", types["mxfp4"]["anatomy"]["scale_type"] == "E8M0")
    check("mxfp4 element is fp4_e2m1", types["mxfp4"]["anatomy"]["element"] == "fp4_e2m1")
    check("fp4_e2m1 no longer claims the mxfp4 alias",
          dr.lookup("mxfp4", data)["name"] == "mxfp4")
    check("block-scaled has no binary range peers", dr.range_peers("mxfp8", data) == [])
    bad6 = copy.deepcopy(data)
    for e in bad6["types"]:
        if e["name"] == "mxfp4":
            e["anatomy"]["block_size"] = 1
    check("block_size < 2 refused", dr.validate(bad6) != [])
    bad7 = copy.deepcopy(data)
    for e in bad7["types"]:
        if e["name"] == "nvfp4":
            e["sources"] = []
    check("empty sources refused", dr.validate(bad7) != [])
    bad8 = copy.deepcopy(data)
    for e in bad8["types"]:
        if e["name"] == "mxint8":
            e["domain"] = "everywhere"
    check("bad domain refused", dr.validate(bad8) != [])

    # v2: unsigned ints completed
    for un in ("uint16", "uint64"):
        check(f"unsigned present: {un}", un in types and types[un]["anatomy"]["signed"] is False)

    # Validation refuses broken registries (never a guess)
    bad = copy.deepcopy(data)
    bad["types"][0]["created_for"] = ""
    check("missing purpose refused", any("created_for" in e for e in dr.validate(bad)))
    bad2 = copy.deepcopy(data)
    bad2["types"][1]["anatomy"]["mantissa"] = 99
    check("anatomy/bits mismatch refused", dr.validate(bad2) != [])
    bad3 = copy.deepcopy(data)
    bad3["types"][2]["aliases"] = ["double"]
    check("alias collision refused", any("collision" in e for e in dr.validate(bad3)))

    # v3: ARM family (the project owner, Dec 12 2026 - the CPU family is no longer x86-only)
    ARM_TYPES = ("neon_int8_vector", "neon_fp16_vector", "neon_fp32_vector", "neon_fp64_vector",
                 "fp16_arm_alt", "arm_int8_dot_vector", "arm_bf16_dot_vector",
                 "sve_fp32_vector", "sve_fp64_vector", "sme_za_tile_fp32",
                 "mve_int8_vector", "mve_fp16_vector", "mve_fp32_vector")
    check("registry grew to >= 52 types", len(types) >= 52)
    for arm_name in ARM_TYPES:
        check(f"arm type present: {arm_name}", arm_name in types)
        e = types.get(arm_name, {})
        check(f"{arm_name} is a cpu type", e.get("domain") == "cpu")
        check(f"{arm_name} has no hip_name (non-ROCm row)", "hip_name" not in e)
        check(f"{arm_name} has fetched arm sources",
              any("arm.com" in s["url"] or "wikipedia" in s["url"] or "arxiv" in s["url"]
                  for s in e.get("sources", [])))
    # NEON views: fixed 128-bit composites over the register's element types
    for nn, comp, n in (("neon_int8_vector", "int8", 16), ("neon_fp16_vector", "fp16", 8),
                        ("neon_fp32_vector", "fp32", 4), ("neon_fp64_vector", "fp64", 2)):
        a = types[nn]["anatomy"]
        check(f"{nn} is {n}x {comp} = 128 bits",
              types[nn]["kind"] == "composite" and a["component"] == comp
              and a["components"] == n and types[nn]["bits"] == 128)
    check("alias float32x4_t -> neon_fp32_vector",
          dr.lookup("float32x4_t", data)["name"] == "neon_fp32_vector")
    check("alias int8x16_t -> neon_int8_vector",
          dr.lookup("int8x16_t", data)["name"] == "neon_int8_vector")
    # Historical Arm alternative half: same 1/5/10 layout, marked historical, no inf/NaN
    alt = types["fp16_arm_alt"]
    a = alt["anatomy"]
    check("fp16_arm_alt anatomy is 1+5+10=16", a["sign"] + a["exponent"] + a["mantissa"] == 16)
    check("fp16_arm_alt marked historical",
          "historical" in (alt.get("notes", "") + alt["created_for"] + alt["source"]).lower())
    check("fp16_arm_alt range peers include fp16 (both exp 5)",
          "fp16" in dr.range_peers("fp16_arm_alt", data))
    # Dot-product vectors: int8 into int32 lanes (FEAT_DotProd), bf16 into fp32 (FEAT_BF16)
    check("arm_int8_dot_vector is 16x int8",
          types["arm_int8_dot_vector"]["anatomy"] == {"component": "int8", "components": 16})
    check("arm_bf16_dot_vector is 8x bf16",
          types["arm_bf16_dot_vector"]["anatomy"] == {"component": "bf16", "components": 8})
    check("alias udot_sdot_vector -> arm_int8_dot_vector",
          dr.lookup("udot_sdot_vector", data)["name"] == "arm_int8_dot_vector")
    check("alias bfloat16x8_t -> arm_bf16_dot_vector",
          dr.lookup("bfloat16x8_t", data)["name"] == "arm_bf16_dot_vector")
    check("arm_bf16_dot_vector range peers include fp32 (bf16 component, exp 8)",
          "fp32" in dr.range_peers("arm_bf16_dot_vector", data))
    # SVE views: recorded at the 128-bit architectural minimum, length range stated
    for sn, comp, n in (("sve_fp32_vector", "fp32", 4), ("sve_fp64_vector", "fp64", 2)):
        a = types[sn]["anatomy"]
        check(f"{sn} minimum is {n}x {comp} = 128 bits",
              a["component"] == comp and a["components"] == n and types[sn]["bits"] == 128)
        check(f"{sn} states the 128..2048 length range",
              "2048" in str(a.get("vector_length_bits", "")))
    check("alias svfloat32_t -> sve_fp32_vector",
          dr.lookup("svfloat32_t", data)["name"] == "sve_fp32_vector")
    check("sve_fp32_vector range peers include bf16 (fp32 component, exp 8)",
          "bf16" in dr.range_peers("sve_fp32_vector", data))
    # SME ZA tile at minimum SVL: 64 fp32 elements = 2048 bits of ZA storage
    a = types["sme_za_tile_fp32"]["anatomy"]
    check("sme_za_tile_fp32 is 64x fp32 = 2048 bits at minimum SVL",
          a["component"] == "fp32" and a["components"] == 64
          and types["sme_za_tile_fp32"]["bits"] == 2048)
    check("alias za_tile_fp32 -> sme_za_tile_fp32",
          dr.lookup("za_tile_fp32", data)["name"] == "sme_za_tile_fp32")
    # Helium/MVE views: 128-bit composites reusing the FPU register file
    for mn, comp, n in (("mve_int8_vector", "int8", 16), ("mve_fp16_vector", "fp16", 8),
                        ("mve_fp32_vector", "fp32", 4)):
        a = types[mn]["anatomy"]
        check(f"{mn} is {n}x {comp} = 128 bits",
              a["component"] == comp and a["components"] == n and types[mn]["bits"] == 128)
    check("alias helium_int8_vector -> mve_int8_vector",
          dr.lookup("helium_int8_vector", data)["name"] == "mve_int8_vector")
    # v3: fp8 entries enriched (additive) with Arm's FEAT_FP8 sources
    for f8 in ("fp8_e4m3", "fp8_e5m2"):
        check(f"{f8} sources include Arm FP8 material",
              any("developer.arm.com" in s["url"] and "fp8" in s["url"] for s in types[f8]["sources"]))
    bad9 = copy.deepcopy(data)
    for e in bad9["types"]:
        if e["name"] == "sve_fp32_vector":
            e["sources"] = []
    check("arm entry with empty sources refused", dr.validate(bad9) != [])

    print(f"dtype_registry: {PASS} pass, {FAIL} fail")
    assert FAIL == 0, f"{FAIL} check(s) failed"


if __name__ == "__main__":
    try:
        test_dtype_registry_end_to_end()
    except AssertionError:
        sys.exit(1)
    sys.exit(0)
