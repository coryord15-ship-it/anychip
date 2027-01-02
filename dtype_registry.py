#!/usr/bin/env python3
"""dtype_registry.py - the AMD tools data-type registry (schema v1).

the project owner, Dec 12 2026: the capability table means the tool must know up front a
huge list of data types - and not just their names, but what each one was
CREATED FOR. Purpose is a first-class field: it is what lets the conductor
reason about substitutions (bf16 exists for ML range, so it can stand in for
fp32's range job, not fp16's precision job).

Registry lives in dtype_registry.json alongside this file. Entries are
extensible: a new type is an added row, not a redesign. Facts (anatomy,
origins) carry a per-entry published source string plus a `sources` list of
{label, url} pointing at the fetched documents (IEEE 754 summaries, OCP
OFP8 + MX specs, Wikipedia, community roundups, AMD ROCm docs), a `domain`
(gpu/cpu/both), and a `hip_name` where ROCm gives one. Block-scaled formats
(MXFP8/6/4, MXINT8, NVFP4) use kind "block-scaled": bits are the ELEMENT
bits, and the anatomy names the element type, block size and scale type.
The box-side harvest from HIP/rocBLAS/hipBLASLt header enums + Tensile
ProblemType tables extends and verifies rows; it does not change the schema.

Stdlib only.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PATH = os.path.join(HERE, "dtype_registry.json")


def _default_registry_path():
    if os.path.isfile(DEFAULT_PATH):
        return DEFAULT_PATH
    from data_files import data_path
    return str(data_path("dtype_registry.json"))


def load_registry(path=None):
    path = path or _default_registry_path()
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    errors = validate(data)
    if errors:
        raise ValueError("dtype registry invalid: " + "; ".join(errors))
    return data


def validate(data):
    """Return a list of schema errors (empty = valid). Never guesses."""
    errors = []
    if data.get("schema") != 1:
        errors.append("schema must be 1")
    types = data.get("types")
    if not isinstance(types, list) or not types:
        errors.append("types must be a non-empty list")
        return errors
    seen = {}
    for entry in types:
        name = entry.get("name")
        if not name:
            errors.append("entry missing name")
            continue
        for key in (name, *entry.get("aliases", [])):
            low = key.lower()
            if low in seen and seen[low] is not entry:
                errors.append(f"name/alias collision: {key}")
            seen[low] = entry
        if entry.get("status") == "candidate_unmeasured":
            # Candidate entries (registry v4, owner-ordered Dec 26 2026) are
            # not yet held to the published-entry rules below: their kinds
            # may be new, their sources unverified, their anatomy
            # provisional. What a candidate MUST carry instead is the
            # candidate markings themselves, a stated grading route, and
            # the purpose fields. Promotion to a published entry means
            # passing every published rule like any other entry.
            if entry.get("grading_route") not in ("emulation_simulation", "device_probe"):
                errors.append(f"{name}: candidate must state a grading_route")
            if not str(entry.get("source", "")).startswith("candidate"):
                errors.append(f"{name}: candidate source must be labeled candidate")
            if not isinstance(entry.get("bits"), int) or entry["bits"] <= 0:
                errors.append(f"{name}: bits must be a positive int")
            if not entry.get("created_for"):
                errors.append(f"{name}: created_for (purpose) is required")
            if not entry.get("typical_use"):
                errors.append(f"{name}: typical_use is required")
            continue
        if entry.get("kind") not in ("float", "int", "complex", "composite", "block-scaled"):
            errors.append(f"{name}: kind must be float/int/complex/composite/block-scaled")
        if entry.get("domain") not in ("gpu", "cpu", "both"):
            errors.append(f"{name}: domain must be gpu/cpu/both")
        srcs = entry.get("sources")
        if (not isinstance(srcs, list) or not srcs
                or any(not isinstance(s, dict) or not s.get("label")
                       or not str(s.get("url", "")).startswith("http") for s in srcs)):
            errors.append(f"{name}: sources must be a non-empty list of {{label, url}}")
        if not isinstance(entry.get("bits"), int) or entry["bits"] <= 0:
            errors.append(f"{name}: bits must be a positive int")
        if not entry.get("created_for"):
            errors.append(f"{name}: created_for (purpose) is required")
        if not entry.get("typical_use"):
            errors.append(f"{name}: typical_use is required")
        src = entry.get("source", "")
        if not src.startswith("published"):
            errors.append(f"{name}: source must be labeled published")
        anat = entry.get("anatomy", {})
        kind = entry.get("kind")
        if kind == "float" and anat.get("encoding") == "decimal":
            total = (anat.get("sign", 0) + anat.get("combination", 0)
                     + anat.get("trailing_significand", 0))
            if total != entry["bits"]:
                errors.append(
                    f"{name}: decimal sign+combination+trailing={total} != bits={entry['bits']}")
        elif kind == "composite":
            comp_name = anat.get("component")
            comp = next((t for t in types if t.get("name") == comp_name), None)
            if not isinstance(anat.get("components"), int) or anat["components"] < 2 or comp is None:
                errors.append(f"{name}: composite anatomy must name a known component type x>=2")
            elif anat["components"] * comp["bits"] != entry["bits"]:
                errors.append(
                    f"{name}: components x component bits != bits={entry['bits']}")
        elif kind == "block-scaled":
            if (not isinstance(anat.get("block_size"), int) or anat["block_size"] < 2
                    or not anat.get("scale_type")
                    or anat.get("element_bits") != entry["bits"] or not anat.get("element")):
                errors.append(
                    f"{name}: block-scaled anatomy must name its element type, a block_size >= 2, "
                    "a scale_type, and element_bits == bits")
        elif kind == "float":
            total = anat.get("sign", 0) + anat.get("exponent", 0) + anat.get("mantissa", 0)
            if total != entry["bits"]:
                # tf32-style formats state their storage width separately.
                if anat.get("storage_bits") != entry["bits"] or total >= entry["bits"]:
                    errors.append(
                        f"{name}: sign+exponent+mantissa={total} != bits={entry['bits']}")
        elif kind == "int":
            if "signed" not in anat:
                errors.append(f"{name}: int anatomy must state signed")
        elif kind == "complex":
            if anat.get("components") != 2 or "component" not in anat:
                errors.append(f"{name}: complex anatomy must name its component type x2")
    return errors


def _index(data):
    idx = {}
    for entry in data["types"]:
        for key in (entry["name"], *entry.get("aliases", [])):
            idx[key.lower()] = entry
    return idx


def lookup(name, data=None):
    """Resolve a canonical name or any alias (case-insensitive); None if absent."""
    if data is None:
        data = load_registry()
    return _index(data).get(str(name).lower())


def exponent_bits(entry):
    """Exponent width for floats; for complex, that of the component type."""
    if entry["kind"] == "float":
        if entry["anatomy"].get("encoding") == "decimal":
            return None  # decimal exponent is base-10, not a binary exponent width
        return entry["anatomy"]["exponent"]
    if entry["kind"] in ("complex", "composite"):
        comp = lookup(entry["anatomy"]["component"])
        if comp is None or comp["kind"] != "float":
            return None
        return comp["anatomy"].get("exponent")
    return None


def range_peers(name, data=None):
    """Types sharing the same exponent width - the ones that can do the same
    RANGE job. This is the substitution reasoning the purpose field enables:
    bf16 (exp 8) is a range peer of fp32/tf32, not of fp16 (exp 5)."""
    if data is None:
        data = load_registry()
    entry = lookup(name, data)
    if entry is None:
        return None
    exp = exponent_bits(entry)
    if exp is None:
        return []
    return [e["name"] for e in data["types"]
            if e["name"] != entry["name"] and exponent_bits(e) == exp]


if __name__ == "__main__":
    data = load_registry()
    print(f"dtype registry OK: {len(data['types'])} types, schema {data['schema']}")
    for e in data["types"]:
        print(f"  {e['name']:<14} {e['bits']:>3}b {e['kind']}")
