#!/usr/bin/env python3
"""type_sweep.py - component 3 of the type-design kit (Dec 12, 2026).

Ranks candidate float layouts against the published dtype_registry
incumbents on the same values, using format_simulator.simulate() for
every entry, so candidates and incumbents are measured identically.
The anchor is the original values; no device claim is made - this is
CPU-side simulation only, like the rest of the kit.

Ranking:
  - Primary rank is by rms_error ascending (the simulator's RMS error
    vs the original values). Ties break by fewer bits_per_element,
    then by name, so the order is fully deterministic.
  - error_per_bit = rms_error / bits_per_element is reported for
    every ranked entry as an efficiency figure, not used as the
    primary rank (dividing by bits would reward spending bits).
  - Entries whose rms_error is None (no finite value produced a
    finite simulated value - e.g. everything overflowed to inf) are
    UNRANKED: they sort last, carry rank=None, and are never declared
    a winner. Overflow/underflow counts ride along on every row so a
    low RMS bought by overflowing values is visible, never hidden.
  - pareto: an entry is Pareto-optimal when no other ranked entry has
    both bits <= its bits and rms_error <= its rms_error, with at
    least one of the two strict. The Pareto set is the honest
    error-vs-size frontier.
  - vs_incumbent: for a candidate, the best (lowest-rms) ranked
    registry incumbent at the same bit width, if any, and whether the
    candidate beats it (strictly lower rms_error). None when there is
    no same-width incumbent or either side is unranked - never guessed.

House candidates come from a SEPARATE experimental file via
format_simulator.load_candidates; the published registry is read
only (for incumbents) and never written.

Extensions (same component; the ranking core above is unchanged):
  - Rows also carry the spec that produced them, its TRUE bits per
    value (scale cost included), rel_rms_error, snr_db and
    exact_fraction. Ranking stays by rms_error (on one tensor the
    relative-RMS order is identical - same anchor); the Pareto
    frontier and tie-breaks use true bits per value.
  - run_sweep accepts any format_simulator spec kind (float layouts,
    per-tensor int quantization, block-scaled formats) for candidates,
    and incumbent_specs for registry incumbents that are not plain
    floats (int8/int4 quantization, MXFP4, MXINT8 - built from the
    registry's own anatomy by brief_incumbents()).
  - build_candidate_space() generates the brief's candidate space:
    every float layout at widths 4/6/8/16, per-tensor ints at 4/8,
    and block formats (blocks 16/32/64 x e8m0/fp8_e4m3/fp16/fp32
    scales) on the best 8-bit and 4-bit float elements, picked by
    measured RMS on a sample of the tensor.
  - write_house_type() records the winning candidate into
    house_types.json - ONLY when explicitly called (the CLI's --house
    flag). dtype_registry.json is never written by this kit.

Stdlib only. Deterministic: same input -> same output dict.
"""
import datetime
import json
import os
import sys

import dtype_registry
import format_simulator as fs
import type_profiler

HERE = os.path.dirname(os.path.abspath(__file__))
HOUSE_TYPES_PATH = os.path.join(HERE, "house_types.json")


def _row(name, source, sim, spec=None):
    rms = sim["rms_error"]
    bits = sim["bits_per_element"]
    row = {
        "name": name,
        "source": source,
        "bits_per_element": bits,
        "bits_per_value": sim.get("bits_per_value", float(bits)),
        "rms_error": rms,
        "rel_rms_error": sim.get("rel_rms_error"),
        "snr_db": sim.get("snr_db"),
        "exact_fraction": sim.get("exact_fraction"),
        "mean_abs_error": sim["mean_abs_error"],
        "max_abs_error": sim["max_abs_error"],
        "max_rel_error": sim["max_rel_error"],
        "error_per_bit": (rms / bits) if rms is not None else None,
        "exact_count": sim["exact_count"],
        "overflow_count": sim["overflow_count"],
        "underflow_to_zero_count": sim["underflow_to_zero_count"],
        "subnormal_count": sim["subnormal_count"],
        "finite_count": sim["finite_count"],
        "rank": None,
        "pareto": False,
        "vs_incumbent": None,
    }
    if spec is not None:
        row["spec"] = spec
    return row


def _rank(rows):
    """Assign ranks in place: ranked rows first (rms, true bits, name),
    unranked (rms None) last by (bits, name) with rank=None. Also
    flags the Pareto frontier among ranked rows, on true bits."""
    ranked = sorted((r for r in rows if r["rms_error"] is not None),
                    key=lambda r: (r["rms_error"], r["bits_per_value"], r["name"]))
    unranked = sorted((r for r in rows if r["rms_error"] is None),
                      key=lambda r: (r["bits_per_value"], r["name"]))
    for i, row in enumerate(ranked, 1):
        row["rank"] = i
    for row in ranked:
        row["pareto"] = not any(
            other is not row
            and other["bits_per_value"] <= row["bits_per_value"]
            and other["rms_error"] <= row["rms_error"]
            and (other["bits_per_value"] < row["bits_per_value"]
                 or other["rms_error"] < row["rms_error"])
            for other in ranked)
    return ranked + unranked


def run_sweep(values, candidates, incumbent_names=(), incumbent_specs=()):
    """Run the sweep. `candidates` is a list of spec dicts (see
    format_simulator: float layouts, int quantization, block-scaled);
    `incumbent_names` names published registry binary-float types to
    include as incumbents, and `incumbent_specs` carries registry
    incumbents that are not plain floats. Returns a dict with the
    tensor profile, the ranked rows, and the Pareto names."""
    vals = [float(v) for v in values]
    if not vals:
        raise ValueError("sweep needs at least one value")
    if not candidates and not incumbent_names and not incumbent_specs:
        raise ValueError("sweep needs at least one candidate or incumbent")
    rows = []
    seen = set()
    for cand in candidates or []:
        errors = fs.validate_spec(cand)
        if errors:
            raise ValueError(
                f"candidate {cand.get('name')!r} invalid: " + "; ".join(errors))
        if cand["name"] in seen:
            raise ValueError(f"duplicate name in sweep: {cand['name']}")
        seen.add(cand["name"])
        rows.append(_row(cand["name"], "candidate",
                         fs.simulate_spec(vals, cand), cand))
    for name in incumbent_names or []:
        cand = fs.candidate_from_registry(name)  # raises on non-float/absent
        if cand["name"] in seen:
            raise ValueError(f"duplicate name in sweep: {cand['name']}")
        seen.add(cand["name"])
        rows.append(_row(cand["name"], "registry",
                         fs.simulate_spec(vals, cand), cand))
    for spec in incumbent_specs or []:
        errors = fs.validate_spec(spec)
        if errors:
            raise ValueError(
                f"incumbent {spec.get('name')!r} invalid: " + "; ".join(errors))
        if spec["name"] in seen:
            raise ValueError(f"duplicate name in sweep: {spec['name']}")
        seen.add(spec["name"])
        rows.append(_row(spec["name"], "registry",
                         fs.simulate_spec(vals, spec), spec))
    rows = _rank(rows)
    incumbents = [r for r in rows if r["source"] == "registry"]
    for row in rows:
        if row["source"] != "candidate":
            continue
        same_width = [r for r in incumbents
                      if r["bits_per_element"] == row["bits_per_element"]
                      and r["rms_error"] is not None]
        if same_width and row["rms_error"] is not None:
            best = min(same_width, key=lambda r: (r["rms_error"], r["name"]))
            row["vs_incumbent"] = {
                "incumbent": best["name"],
                "incumbent_rms_error": best["rms_error"],
                "beats_incumbent": row["rms_error"] < best["rms_error"],
            }
    return {
        "profile": type_profiler.profile(vals),
        "count": len(vals),
        "results": rows,
        "pareto": [r["name"] for r in rows if r["pareto"]],
        "winner": rows[0]["name"] if rows and rows[0]["rank"] == 1 else None,
    }


def default_incumbent_names(data=None):
    """Published registry binary-float types the simulator can build
    AND validate a candidate from (decimal/complex/int/block-scaled
    rows, and layouts over the simulator's 64-bit cap such as the
    80-bit extended format, are skipped by construction, never by
    guessing)."""
    if data is None:
        data = dtype_registry.load_registry()
    names = []
    for entry in data["types"]:
        try:
            cand = fs.candidate_from_registry(entry["name"], data)
        except ValueError:
            continue
        if fs.validate_candidate(cand):
            continue  # e.g. an 80-bit layout over the simulator's 64-bit cap
        names.append(entry["name"])
    return names


def brief_incumbents(data=None):
    """The baseline set every candidate must beat to look good: the
    registry float layouts fp32/fp16/bf16/fp8_e4m3/fp8_e5m2 (by name),
    per-tensor int8/int4 quantization, and the MX block formats MXFP4
    and MXINT8 built from the registry's own anatomy. Returns
    (incumbent_names, incumbent_specs). Raises if the registry anatomy
    disagrees with what is built here - never a silent guess."""
    names = ["fp32", "fp16", "bf16", "fp8_e4m3", "fp8_e5m2"]
    specs = [
        {"kind": "int", "name": "int8", "bits": 8, "signed": True},
        {"kind": "int", "name": "int4", "bits": 4, "signed": True},
    ]
    for block_name, elem in (("mxfp4", None), ("mxint8", None)):
        entry = dtype_registry.lookup(block_name, data)
        if entry is None or entry.get("kind") != "block-scaled":
            raise ValueError(f"registry has no block-scaled {block_name}")
        anat = entry["anatomy"]
        if anat.get("scale_type") != "E8M0":
            raise ValueError(f"{block_name}: expected an E8M0 scale in the registry")
        if block_name == "mxfp4":
            elem = fs.candidate_from_registry(anat["element"], data)
        else:
            elem_entry = dtype_registry.lookup(anat["element"], data)
            if elem_entry is None or elem_entry.get("kind") != "int":
                raise ValueError(f"{block_name}: element is not a registry int type")
            elem = {"kind": "int", "name": anat["element"],
                    "bits": elem_entry["bits"],
                    "signed": elem_entry["anatomy"]["signed"]}
        if anat.get("element_bits") != (elem.get("bits") if elem.get("kind") == "int"
                                        else fs.bits_per_element(elem)):
            raise ValueError(f"{block_name}: registry element_bits disagree with the element")
        specs.append({"kind": "block", "name": block_name, "element": elem,
                      "block_size": anat["block_size"], "scale": "e8m0"})
    return names, specs


def build_candidate_space(values, sample_limit=16384):
    """The brief's candidate space for a tensor. Phase 1 measures every
    float layout at widths 4/6/8/16 on an evenly spaced sample (the
    full tensor when it fits) and picks the best 8-bit and 4-bit
    elements by RMS error; phase 2 builds block formats on those two
    elements (blocks 16/32/64 x e8m0/fp8_e4m3/fp16/fp32 scales).
    Per-tensor ints at 4/8 ride along. Returns {"candidates": [...],
    "selection": {...}} - the selection is disclosed, never hidden."""
    vals = [float(v) for v in values]
    if not vals:
        raise ValueError("candidate space needs at least one value")
    if len(vals) > sample_limit:
        step = len(vals) / sample_limit
        sample = [vals[int(i * step)] for i in range(sample_limit)]
    else:
        sample = vals
    floats = []
    for width in (4, 6, 8, 16):
        for exp in range(1, width - 1):
            mant = width - 1 - exp
            if mant < 0:
                continue
            floats.append({"name": f"f{width}_e{exp}m{mant}",
                           "exponent": exp, "mantissa": mant})
    scored = {}
    for cand in floats:
        scored[cand["name"]] = fs.simulate_spec(sample, cand)["rms_error"]
    best = {}
    for width in (8, 4):
        pool = [c for c in floats
                if c["exponent"] + c["mantissa"] + 1 == width
                and scored[c["name"]] is not None]
        if not pool:
            raise ValueError(f"no finite-scoring {width}-bit float element")
        best[width] = min(pool, key=lambda c: (scored[c["name"]], c["name"]))
    candidates = list(floats)
    candidates.append({"kind": "int", "name": "quant_int8", "bits": 8, "signed": True})
    candidates.append({"kind": "int", "name": "quant_int4", "bits": 4, "signed": True})
    for width in (8, 4):
        elem = best[width]
        elem_spec = {"name": elem["name"], "exponent": elem["exponent"],
                     "mantissa": elem["mantissa"]}
        for bs in (16, 32, 64):
            for scale in ("e8m0", "fp8_e4m3", "fp16", "fp32"):
                candidates.append({
                    "kind": "block",
                    "name": f"blk_{elem['name']}_b{bs}_{scale}",
                    "element": elem_spec, "block_size": bs, "scale": scale})
    return {"candidates": candidates,
            "selection": {"sample_count": len(sample),
                          "best_8bit_element": best[8]["name"],
                          "best_4bit_element": best[4]["name"]}}


def load_house_types(path=HOUSE_TYPES_PATH):
    """Load house types from the experimental file, validating every
    entry as a spec. The published registry is never read as house
    types and never written."""
    with open(path, "r", encoding="utf-8") as fh:
        obj = json.load(fh)
    entries = obj.get("candidates") if isinstance(obj, dict) else obj
    if not isinstance(entries, list) or not entries:
        raise ValueError("house types file must hold a non-empty candidates list")
    for entry in entries:
        errors = fs.validate_spec(entry)
        if errors:
            raise ValueError(
                f"house type {entry.get('name')!r} invalid: " + "; ".join(errors))
    names = [e["name"] for e in entries]
    if len(set(names)) != len(names):
        raise ValueError("duplicate house type names")
    return entries


def write_house_type(result, path=HOUSE_TYPES_PATH, dataset_note=""):
    """Record the sweep's top candidate as a house type. EXPLICIT CALL
    ONLY (the CLI reaches here only behind --house). Top candidate =
    the Pareto-frontier candidate with the fewest true bits per value
    (ties: lowest RMS error, then name) - the cheapest format that
    nothing in the sweep strictly dominates. The entry carries its
    full spec, its measured scores, and the status line
    'experimental - house type, not published'."""
    pool = [r for r in result["results"]
            if r["source"] == "candidate" and r["pareto"] and r["rank"] is not None]
    if not pool:
        raise ValueError("sweep produced no Pareto candidate to record")
    top = min(pool, key=lambda r: (r["bits_per_value"], r["rms_error"], r["name"]))
    entry = dict(top["spec"])
    entry["status"] = "experimental — house type, not published"
    entry["selection"] = ("Pareto-frontier candidate with the fewest true "
                          "bits per value (ties: lowest RMS error)")
    entry["scores"] = {
        "rms_error": top["rms_error"],
        "rel_rms_error": top["rel_rms_error"],
        "snr_db": top["snr_db"],
        "exact_fraction": top["exact_fraction"],
        "bits_per_value": top["bits_per_value"],
        "overflow_count": top["overflow_count"],
        "tensor_values": result["count"],
    }
    entry["dataset"] = dataset_note
    entry["recorded"] = datetime.date.today().isoformat()
    entries = []
    if os.path.exists(path):
        entries = load_house_types(path)
        if any(e["name"] == entry["name"] for e in entries):
            raise ValueError(f"house type {entry['name']!r} already recorded in {path}")
    entries.append(entry)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"candidates": entries,
                   "note": "House types are experimental and NOT published. "
                           "Written only by type_sweep.write_house_type "
                           "(CLI --house). The published registry "
                           "(dtype_registry.json) is a different file and "
                           "is never written by this kit."},
                  fh, indent=2)
    return entry


def _load_values(path):
    if path.lower().endswith(".json"):
        with open(path, "r", encoding="utf-8") as fh:
            obj = json.load(fh)
        values = obj.get("values") if isinstance(obj, dict) else obj
        return [float(v) for v in values]
    return [float(v) for v in type_profiler.load_tensor(path)]


def _load_specs(path):
    with open(path, "r", encoding="utf-8") as fh:
        obj = json.load(fh)
    entries = obj.get("candidates") if isinstance(obj, dict) else obj
    if not isinstance(entries, list) or not entries:
        raise ValueError("expected a non-empty list of specs or {\"candidates\": [...]}")
    for entry in entries:
        errors = fs.validate_spec(entry)
        if errors:
            raise ValueError(
                f"spec {entry.get('name')!r} invalid: " + "; ".join(errors))
    return entries


def _print_table(result):
    def fnum(v, fmt="%.6g"):
        return "-" if v is None else (fmt % v)
    print(f"{'rank':>4} {'name':<30} {'src':<9} {'bits/val':>8} {'rms':>11} "
          f"{'rel_rms':>10} {'snr_db':>8} {'exact%':>7} {'ovf':>6} pareto")
    for r in result["results"]:
        snr = r["snr_db"]
        snr_s = "inf" if snr == float("inf") else fnum(snr, "%.2f")
        print(f"{r['rank'] if r['rank'] is not None else '-':>4} "
              f"{r['name']:<30} {r['source']:<9} {r['bits_per_value']:>8.3f} "
              f"{fnum(r['rms_error'], '%.6g'):>11} {fnum(r['rel_rms_error'], '%.3e'):>10} "
              f"{snr_s:>8} "
              f"{fnum(r['exact_fraction'] * 100 if r['exact_fraction'] is not None else None, '%.2f'):>7} "
              f"{r['overflow_count']:>6} {'*' if r['pareto'] else ''}")
    print(f"winner: {result['winner']}   pareto: {', '.join(result['pareto'])}")


if __name__ == "__main__":
    argv = sys.argv[1:]
    args = [a for a in argv if not a.startswith("--")]
    inc = None
    json_out = None
    house = False
    house_note = ""
    for a in argv:
        if a.startswith("--incumbents="):
            inc = [s for s in a.split("=", 1)[1].split(",") if s]
        elif a.startswith("--json="):
            json_out = a.split("=", 1)[1]
        elif a == "--house":
            house = True
        elif a.startswith("--house-note="):
            house_note = a.split("=", 1)[1]
    if len(args) not in (1, 2):
        print("usage: type_sweep.py <values.json|.npy|.bin> [candidates.json] "
              "[--incumbents=fp16,bf16] [--json=report.json] [--house] "
              "[--house-note='...']", file=sys.stderr)
        raise SystemExit(2)
    values = _load_values(args[0])
    if len(args) == 2:
        candidates = _load_specs(args[1])
        selection = None
    else:
        space = build_candidate_space(values)
        candidates = space["candidates"]
        selection = space["selection"]
    if inc is None:
        inc_names, inc_specs = brief_incumbents()
    else:
        inc_names, inc_specs = inc, ()
    result = run_sweep(values, candidates, inc_names, inc_specs)
    if selection is not None:
        result["selection"] = selection
    _print_table(result)
    if json_out:
        with open(json_out, "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2)
        print(f"wrote {json_out}")
    if house:
        entry = write_house_type(
            result, dataset_note=house_note or f"sweep over {args[0]}")
        print(f"house type recorded in {HOUSE_TYPES_PATH}: {entry['name']} "
              f"({entry['status']})")
