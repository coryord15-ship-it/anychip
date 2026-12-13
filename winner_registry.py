#!/usr/bin/env python3
"""winner_registry.py - sha256-keyed registry of proven hipBLASLt winners.

Item 7 of the AMD tools build. Migrates the Dec 11, 2026 verified record
(kernel_pick2.py VERIFIED + CONTROL, cross-checked field-by-field against
verify/expected.json) into a registry file where:

  * each entry is keyed by sha256 of its canonical identity
    (target, dtype, M, N, K) -- a lookup either lands on exactly the
    proven shape or misses; near shapes never silently match;
  * each entry carries its own sha256 integrity hash over its canonical
    content -- a hand-edited winner id, solution, or TF figure fails
    verification instead of quietly becoming the new record;
  * save() snapshots the previous file to <path>.prev, and rollback()
    restores that snapshot byte-for-byte (keeping the displaced file at
    <path>.rolled-away so rollback itself is reversible).

Provenance is kept per entry: measurement bases are labelled exactly as
in kernel_pick2 (Dec 11 sweep / sustained override / evening A/B), and
no speed claim is merged across sessions.

Stdlib only. Usage:
  winner_registry.py migrate --source <kernel_pick2.py> --expected <expected.json> --out winners.json
  winner_registry.py verify --registry winners.json
  winner_registry.py list   --registry winners.json
  winner_registry.py lookup --registry winners.json --shape 1024,2048,2048
  winner_registry.py rollback --registry winners.json

Exit codes: 0 ok, 1 bad input / io, 2 shape not in registry,
3 verification failed (integrity or cross-check mismatch).
"""
import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import sys

FORMAT = 1
TARGET = "gfx1201"
DTYPE = "FP16"


def _canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


def entry_key(target, dtype, shape):
    m, n, k = shape
    return hashlib.sha256(_canon({"target": target, "dtype": dtype,
                                  "M": m, "N": n, "K": k})).hexdigest()


def entry_hash(entry):
    body = {k: v for k, v in entry.items() if k != "hash"}
    return hashlib.sha256(_canon(body)).hexdigest()


def _load_module(path):
    spec = importlib.util.spec_from_file_location("kernel_pick2_src", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def migrate(source_path, expected_path):
    """Build the registry from kernel_pick2.py, cross-checked against
    expected.json. Returns (registry, problems). On any cross-check
    mismatch the registry is still returned but problems is non-empty
    and callers must refuse to write it."""
    mod = _load_module(source_path)
    expected = json.load(open(expected_path))
    problems = []

    exp_by_shape = {}
    for row in expected.get("shapes", []):
        exp_by_shape[(row["M"], row["N"], row["K"])] = row

    if set(exp_by_shape) != set(mod.VERIFIED):
        problems.append(
            f"shape sets differ: expected.json {sorted(exp_by_shape)} "
            f"vs kernel_pick2 VERIFIED {sorted(mod.VERIFIED)}")

    entries = {}
    for shape in sorted(mod.VERIFIED):
        rec = mod.VERIFIED[shape]
        exp = exp_by_shape.get(shape)
        if exp is not None:
            checks = [
                ("winner_id", rec["winner_id"], exp["winner_id_prefix"]),
                ("winner_sol", rec["winner_sol"], exp["solution"]),
                ("stock_tf", rec["stock_tf"], exp["stock_tf"]),
                ("best_tf", rec["best_tf"], exp["best_tf"]),
                ("override_tf", rec.get("override_tf"), exp.get("override_tf_reference")),
            ]
            for field, got, want in checks:
                if got != want:
                    problems.append(f"{shape} {field}: kernel_pick2 {got!r} != expected.json {want!r}")
        entry = {
            "shape": list(shape),
            "status": "BAD-PICK",
            "winner_id": rec["winner_id"],
            "winner_sol": rec["winner_sol"],
            "stock_id": rec.get("stock_id"),
            "stock_tf": rec["stock_tf"],
            "best_tf": rec["best_tf"],
            "override_tf": rec.get("override_tf"),
            "ab_evening": mod.AB.get(shape),
            "note": rec.get("note"),
            "source": "kernel_pick2.py VERIFIED (Dec 11, 2026 verified record), cross-checked vs verify/expected.json",
        }
        entry["hash"] = entry_hash(entry)
        entries[entry_key(TARGET, DTYPE, shape)] = entry

    cshape = tuple(mod.CONTROL)
    ab_c = mod.AB.get(cshape)
    control = {
        "shape": list(cshape),
        "status": "CONTROL-HEALTHY",
        "winner_id": (ab_c or {}).get("override_id"),
        "stock_tf": 157.0,
        "override_tf": 157.06,
        "ab_evening": ab_c,
        "note": "healthy control; override does not change this shape",
        "source": "kernel_pick2.py CONTROL (Dec 11, 2026 verified record)",
    }
    control["hash"] = entry_hash(control)
    exp_c = expected.get("control") or {}
    if exp_c:
        if tuple((exp_c.get("M"), exp_c.get("N"), exp_c.get("K"))) != cshape:
            problems.append(f"control shape: expected.json {exp_c} != kernel_pick2 CONTROL {cshape}")
        if control["winner_id"] and exp_c.get("winner_id_prefix") != control["winner_id"]:
            problems.append(f"control winner_id: kernel_pick2/AB {control['winner_id']!r} != expected.json {exp_c.get('winner_id_prefix')!r}")

    reg = {
        "format": FORMAT,
        "target": TARGET,
        "dtype": DTYPE,
        "source_files": [os.path.basename(source_path), os.path.basename(expected_path)],
        "entries": entries,
        "control": control,
        "control_key": entry_key(TARGET, DTYPE, cshape),
    }
    return reg, problems


def verify_registry(reg):
    """Return a list of integrity problems (empty = verified)."""
    problems = []
    if reg.get("format") != FORMAT:
        problems.append(f"format {reg.get('format')!r} != {FORMAT}")
    for key, entry in (reg.get("entries") or {}).items():
        shape = tuple(entry.get("shape") or ())
        if len(shape) != 3:
            problems.append(f"{key}: bad shape {entry.get('shape')!r}")
            continue
        if entry_key(reg.get("target"), reg.get("dtype"), shape) != key:
            problems.append(f"{key}: key does not match canonical identity for shape {shape}")
        if entry_hash(entry) != entry.get("hash"):
            problems.append(f"{key} (shape {shape}): integrity hash mismatch - entry content was altered")
    control = reg.get("control") or {}
    if control:
        if entry_hash(control) != control.get("hash"):
            problems.append("control: integrity hash mismatch - control content was altered")
        if tuple(control.get("shape") or ()) and \
                entry_key(reg.get("target"), reg.get("dtype"), tuple(control["shape"])) != reg.get("control_key"):
            problems.append("control: key does not match canonical identity")
    return problems


def lookup(reg, shape):
    """Exact-shape lookup by sha256 key. Returns the entry, the control
    record, or None. No fuzzy matching, ever."""
    key = entry_key(reg.get("target", TARGET), reg.get("dtype", DTYPE), tuple(shape))
    if key in (reg.get("entries") or {}):
        return reg["entries"][key]
    if key == reg.get("control_key"):
        return reg.get("control")
    return None


def save(reg, path):
    """Write the registry, snapshotting any previous file to <path>.prev."""
    problems = verify_registry(reg)
    if problems:
        raise ValueError("refusing to save an unverified registry: " + "; ".join(problems))
    if os.path.isfile(path):
        shutil.copyfile(path, path + ".prev")
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(reg, f, indent=1, sort_keys=True)
        f.write("\n")
    os.replace(tmp, path)


def load(path):
    with open(path) as f:
        return json.load(f)


def rollback(path):
    """Restore <path>.prev byte-for-byte. The displaced current file is
    kept at <path>.rolled-away. Returns False when no snapshot exists."""
    prev = path + ".prev"
    if not os.path.isfile(prev):
        return False
    if os.path.isfile(path):
        shutil.copyfile(path, path + ".rolled-away")
    shutil.copyfile(prev, path)
    return True


def main():
    ap = argparse.ArgumentParser(description="sha256-keyed winner registry")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("migrate"); p.add_argument("--source", required=True)
    p.add_argument("--expected", required=True); p.add_argument("--out", required=True)
    for name in ("verify", "list", "rollback"):
        p = sub.add_parser(name); p.add_argument("--registry", required=True)
    p = sub.add_parser("lookup"); p.add_argument("--registry", required=True)
    p.add_argument("--shape", required=True)
    a = ap.parse_args()

    if a.cmd == "migrate":
        reg, problems = migrate(a.source, a.expected)
        if problems:
            print("MIGRATION CROSS-CHECK FAILED - registry NOT written:")
            for p_ in problems:
                print("  " + p_)
            return 3
        save(reg, a.out)
        print(f"registry written: {a.out} ({len(reg['entries'])} winner entries + 1 control, "
              f"target {reg['target']}, dtype {reg['dtype']}, all cross-checks passed)")
        return 0

    if a.cmd == "rollback":
        if rollback(a.registry):
            reg = load(a.registry)
            problems = verify_registry(reg)
            print(f"rolled back to snapshot: {a.registry} ({len(reg.get('entries', {}))} entries, "
                  f"verify {'OK' if not problems else 'FAILED: ' + '; '.join(problems)})")
            return 0 if not problems else 3
        print(f"no snapshot to roll back to: {a.registry}.prev missing", file=sys.stderr)
        return 1

    try:
        reg = load(a.registry)
    except Exception as e:
        print(f"cannot load registry {a.registry}: {e}", file=sys.stderr)
        return 1

    if a.cmd == "verify":
        problems = verify_registry(reg)
        if problems:
            print("REGISTRY VERIFICATION FAILED:")
            for p_ in problems:
                print("  " + p_)
            return 3
        print(f"registry OK: {len(reg['entries'])} winner entries + control, "
              f"every key and integrity hash verified")
        return 0
    if a.cmd == "list":
        for key in sorted(reg["entries"], key=lambda k: reg["entries"][k]["shape"]):
            e = reg["entries"][key]
            m, n, k = e["shape"]
            print(f"{key[:12]}.. M={m} N={n} K={k} winner {e['winner_id']} sol {e['winner_sol']} "
                  f"stock {e['stock_tf']} -> best {e['best_tf']} TF")
        c = reg["control"]
        m, n, k = c["shape"]
        print(f"{reg['control_key'][:12]}.. M={m} N={n} K={k} CONTROL-HEALTHY winner {c['winner_id']}")
        return 0
    if a.cmd == "lookup":
        try:
            shape = tuple(int(x) for x in a.shape.split(","))
            assert len(shape) == 3
        except Exception:
            print(f"bad shape: {a.shape!r}", file=sys.stderr)
            return 1
        hit = lookup(reg, shape)
        if hit is None:
            print(f"shape {shape} not in registry - no proven winner, no claim made")
            return 2
        print(json.dumps(hit, indent=1))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
