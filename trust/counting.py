"""Versioned throughput counting basis.

Every throughput record states counting_basis tops_v1, the
per-instruction dense-equivalent MAC table, an sclk stamp, and the
full boundary set. A submission or matrix cell without them fails
validation.
"""
from __future__ import annotations

COUNTING_BASIS_ID = "tops_v1"
COUNTING_BASIS = "tops_v1: instr/s x dense-equivalent MACs x 2"
MAC_TABLE_V1 = {
    "iu4_wmma": 8192,
    "iu8_wmma": 4096,
    "f16_wmma": 4096,
    "swmmac_16x16x32": 8192,
    "swmmac_iu4_16x16x64": 16384,
}
MAC_TABLE_NOTES = {
    "iu4_wmma": "dense-equivalent tile span",
    "iu8_wmma": "dense-equivalent tile span",
    "f16_wmma": "dense-equivalent tile span",
    "swmmac_16x16x32": "effective",
    "swmmac_iu4_16x16x64": "effective",
}
THROUGHPUT_KINDS = (
    "kernel_microbench",
    "library_gemm",
    "workload",
    "throughput",
)
THROUGHPUT_UNITS = (
    "TFLOPS",
    "TOPS",
    "GFLOPS",
    "GOPS",
    "tok/s",
)
BOUNDARY_FIELDS = (
    "device",
    "driver",
    "rocm",
    "clang",
    "os",
    "stack_pin",
    "tool_version",
    "tool_commit",
    "sclk_stamp",
    "date",
)


def mac_table():
    return dict(MAC_TABLE_V1)


def counting_basis_block():
    return {
        "counting_basis": COUNTING_BASIS,
        "counting_basis_id": COUNTING_BASIS_ID,
        "mac_table": mac_table(),
        "mac_table_notes": dict(MAC_TABLE_NOTES),
    }


def is_throughput_record(record):
    if not isinstance(record, dict):
        return False
    measured = record.get("measured")
    if measured is None:
        measured = record.get("value")
    if measured is None:
        return False
    try:
        float(measured)
    except (TypeError, ValueError):
        return False
    kind = record.get("kind")
    if kind in THROUGHPUT_KINDS:
        return True
    unit = str(record.get("unit") or "")
    if unit in THROUGHPUT_UNITS:
        return True
    if record.get("column") and record.get("cell_status") == "NATIVE":
        return True
    return False


def stamp_throughput_record(record, *, sclk_stamp, boundary):
    """Attach counting basis, sclk, and boundary to a throughput record."""
    rec = dict(record)
    if not is_throughput_record(rec):
        return rec
    rec.setdefault("counting_basis", COUNTING_BASIS)
    rec.setdefault("counting_basis_id", COUNTING_BASIS_ID)
    rec.setdefault("mac_table", mac_table())
    if "sclk_stamp" not in rec:
        rec["sclk_stamp"] = sclk_stamp
    if not rec.get("boundary"):
        rec["boundary"] = dict(boundary or {})
    return rec


def validate_throughput_record(record, *, path="record"):
    problems = []
    if not is_throughput_record(record):
        return problems
    basis = record.get("counting_basis")
    if basis != COUNTING_BASIS:
        problems.append(
            f"{path}: counting_basis must be {COUNTING_BASIS!r}")
    table = record.get("mac_table")
    if not isinstance(table, dict):
        problems.append(f"{path}: mac_table missing")
    else:
        for key, expected in MAC_TABLE_V1.items():
            if table.get(key) != expected:
                problems.append(
                    f"{path}: mac_table.{key} must be {expected}")
    if "sclk_stamp" not in record:
        problems.append(f"{path}: sclk_stamp missing")
    boundary = record.get("boundary")
    if not isinstance(boundary, dict):
        problems.append(f"{path}: boundary missing")
    else:
        for field in BOUNDARY_FIELDS:
            if field not in boundary:
                problems.append(f"{path}: boundary.{field} missing")
    return problems


def validate_throughput_records(records):
    problems = []
    for i, record in enumerate(records or []):
        problems.extend(
            validate_throughput_record(record, path=f"records[{i}]"))
    return problems
