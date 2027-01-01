"""Counting-basis checks for the public matrix repo. DATA ONLY."""
from __future__ import annotations

COUNTING_BASIS = "tops_v1: instr/s x dense-equivalent MACs x 2"
MAC_TABLE_V1 = {
    "iu4_wmma": 8192,
    "iu8_wmma": 4096,
    "f16_wmma": 4096,
    "swmmac_16x16x32": 8192,
    "swmmac_iu4_16x16x64": 16384,
}
THROUGHPUT_KINDS = (
    "kernel_microbench",
    "library_gemm",
    "workload",
    "throughput",
)
THROUGHPUT_UNITS = ("TFLOPS", "TOPS", "GFLOPS", "GOPS", "tok/s")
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
    if record.get("kind") in THROUGHPUT_KINDS:
        return True
    if str(record.get("unit") or "") in THROUGHPUT_UNITS:
        return True
    if record.get("column") and record.get("cell_status") == "NATIVE":
        return True
    return False


def validate_throughput_record(record, *, path="record"):
    problems = []
    if not is_throughput_record(record):
        return problems
    if record.get("counting_basis") != COUNTING_BASIS:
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
