"""Full measurement grid: processor x format x input set x backend.

Every combination is planned. A combination that cannot run yet still
receives a terminal status. Nothing is dropped from the plan.
"""
from __future__ import annotations

PROCESSORS = (
    {"id": "gfx1201", "class": "dgpu", "name": "RX 9070 XT", "vendor": "amd"},
    {"id": "gfx1010", "class": "dgpu", "name": "RX 5700 XT", "vendor": "amd"},
    {"id": "gfx1036", "class": "igpu", "name": "Ryzen iGPU", "vendor": "amd"},
    {"id": "cpu-9900x3d", "class": "cpu", "name": "Ryzen 9 9900X3D", "vendor": "amd"},
)

INPUT_SETS = (
    "uniform",
    "normal",
    "zeros",
    "ones",
    "heavy-tail",
    "outliers",
    "denormal",
    "nan-inf",
    "real-tensor",
)

BACKENDS = (
    "torch",
    "hipblaslt",
    "rocblas",
    "triton",
    "vulkan-radv",
    "ggml",
    "torch-cpu",
    "numpy-openblas",
    "onednn",
    "aocl-blis",
    "cublas",
    "onemkl",
)

TERMINAL = (
    "measured",
    "emulated",
    "computed",
    "needs-emulation",
    "needs-executor",
    "not-applicable",
    "impossible",
    "blocked-env",
    "failed",
    "needs-input",
    "wall",
    "noise",
    "suspect",
)
COVERED = ("measured",)

GPU_BACKENDS = frozenset({
    "torch", "hipblaslt", "rocblas", "triton", "vulkan-radv", "ggml", "cublas",
})
CPU_BACKENDS = frozenset({
    "torch-cpu", "numpy-openblas", "onednn", "aocl-blis", "onemkl", "ggml",
})
ISA_PREFIXES = ("amx_", "avx512_", "arm_", "neon_", "sve_", "sme_", "mve_", "cpu_")


def cpu_flags(text=None):
    if text is None:
        try:
            text = open("/proc/cpuinfo", encoding="utf-8").read().lower()
        except OSError:
            text = ""
    flags = set()
    for line in str(text).lower().splitlines():
        if line.startswith("flags") or line.startswith("features"):
            flags.update(line.split(":", 1)[-1].split())
    return flags


def isa_supported(fmt, flags):
    name = str(fmt or "")
    if name.startswith("amx_"):
        return any(flag.startswith("amx") for flag in flags), "an AMX CPU flag"
    if name.startswith("avx512_"):
        return "avx512f" in flags, "the avx512f CPU flag"
    if name.startswith(("arm_", "neon_", "sve_", "sme_", "mve_")):
        return bool(flags & {"asimd", "neon", "sve", "sme"}), "an ARM SIMD CPU flag"
    return True, None


def backend_applies(processor, backend):
    klass = (processor or {}).get("class")
    vendor = (processor or {}).get("vendor")
    if backend == "cublas" and vendor != "nvidia":
        return False
    if backend == "onemkl" and vendor != "intel":
        return False
    if klass == "cpu":
        return backend in CPU_BACKENDS
    if klass in ("dgpu", "igpu"):
        return backend in GPU_BACKENDS
    return False


def registry_formats():
    import dtype_registry
    from questions.rules import is_gemm_type
    names = []
    for entry in dtype_registry.load_registry()["types"]:
        if is_gemm_type(entry):
            names.append(entry["name"])
    return names


def classify(processor, fmt, inputs, backend, flags):
    if not backend_applies(processor, backend):
        return "not-applicable", f"{backend} does not run on {processor['id']}", "not-applicable"
    if inputs == "nan-inf" and backend not in ("torch", "torch-cpu", "hipblaslt", "rocblas"):
        return "not-applicable", "NaN/Inf checks run on the native lane only", "not-applicable"
    if inputs == "real-tensor":
        return (
            "needs-executor",
            "real tensors are referenced by path+sha256 and are not committed",
            "needs-executor",
        )
    isa = str(fmt).startswith(ISA_PREFIXES)
    if processor.get("class") == "cpu":
        if isa:
            ok, why = isa_supported(fmt, flags)
            if not ok:
                return "not-applicable", f"{fmt} needs {why}", "not-applicable"
        if backend in ("torch-cpu", "numpy-openblas", "onednn"):
            return "needs-executor", f"{backend} CPU lane is available to run", "native"
        return "needs-executor", f"{backend} CPU executor is not built yet", "needs-executor"
    if isa:
        return "not-applicable", f"{fmt} is a CPU ISA format on {processor['id']}", "not-applicable"
    if processor.get("id") == "gfx1010" and backend in ("torch", "hipblaslt", "rocblas"):
        return "needs-executor", "gfx1010 needs the user-provided BLAS prefix", "built"
    if backend == "torch":
        return "needs-executor", "torch lane is planned", "native"
    return "needs-executor", f"{backend} executor is not built yet", "needs-executor"


def plan_grid(*, processors=None, formats=None, input_sets=None, backends=None,
              cpu_flag_text=None):
    processors = list(processors or PROCESSORS)
    formats = list(formats or registry_formats())
    input_sets = list(input_sets or INPUT_SETS)
    backends = list(backends or BACKENDS)
    flags = cpu_flags(cpu_flag_text)
    cells = []
    for processor in processors:
        for fmt in formats:
            for inputs in input_sets:
                for backend in backends:
                    status, reason, path = classify(
                        processor, fmt, inputs, backend, flags)
                    cells.append({
                        "id": "/".join((processor["id"], fmt, inputs, backend)),
                        "kind": "grid",
                        "processor": processor["id"],
                        "device_class": processor.get("class"),
                        "format": fmt,
                        "input_set": inputs,
                        "backend": backend,
                        "planned_status": status,
                        "run_path": path,
                        "reason": reason,
                    })
    return cells


def coverage(planned, results):
    by_id = {row.get("cell_id") or row.get("id"): row for row in results or []}
    axes = {axis: {} for axis in ("processor", "format", "input_set", "backend", "lane")}
    covered = 0
    status_counts = {name: 0 for name in TERMINAL}
    for cell in planned:
        row = by_id.get(cell["id"]) or {}
        status = row.get("coverage_status") or row.get("status")
        if status not in TERMINAL:
            status = None
        else:
            status_counts[status] += 1
            if status in COVERED:
                covered += 1
        for axis in axes:
            key = cell.get("backend") if axis == "lane" else cell.get(axis)
            bucket = axes[axis].setdefault(key, {"planned": 0, "covered": 0})
            bucket["planned"] += 1
            if status in COVERED:
                bucket["covered"] += 1
    total = len(planned)
    breakdown = {}
    for axis, buckets in axes.items():
        breakdown[axis] = {
            key: {
                **value,
                "percent": (100.0 * value["covered"] / value["planned"]) if value["planned"] else 0.0,
            }
            for key, value in sorted(buckets.items())
        }
    impossible = (
        status_counts.get("impossible", 0)
        + status_counts.get("not-applicable", 0)
    )
    return {
        "planned": total,
        "covered": covered,
        "percent": (100.0 * covered / total) if total else 0.0,
        "status_counts": status_counts,
        "by_axis": breakdown,
        "buckets": {
            "measured": status_counts.get("measured", 0),
            "emulated": status_counts.get("emulated", 0),
            "impossible": impossible,
            "needs-executor": status_counts.get("needs-executor", 0),
            "blocked-env": status_counts.get("blocked-env", 0),
            "failed": status_counts.get("failed", 0),
            "needs-input": status_counts.get("needs-input", 0),
        },
    }


def uncovered_first(planned, done_ids):
    done_ids = set(done_ids or ())
    fresh = [cell for cell in planned if cell["id"] not in done_ids]
    seen = [cell for cell in planned if cell["id"] in done_ids]
    return fresh + seen
