#!/usr/bin/env python3
"""lib_adapters.py — version-probing library adapters.

Given a library's version string and the set of symbols its shared
object actually exports, select the correct call-form handler.
Unknown version or missing symbols -> structured UNKNOWN, never a guess.
This is the dispatch layer the doctor's smokes use so the next ROCm
bump degrades to UNKNOWN instead of failing weird.
"""
import json

# Handler tables: (library, version-range) -> handler id + required symbols.
HANDLERS = {
    "hipblaslt": [
        {"range": (7, 0, 0), "handler": "hipblaslt-7x-preference",
         "requires": ["hipblasLtMatmulAlgoGetHeuristic", "hipblasLtMatmulPreferenceCreate"],
         "note": "preference handle + HeuristicResult struct (ROCm >= 7.0)"},
        {"range": (6, 0, 0), "handler": "hipblaslt-6x-perf-enum",
         "requires": ["hipblasLtMatmulAlgoGetHeuristic"],
         "note": "HIPBLASLT_MATMUL_PERF_MAX enum form (ROCm 6.x)"},
    ],
    "rocsparse": [
        {"range": (7, 0, 0), "handler": "rocsparse-7x-spmv-stage",
         "requires": ["rocsparse_spmv", "rocsparse_create_csr_descr"],
         "note": "generic SpMV with stage buffer_size/compute (ROCm >= 7.0); legacy csrmv removed"},
        {"range": (6, 0, 0), "handler": "rocsparse-6x-csrmv",
         "requires": ["rocsparse_scsrmv"],
         "note": "legacy csrmv (ROCm 6.x)"},
    ],
    "miopen": [
        {"range": (7, 0, 0), "handler": "miopen-7x-outputdim",
         "requires": ["miopenGetConvolutionForwardOutputDim", "miopenFindConvolutionForwardAlgorithm"],
         "note": "OutputDim (not OutputDimension); perf struct carries fwd_algo enum"},
    ],
}

def parse_version(v):
    try:
        parts = [int(x) for x in str(v).split("-")[0].split(".") if x.isdigit() or x.replace(".", "").isdigit()]
        return tuple((parts + [0, 0, 0])[:3])
    except Exception:
        return None

def select(library, version, symbols):
    """Return a structured verdict dict. symbols: iterable of exported symbol names."""
    syms = set(symbols or [])
    vt = parse_version(version)
    if vt is None:
        return {"library": library, "status": "unknown", "handler": None,
                "evidence": f"unparseable version {version!r}"}
    for h in HANDLERS.get(library, []):
        if vt >= h["range"]:
            missing = [s for s in h["requires"] if s not in syms]
            if missing:
                return {"library": library, "status": "unknown", "handler": None,
                        "evidence": f"version {version} matches {h['handler']} but symbols missing: {missing}"}
            return {"library": library, "status": "known", "handler": h["handler"],
                    "evidence": h["note"]}
    return {"library": library, "status": "unknown", "handler": None,
            "evidence": f"no handler for {library} {version}"}

if __name__ == "__main__":
    import sys
    print(json.dumps(select(sys.argv[1], sys.argv[2], sys.argv[3:]), indent=1))
