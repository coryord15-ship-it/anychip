#!/usr/bin/env python3
"""Lane 3: parse the gfx1201 lazy dat + the FP16 fallback dats with msgpack.
Extract: solution counts, solution names/indices, matching-table rows,
code-object filenames. This defines what a 'pick' even is here."""
import json, os, sys
os.nice(10)
try:
    import msgpack
except ImportError:
    os.execv("/usr/bin/python3", ["/usr/bin/python3"] + sys.argv)

L = "/opt/rocm/lib/rocblas/library"
OUT = "~/hunt-picks"
os.makedirs(OUT, exist_ok=True)

def load(name):
    with open(os.path.join(L, name), "rb") as f:
        return msgpack.unpack(f, raw=False, strict_map_key=False)

def summarize(name):
    d = load(name)
    print(f"== {name} ==")
    print(" top keys:", list(d.keys()) if isinstance(d, dict) else type(d))
    sols = d.get("solutions", []) if isinstance(d, dict) else []
    print(f" solutions: {len(sols)}")
    for s in sols[:40]:
        if isinstance(s, dict):
            print("  idx", s.get("index"), "name", str(s.get("name"))[:110],
                  "codeObjectFile", s.get("codeObjectFile"), "kernels:", len(s.get("kernels", []) or []))
    lib = d.get("library", {}) if isinstance(d, dict) else {}
    print(" library type:", lib.get("type"))
    rows = lib.get("rows", []) if isinstance(lib, dict) else []
    print(f" library rows: {len(rows)}")
    for r in rows[:12]:
        print("  row:", json.dumps(r, default=str)[:300])
    return d

lazy = summarize("TensileLibrary_lazy_gfx1201.dat")
json.dump({"n_solutions": len(lazy.get("solutions", [])),
           "sol_names": [str(s.get("name"))[:120] for s in lazy.get("solutions", []) if isinstance(s, dict)]},
          open(f"{OUT}/lazy-summary.json", "w"), indent=1)
for f in ["TensileLibrary_Type_HH_HPA_Contraction_l_Alik_Bljk_Cijk_Dijk_fallback.dat",
          "TensileLibrary_Type_HH_HPA_Contraction_l_Ailk_Bljk_Cijk_Dijk_fallback.dat"]:
    try:
        summarize(f)
    except Exception as e:
        print(f"== {f} == FAIL {e!r}")
print("PARSE DONE")
