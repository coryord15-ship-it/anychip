#!/usr/bin/env python3
"""Generate a DRAFT fix pack for one finding.

Usage:
  anychip fixpack <finding-id>
  anychip fixpack --list
  python3 -m fixpacks.generate v_wmma_iu4

Finding types and the patch each generator emits:

  bad_kernel_pick  Tensile / hipBLASLt logic-table entries from winners.json
                   plus the existing gen_upstream_draft_* scripts
  exposure_gap     a minimal kernel/wrapper that calls the unexposed builtin
  missing_path     emulation / side-prefix fallback (gfx1010 stack pattern)
  docs_gap         a docs patch

Every pack directory carries a repro script, before/after numbers from
repo evidence (or ``not yet measured``), a sentinel-set regression plan,
and the findings-ledger duplicate-search result or placeholder.

Owner rule: packs stay drafts. Every output is marked DRAFT - NOT POSTED.
This module has no network posting path.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

DRAFT_MARK = "DRAFT - NOT POSTED"
NOT_YET = "not yet measured"
LEDGER_REL = "findings-ledger.json"
SENTINEL_REL = "campaigns/SENTINEL-SET.md"
WINNERS_REL = "winners.json"
PROFILE_GFX1201 = "chips/amd/gfx1201/profile.json"
PROFILE_GFX1010 = "chips/amd/gfx1010/profile.json"
WHY_REL = "campaigns/fp8-2000/WHY-PHASE-LOG.md"

import substrate_records

FINDING_TYPES = (
    "bad_kernel_pick",
    "exposure_gap",
    "missing_path",
    "docs_gap",
)

# Catalog of findings this CLI can emit. Aliases resolve to a canonical id.
FINDINGS = {
    "v_wmma_iu4": {
        "id": "v_wmma_iu4",
        "type": "exposure_gap",
        "title": "INT4 WMMA iu4 library-unexposed on gfx1201",
        "aliases": (
            "int4", "int4-wmma", "int4-wmma-gfx1201", "gfx1201-int4-wmma",
            "iu4", "wmma-iu4",
        ),
    },
    "16604": {
        "id": "16604",
        "type": "bad_kernel_pick",
        "title": "hipBLASLt gfx1201 FP16 bad kernel picks (#16604 shapes)",
        "aliases": (
            "F-16604", "issue-16604", "bad-pick-16604", "16604-picker",
        ),
    },
    "stock_fp16_library": {
        "id": "stock_fp16_library",
        "type": "missing_path",
        "title": "Stock ROCm gfx1010 FP16 library path missing",
        "aliases": (
            "gfx1010-fp16", "missing-fp16-gfx1010", "gfx1010-fp16-missing",
        ),
    },
    "docs-int4-wmma-library": {
        "id": "docs-int4-wmma-library",
        "type": "docs_gap",
        "title": "Docs gap: rocWMMA / library docs omit gfx1201 INT4 WMMA",
        "aliases": (
            "docs-int4", "docs-rocwmma-iu4",
        ),
    },
    "F-18669-fp16tt2048": {
        "id": "F-18669-fp16tt2048",
        "type": "bad_kernel_pick",
        "title": "FP16 2048^3 TT/NN orientation cliff on gfx1201",
        "aliases": (
            "fp16tt2048", "18669-fp16tt2048", "fp16-tt-2048",
        ),
    },
}

POSTING_MARKERS = (
    "urllib.request",
    "http.client",
    "requests.post",
    "requests.put",
    "gh pr create",
    "gh issue create",
    "api.github.com",
    "git push",
)


def repo_root():
    here = Path(__file__).resolve().parent.parent
    if (here / "specs" / "index.json").is_file():
        return here
    return Path.cwd()


def _read_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _read_text(path):
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def _write(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(text, bytes):
        path.write_bytes(text)
    else:
        if DRAFT_MARK not in text and path.suffix in {
                ".md", ".txt", ".py", ".sh", ".hip", ".cpp", ".yml", ".yaml",
                ".json"}:
            # JSON packs carry the mark in a status field; still stamp text.
            if path.suffix != ".json":
                text = f"{DRAFT_MARK}\n{text}"
        path.write_text(text, encoding="utf-8")
    return path


def resolve_finding(finding_id):
    needle = str(finding_id).strip()
    lowered = needle.lower()
    for canon, rec in FINDINGS.items():
        names = (canon, rec["id"], *rec.get("aliases", ()))
        if needle in names or lowered in {n.lower() for n in names}:
            return dict(rec)
    raise KeyError(f"unknown finding id {finding_id!r}")


def list_findings():
    rows = []
    for rec in FINDINGS.values():
        rows.append({
            "id": rec["id"],
            "type": rec["type"],
            "title": rec["title"],
            "aliases": list(rec.get("aliases") or ()),
        })
    return rows


def load_ledger(root):
    path = Path(root) / LEDGER_REL
    if not path.is_file():
        return {"entries": []}
    return _read_json(path)


def duplicate_search_for(finding, ledger):
    """Ledger duplicate-search if an entry matches; otherwise a placeholder."""
    needles = {
        "v_wmma_iu4": ("iu4", "int4 wmma", "wmma_i32_16x16x32_iu4"),
        "16604": ("16604", "heuristic", "bad pick", "kernel pick"),
        "stock_fp16_library": ("gfx1010", "5700", "fp16 tensile"),
        "docs-int4-wmma-library": ("iu4", "int4 wmma", "rocwmma"),
    }.get(finding["id"], (finding["id"].replace("_", " "),))
    hits = []
    for entry in ledger.get("entries") or []:
        blob = " ".join(
            str(entry.get(k) or "")
            for k in ("id", "title", "repo", "kind")
        ).lower()
        if any(n.lower() in blob for n in needles):
            hits.append(entry)
    if hits:
        entry = hits[0]
        ds = entry.get("duplicate_search") or {}
        return {
            "status": "from_ledger",
            "ledger_id": entry.get("id"),
            "queries": list(ds.get("queries") or []),
            "matches": list(ds.get("matches") or []),
            "post_url": entry.get("post_url"),
            "ledger_status": entry.get("status"),
            "note": (
                "Copied from findings-ledger.json. Nothing posted by this pack."
            ),
        }
    queries = {
        "v_wmma_iu4": [
            "INT4 WMMA iu4 gfx1201 library exposure",
            "rocWMMA iu4 instantiation",
            "__builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12",
        ],
        "16604": [
            "hipBLASLt gfx1201 FP16 selection table",
            "issue 16604 heuristic",
        ],
        "stock_fp16_library": [
            "gfx1010 FP16 Tensile stock ROCm",
            "RX 5700 XT hipBLASLt FP16",
        ],
        "docs-int4-wmma-library": [
            "rocWMMA iu4 documentation",
            "gfx1201 INT4 WMMA library docs",
        ],
    }.get(finding["id"], [finding["id"]])
    return {
        "status": "placeholder",
        "ledger_id": None,
        "queries": queries,
        "matches": [],
        "post_url": None,
        "ledger_status": None,
        "note": (
            "Placeholder only. Duplicate search has not been run for this "
            "finding in findings-ledger.json. Nothing posted upstream."
        ),
    }


def sentinel_plan(finding):
    """Regression plan on the Jan 1, 2027 sentinel set."""
    relevant = {
        "v_wmma_iu4": ("S2", "S9"),
        "16604": ("S3", "S5", "S9"),
        "stock_fp16_library": ("S8", "S9"),
        "docs-int4-wmma-library": ("S2", "S9"),
        "F-18669-fp16tt2048": ("S3", "S5", "S9"),
    }.get(finding["id"], ("S9",))
    return {
        "source": SENTINEL_REL,
        "rule": (
            "Re-run the listed sentinels on the same stack after applying "
            "the draft locally. A moved sentinel marks dependent verdicts "
            "STALE. Results append; they do not overwrite."
        ),
        "sentinels": list(relevant),
        "full_set": ["S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9"],
        "stack": "ROCm 7.2.4 unless a later lockfile says otherwise",
        "live_gpu": (
            "Sentinel GPU legs are the owner/Joe step. CI runs CPU fixture "
            "tests only."
        ),
    }


def _boundary_from(rec, source):
    b = dict(rec or {})
    b.setdefault("source_record", source)
    return b


def numbers_int4(root):
    profile = _read_json(Path(root) / PROFILE_GFX1201)
    sub = (profile.get("substrate") or {}).get("iu4_wmma") or {}
    cell = (profile.get("cells") or {}).get("int4") or {}
    current = substrate_records.current_dense(sub)
    if current.get("measured") is None:
        raise ValueError("chips/amd/gfx1201/profile.json iu4_wmma has no current settlement figure")
    if cell.get("measured") != 36.295:
        raise ValueError("chips/amd/gfx1201/profile.json int4 cell is not 36.295")
    return {
        "before": {
            "raw_builtin": {
                "value": current["measured"],
                "unit": "TOPS",
                "kind": "kernel_microbench",
                "label": "rig-measured FB1 issue-rate bound",
                "measurement_class": current.get("measurement_class"),
                "sclk_stamp": current.get("sclk_mhz"),
                "instruction": sub.get("instruction"),
                "builtin": sub.get("builtin"),
                "boundary": _boundary_from(sub.get("boundary"), PROFILE_GFX1201),
                "evidence": [PROFILE_GFX1201],
            },
            "library_path": {
                "value": cell["measured"],
                "unit": "TOPS",
                "kind": "library_gemm",
                "label": "emulated INT4 library/grid path",
                "status": cell.get("status"),
                "boundary": _boundary_from(cell.get("boundary"), PROFILE_GFX1201),
                "evidence": [PROFILE_GFX1201],
            },
            "library_exposure": sub.get("library_exposure"),
            "correctness_record": sub.get("correctness"),
        },
        "after": {
            "wrapper_gemm": NOT_YET,
            "wrapper_microbench": NOT_YET,
            "note": (
                "This pack's wrapper has not been run on the GPU. The "
                f"{current['measured']} TOPS figure is the existing FB1 "
                "builtin probe, not a measurement of this wrapper. "
                "Live run is the owner/Joe step."
            ),
        },
        "mix_rule": (
            f"Kernel microbench {current['measured']} TOPS is never mixed "
            "with library GEMM 36.295 TOPS. Left-on-the-table stays UNVERIFIED."
        ),
    }


def numbers_16604(root):
    winners = _read_json(Path(root) / WINNERS_REL)
    worst = None
    for entry in (winners.get("entries") or {}).values():
        if entry.get("shape") == [1024, 2048, 2048]:
            worst = entry
            break
    if worst is None:
        raise ValueError("winners.json missing 1024x2048x2048")
    rows = []
    for entry in sorted(
            (winners.get("entries") or {}).values(),
            key=lambda e: e["shape"]):
        rows.append({
            "shape": entry["shape"],
            "stock_tf": entry["stock_tf"],
            "best_tf": entry["best_tf"],
            "override_tf": entry.get("override_tf"),
            "winner_id": entry["winner_id"],
            "winner_sol": entry["winner_sol"],
            "unit": "TFLOPS",
            "kind": "library_gemm",
        })
    return {
        "before": {
            "worst_shape": {
                "shape": worst["shape"],
                "stock_tf": worst["stock_tf"],
                "best_tf": worst["best_tf"],
                "unit": "TFLOPS",
                "kind": "library_gemm",
                "boundary": {
                    "device": "gfx1201 (RX 9070 XT)",
                    "rocm": "7.2.4",
                    "date": "2026-12-11",
                    "source_record": WINNERS_REL,
                },
            },
            "shapes": rows,
            "control": winners.get("control"),
        },
        "after": {
            "table_applied_on_new_stack": NOT_YET,
            "note": (
                "Dec 11 override / sweep figures live in winners.json and "
                "are the before-record for those sessions. Applying this "
                "draft table on a later stack is not yet measured."
            ),
            "dec11_override_worst_sustained_tf": worst.get("override_tf"),
            "dec11_best_tf": worst.get("best_tf"),
        },
    }


def numbers_gfx1010_fp16(root):
    profile = _read_json(Path(root) / PROFILE_GFX1010)
    cell = (profile.get("cells") or {}).get("fp16") or {}
    if cell.get("measured") != 2.866:
        raise ValueError("chips/amd/gfx1010/profile.json fp16 is not 2.866")
    evidence = cell.get("evidence") or ""
    if "107/107" not in evidence:
        raise ValueError("gfx1010 fp16 evidence does not carry 107/107")
    return {
        "before": {
            "stock_path": {
                "value": "stock path failed 107/107",
                "kind": "correctness_census",
                "boundary": {
                    "device": "gfx1010 (RX 5700 XT)",
                    "rocm": "7.2.4",
                    "source_record": PROFILE_GFX1010,
                },
                "evidence": [PROFILE_GFX1010],
            },
        },
        "after": {
            "from_source_rocblas_grid": {
                "value": cell["measured"],
                "unit": "TFLOPS",
                "kind": "library_gemm",
                "label": "from-source rocBLAS FP16 GEMM (not stock)",
                "status": cell.get("status"),
                "error": cell.get("error"),
                "boundary": {
                    "device": "gfx1010 (RX 5700 XT)",
                    "rocm": "7.2.4",
                    "shape": "2048^3 grid canonical",
                    "date": "2026-12-12",
                    "source_record": PROFILE_GFX1010,
                },
                "evidence": [PROFILE_GFX1010],
            },
            "this_pack_live_rerun": NOT_YET,
        },
    }


def numbers_docs_int4(root):
    nums = numbers_int4(root)
    return {
        "before": nums["before"],
        "after": {
            "docs_patch_published": NOT_YET,
            "note": "Docs patch is a draft. No published docs change is claimed.",
        },
        "mix_rule": nums["mix_rule"],
    }


def _stamp_json(obj):
    if isinstance(obj, dict):
        out = {"status_mark": DRAFT_MARK}
        out.update(obj)
        return out
    return obj


def write_common(pack_dir, finding, numbers, dup, plan, extra_readme):
    pack_dir = Path(pack_dir)
    pack_dir.mkdir(parents=True, exist_ok=True)
    _write(pack_dir / "STATUS.txt", DRAFT_MARK + "\n")
    _write(
        pack_dir / "numbers.json",
        json.dumps(_stamp_json(numbers), indent=2, sort_keys=True) + "\n",
    )
    _write(
        pack_dir / "duplicate-search.json",
        json.dumps(_stamp_json(dup), indent=2, sort_keys=True) + "\n",
    )
    _write(
        pack_dir / "regression-plan.json",
        json.dumps(_stamp_json(plan), indent=2, sort_keys=True) + "\n",
    )
    readme = render_readme(finding, numbers, dup, plan, extra_readme)
    _write(pack_dir / "README.md", readme)
    return pack_dir


def render_readme(finding, numbers, dup, plan, extra):
    after_lines = []
    after = numbers.get("after") or {}
    for key, val in after.items():
        after_lines.append(f"- `{key}`: {json.dumps(val) if not isinstance(val, str) else val}")
    before_blob = json.dumps(numbers.get("before"), indent=2, sort_keys=True)
    return f"""# {DRAFT_MARK}

**Finding:** `{finding['id']}` — {finding['title']}
**Type:** `{finding['type']}`
**Status:** draft only. Cory's explicit go is required before any use.

This pack is suggested software for the finding. It stays in this
repository as a draft. Nothing here opens an upstream issue or pull
request.

## Upstream process (owner rule)

1. Search existing issues and PRs first. If a thread already covers the
   finding, reply there with the measurements instead of opening a duplicate.
2. Nothing posts without Cory's approval.
3. If upstream does not move in 7 days (maintainer response, label, linked
   fix, or closure), the finding goes to our own page.
4. Duplicate-search record for this pack: status `{dup.get('status')}`
   (ledger id `{dup.get('ledger_id') or "none"}`). See `duplicate-search.json`.

## Before / after numbers

Before numbers are copied from repo evidence with boundary fields.
After numbers are `{NOT_YET}` unless a repo record already measured
that exact path. Invented figures are refused.

```json
{before_blob}
```

After:

{chr(10).join(after_lines)}

## Regression plan (sentinel set)

Source: `{plan.get('source')}`. Re-run: {", ".join(plan.get("sentinels") or [])}.
{plan.get("rule")}
{plan.get("live_gpu")}

## Repro

See `repro.sh`. CPU fixture tests run without a GPU. A live GPU compile
and run is the owner/Joe step.

{extra}
"""


def _assert_no_posting(pack_dir):
    for path in Path(pack_dir).rglob("*"):
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        lower = text.lower()
        for marker in POSTING_MARKERS:
            if marker.lower() in lower:
                raise ValueError(
                    f"posting marker {marker!r} found in {path}")
        if path.suffix in {".md", ".txt", ".sh", ".py", ".hip", ".cpp"}:
            if DRAFT_MARK not in text:
                raise ValueError(f"{path} is missing {DRAFT_MARK}")


def generate_exposure_int4(root, pack_dir):
    finding = FINDINGS["v_wmma_iu4"]
    numbers = numbers_int4(root)
    dup = duplicate_search_for(finding, load_ledger(root))
    plan = sentinel_plan(finding)
    extra = """
## Patch

`kernel/int4_wmma_gfx1201.hip` is a minimal wrapper around
`__builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12`. Correctness uses the
WHY-phase constant-fill arms. `cpu_reference.py` and `cpu_reference.cpp`
are the CPU answer key.

Target repo format: a HIP kernel a library or rocWMMA instantiation
could wrap. This draft does not modify an upstream tree.
"""
    write_common(pack_dir, finding, numbers, dup, plan, extra)
    kernel_dir = Path(pack_dir) / "kernel"
    kernel_dir.mkdir(parents=True, exist_ok=True)
    src = Path(__file__).resolve().parent / "templates" / "int4_wmma_gfx1201.hip"
    _write(kernel_dir / "int4_wmma_gfx1201.hip", src.read_text(encoding="utf-8"))
    cpu_py = Path(__file__).resolve().parent / "cpu_int4.py"
    _write(Path(pack_dir) / "cpu_reference.py",
           f"# {DRAFT_MARK}\n" + cpu_py.read_text(encoding="utf-8"))
    cpu_cpp = Path(__file__).resolve().parent / "templates" / "cpu_reference.cpp"
    _write(Path(pack_dir) / "cpu_reference.cpp",
           cpu_cpp.read_text(encoding="utf-8"))
    repro = f"""#!/bin/sh
# {DRAFT_MARK}
# CPU path (CI / no GPU):
set -eu
HERE=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
python3 "$HERE/cpu_reference.py"
if command -v g++ >/dev/null 2>&1; then
  g++ -O0 -std=c++17 "$HERE/cpu_reference.cpp" -o "$HERE/cpu_reference"
  "$HERE/cpu_reference"
fi
# Live GPU path (owner/Joe; skipped when hipcc or the device is absent):
if command -v hipcc >/dev/null 2>&1; then
  hipcc --offload-arch=gfx1201 -O2 -std=c++17 \\
    "$HERE/kernel/int4_wmma_gfx1201.hip" -o "$HERE/int4_wmma_gfx1201"
  "$HERE/int4_wmma_gfx1201"
else
  echo "hipcc not present: GPU live run is the owner/Joe step"
fi
"""
    _write(Path(pack_dir) / "repro.sh", repro)
    Path(pack_dir, "repro.sh").chmod(0o755)
    return pack_dir


def _logic_table_yaml(winners):
    lines = [
        f"# {DRAFT_MARK}",
        "# Tensile / hipBLASLt logic-table draft for gfx1201 FP16.",
        "# Solution indices and algo ids are copied from winners.json.",
        "# A table entry must not point at a solution in a different .dat",
        "# file (that segfaults libhipblaslt on load). The 128x2048x2048",
        "# winner lives in the no-bias file; the other 13 entries were",
        "# recorded against the bias file.",
        "architecture: gfx1201",
        "dtype: FP16",
        "entries:",
    ]
    no_bias = (
        "TensileLibrary_HH_HH_HA_UA_Type_HH_HPA_Contraction_l_"
        "Ailk_Bljk_Cijk_Dijk_gfx1201.dat"
    )
    bias = (
        "TensileLibrary_HH_HH_HA_Bias_SAV_UA_Type_HH_HPA_Contraction_l_"
        "Ailk_Bljk_Cijk_Dijk_gfx1201.dat"
    )
    for entry in sorted(
            (winners.get("entries") or {}).values(),
            key=lambda e: e["shape"]):
        m, n, k = entry["shape"]
        table = no_bias if [m, n, k] == [128, 2048, 2048] else bias
        lines.extend([
            f"  - M: {m}",
            f"    N: {n}",
            f"    K: {k}",
            f"    winner_sol: {entry['winner_sol']}",
            f"    winner_id: {entry['winner_id']}",
            f"    stock_tf: {entry['stock_tf']}",
            f"    best_tf: {entry['best_tf']}",
            f"    table_file: {table}",
        ])
    return "\n".join(lines) + "\n"


def generate_bad_pick_16604(root, pack_dir):
    finding = FINDINGS["16604"]
    winners = _read_json(Path(root) / WINNERS_REL)
    entries = list((winners.get("entries") or {}).values())
    if len(entries) != 14:
        raise ValueError(f"winners.json holds {len(entries)} entries, expected 14")
    numbers = numbers_16604(root)
    dup = duplicate_search_for(finding, load_ledger(root))
    plan = sentinel_plan(finding)
    extra = """
## Patch

`logic-table-gfx1201-fp16.yaml` holds the 14 verified winner solutions.
`issue-16604-heuristic-bug-package.md` is regenerated by
`gen_upstream_draft_16604.py` from the same registry.
"""
    write_common(pack_dir, finding, numbers, dup, plan, extra)
    _write(Path(pack_dir) / "logic-table-gfx1201-fp16.yaml",
           _logic_table_yaml(winners))
    # Reuse the existing draft generator; copy its output into the pack.
    gen = Path(root) / "gen_upstream_draft_16604.py"
    subprocess.run([sys.executable, str(gen)], check=True, cwd=str(root))
    src_draft = Path(root) / "upstream-drafts" / "issue-16604-heuristic-bug-package.md"
    text = src_draft.read_text(encoding="utf-8")
    if DRAFT_MARK not in text:
        text = f"# {DRAFT_MARK}\n" + text
    _write(Path(pack_dir) / "issue-16604-heuristic-bug-package.md", text)
    repro = f"""#!/bin/sh
# {DRAFT_MARK}
set -eu
HERE=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
python3 -c "import json,sys; d=json.load(open('$HERE/numbers.json'));
assert d['before']['worst_shape']['stock_tf']==45.6
assert d['before']['worst_shape']['shape']==[1024,2048,2048]
print('PASS 16604 numbers from winners.json')"
echo "Live hipBLASLt pick check is the owner/Joe step"
"""
    _write(Path(pack_dir) / "repro.sh", repro)
    Path(pack_dir, "repro.sh").chmod(0o755)
    return pack_dir


def generate_missing_gfx1010(root, pack_dir):
    finding = FINDINGS["stock_fp16_library"]
    numbers = numbers_gfx1010_fp16(root)
    dup = duplicate_search_for(finding, load_ledger(root))
    plan = sentinel_plan(finding)
    extra = """
## Patch

Follows the gfx1010 stack pattern: confirm the absence, build or emulate
into a side prefix, leave stock ROCm untouched, grade against a CPU
anchor. `emulation-fallback.md` records the INT4-via-INT8 emulation
route from `chips/amd/gfx1010/profile.json` and the from-source rocBLAS FP16
route. `lib_build.py` already emits the side-prefix plan.
"""
    write_common(pack_dir, finding, numbers, dup, plan, extra)
    profile = _read_json(Path(root) / PROFILE_GFX1010)
    int4 = (profile.get("cells") or {}).get("int4") or {}
    body = f"""# {DRAFT_MARK}

# gfx1010 missing-path fallback (stack pattern)

Stock ROCm 7.2.4 ships no gfx1010 Tensile data for FP16. The measured
routes on this rig:

1. From-source rocBLAS in a side prefix (`~/rocblas-gfx1010-install`).
   Grid canonical FP16: {profile['cells']['fp16']['measured']} TFLOPS
   (library_gemm, 2048^3). Stock path failed 107/107.
2. Staged hipBLASLt in a side prefix (`~/hipblaslt-gfx1010-install`),
   recipe in `gfx1010-runner/BUILD-RECIPE.md`. Stock install untouched.
3. INT4 on gfx1010: no native INT4 route in the installed stack.
   Emulation via the proven INT8 path measured {int4.get('measured')}
   (profile cell `int4`, status `{int4.get('status')}`).

`lib_build.py --library rocblas --target gfx1010` emits the ordered
side-prefix plan. This pack does not run the build.

Live rebuild and probe: owner/Joe step.
"""
    _write(Path(pack_dir) / "emulation-fallback.md", body)
    repro = f"""#!/bin/sh
# {DRAFT_MARK}
set -eu
HERE=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
python3 -c "import json; d=json.load(open('$HERE/numbers.json'));
assert d['after']['from_source_rocblas_grid']['value']==2.866
print('PASS gfx1010 fp16 2.866 from profile')"
echo "Live side-prefix rebuild is the owner/Joe step"
"""
    _write(Path(pack_dir) / "repro.sh", repro)
    Path(pack_dir, "repro.sh").chmod(0o755)
    return pack_dir


def generate_docs_int4(root, pack_dir):
    finding = FINDINGS["docs-int4-wmma-library"]
    numbers = numbers_docs_int4(root)
    dup = duplicate_search_for(finding, load_ledger(root))
    plan = sentinel_plan(finding)
    extra = """
## Patch

`docs-patch.md` is a draft documentation note for rocWMMA / library
docs: gfx1201 has INT4 WMMA in silicon and clang, and ROCm 7.2.4
libraries do not expose it.
"""
    write_common(pack_dir, finding, numbers, dup, plan, extra)
    patch = f"""# {DRAFT_MARK}

# Docs patch: gfx1201 INT4 WMMA library exposure

**Applies to:** rocWMMA data-type / precision docs and hipBLASLt
dtype notes for gfx12.

## Suggested text

On gfx1201 (RDNA4), clang accepts
`__builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12` and emits
`v_wmma_i32_16x16x32_iu4`. The settlement FB1 probe measured
{numbers["before"]["raw_builtin"]["value"]} TOPS
(rig-measured kernel microbench, register-resident issue-rate bound,
RX 9070 XT, ROCm 7.2.4). rocWMMA 7.2.4 headers carry no iu4
instantiation. hipBLASLt has no INT4 WMMA path in the campaign
record. The library INT4 grid cell is an emulation on an fp16
carrier at 36.295 TOPS (2048^3, Dec 12, 2026). Those two figures
have different measurement kinds and are not a speedup ratio.

Evidence: `chips/amd/gfx1201/profile.json` substrate `iu4_wmma`,
`campaigns/fp8-2000/WHY-PHASE-LOG.md`.

This patch is a draft. It is not submitted to an upstream docs repo.
"""
    _write(Path(pack_dir) / "docs-patch.md", patch)
    repro = f"""#!/bin/sh
# {DRAFT_MARK}
set -eu
HERE=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
grep -q "TOPS" "$HERE/docs-patch.md"
grep -q "36.295 TOPS" "$HERE/docs-patch.md"
grep -q "{DRAFT_MARK}" "$HERE/docs-patch.md"
echo "PASS docs patch cites repo figures and stays a draft"
"""
    _write(Path(pack_dir) / "repro.sh", repro)
    Path(pack_dir, "repro.sh").chmod(0o755)
    return pack_dir


def generate_fp16_tt_cliff(root, pack_dir):
    finding = FINDINGS["F-18669-fp16tt2048"]
    rec = substrate_records.fp16_tt_finding(root)
    if not rec:
        raise ValueError("findings-ledger.json missing F-18669-fp16tt2048")
    numbers = {
        "before": {
            "tt_2048": {
                "value": rec.get("tt_tf"),
                "unit": "TFLOPS",
                "kind": "library_gemm",
                "shape": "2048^3",
                "layout": "TT",
                "evidence": ["findings-ledger.json", PROFILE_GFX1201],
            },
            "nn_2048": {
                "value": rec.get("nn_tf"),
                "unit": "TFLOPS",
                "kind": "library_gemm",
                "shape": "2048^3",
                "layout": "NN",
                "evidence": ["findings-ledger.json"],
            },
        },
        "after": {
            "fixed_tt": NOT_YET,
            "note": "No picker override has been run for this draft.",
        },
        "mix_rule": (
            "TT and NN library GEMM figures share kind and unit. "
            "They are never mixed with kernel microbench TOPS."
        ),
    }
    dup = duplicate_search_for(finding, load_ledger(root))
    plan = sentinel_plan(finding)
    extra = f"""
## Finding

{rec.get("title")}

Ledger status: {rec.get("status")}. This pack is a draft comment on
ROCm/rocm-libraries #18669. Nothing is posted.
"""
    write_common(pack_dir, finding, numbers, dup, plan, extra)
    repro = f"""#!/bin/sh
# {DRAFT_MARK}
set -eu
HERE=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
grep -q "{DRAFT_MARK}" "$HERE/README.md"
echo "PASS F-18669-fp16tt2048 draft pack; nothing posted"
"""
    _write(Path(pack_dir) / "repro.sh", repro)
    Path(pack_dir, "repro.sh").chmod(0o755)
    return pack_dir


GENERATORS = {
    "v_wmma_iu4": generate_exposure_int4,
    "16604": generate_bad_pick_16604,
    "stock_fp16_library": generate_missing_gfx1010,
    "docs-int4-wmma-library": generate_docs_int4,
    "F-18669-fp16tt2048": generate_fp16_tt_cliff,
}


def default_out_dir(root, finding_id):
    return Path(root) / "upstream-drafts" / "fixpacks" / finding_id


def generate_fixpack(finding_id, *, root=None, out_dir=None):
    root = Path(root) if root else repo_root()
    finding = resolve_finding(finding_id)
    gen = GENERATORS.get(finding["id"])
    if gen is None:
        raise KeyError(f"no generator for {finding['id']}")
    pack_dir = Path(out_dir) if out_dir else default_out_dir(root, finding["id"])
    if pack_dir.exists():
        shutil.rmtree(pack_dir)
    gen(root, pack_dir)
    _assert_no_posting(pack_dir)
    blob = json.dumps({
        "finding": finding,
        "pack_dir": str(pack_dir),
    })
    if "BLOCKED" in blob:
        raise ValueError("BLOCKED leaked into fix pack metadata")
    return {
        "finding": finding,
        "pack_dir": str(pack_dir),
        "status": DRAFT_MARK,
        "files": sorted(
            str(p.relative_to(pack_dir))
            for p in pack_dir.rglob("*") if p.is_file()
        ),
    }


def format_list(rows):
    lines = ["AnyChip fix packs (all drafts; nothing posted)", ""]
    for row in rows:
        aliases = ", ".join(row["aliases"]) if row["aliases"] else "—"
        lines.append(
            f"  {row['id']:<28} {row['type']:<16} {row['title']}")
        lines.append(f"    aliases: {aliases}")
    lines.append("")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="anychip fixpack",
        description="Generate a DRAFT fix pack for one finding")
    ap.add_argument("finding_id", nargs="?", default=None,
                    help="finding id (see --list)")
    ap.add_argument("--list", action="store_true",
                    help="list known finding ids")
    ap.add_argument("--out", default=None,
                    help="output directory (default upstream-drafts/fixpacks/<id>)")
    ap.add_argument("--json", action="store_true",
                    help="print the pack record as JSON")
    args = ap.parse_args(argv)
    if args.list:
        rows = list_findings()
        if args.json:
            print(json.dumps(rows, indent=2, sort_keys=True))
        else:
            sys.stdout.write(format_list(rows))
        return 0
    if not args.finding_id:
        ap.print_help()
        return 2
    try:
        rec = generate_fixpack(args.finding_id, out_dir=args.out)
    except KeyError as exc:
        print(f"anychip fixpack: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(rec, indent=2, sort_keys=True))
    else:
        print(f"{DRAFT_MARK}")
        print(f"finding: {rec['finding']['id']} ({rec['finding']['type']})")
        print(f"pack: {rec['pack_dir']}")
        for name in rec["files"]:
            print(f"  {name}")
        print("nothing posted upstream")
    return 0


if __name__ == "__main__":
    sys.exit(main())
