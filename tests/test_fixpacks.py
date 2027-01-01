"""Fix-pack generator tests. CPU-only; HIP is syntax-checked, not run."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fixpacks.cpu_int4 import (  # noqa: E402
    WHY_CONSTANT_FILL_CASES,
    constant_fill_expected,
    gemm_int4,
    pack_unpack_roundtrip,
    run_why_constant_fill_cases,
)
from fixpacks.generate import (  # noqa: E402
    DRAFT_MARK,
    FINDING_TYPES,
    POSTING_MARKERS,
    generate_fixpack,
    list_findings,
    resolve_finding,
)

HIP_STUB = ROOT / "tests" / "fixtures" / "fixpacks" / "hip_stub"
COMMITTED_PACK = ROOT / "upstream-drafts" / "fixpacks" / "v_wmma_iu4"


def _scan_no_posting(directory):
    for path in Path(directory).rglob("*"):
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        lower = text.lower()
        for marker in POSTING_MARKERS:
            assert marker.lower() not in lower, f"{marker} in {path}"
        assert "BLOCKED" not in text


def test_cpu_int4_why_constant_fill_cases():
    rows = run_why_constant_fill_cases()
    assert len(rows) == len(WHY_CONSTANT_FILL_CASES)
    assert all(r["ok"] for r in rows)
    assert constant_fill_expected(
        15, 15, 0, signed_a=False, signed_b=False) == 7200
    assert constant_fill_expected(
        0xF, 15, 0, signed_a=True, signed_b=False) == -480


def test_cpu_int4_pack_unpack_and_gemm():
    assert pack_unpack_roundtrip(list(range(16)))
    a = [[1] * 32 for _ in range(16)]
    b = [[1] * 16 for _ in range(32)]
    c0 = [[0] * 16 for _ in range(16)]
    out = gemm_int4(a, b, c0, signed_a=False, signed_b=False)
    assert out[0][0] == 32
    assert out[15][15] == 32


def test_list_covers_every_finding_type():
    rows = list_findings()
    types = {r["type"] for r in rows}
    assert types == set(FINDING_TYPES)
    assert resolve_finding("int4-wmma-gfx1201")["id"] == "v_wmma_iu4"
    assert resolve_finding("16604")["type"] == "bad_kernel_pick"


def test_generate_int4_pack_end_to_end(tmp_path):
    rec = generate_fixpack("v_wmma_iu4", root=ROOT, out_dir=tmp_path / "pack")
    pack = Path(rec["pack_dir"])
    required = [
        "README.md", "STATUS.txt", "repro.sh", "numbers.json",
        "duplicate-search.json", "regression-plan.json",
        "cpu_reference.py", "cpu_reference.cpp",
        "kernel/int4_wmma_gfx1201.hip",
    ]
    for name in required:
        assert (pack / name).is_file(), name
        if Path(name).suffix in {".md", ".txt", ".sh", ".py", ".hip", ".cpp"}:
            assert DRAFT_MARK in (pack / name).read_text(encoding="utf-8")
    readme = (pack / "README.md").read_text(encoding="utf-8")
    assert "Search existing issues and PRs first" in readme
    assert "Nothing posts without Cory's approval" in readme
    assert "7 days" in readme
    numbers = json.loads((pack / "numbers.json").read_text(encoding="utf-8"))
    assert numbers["status_mark"] == DRAFT_MARK
    profile = json.loads((ROOT / "chips" / "amd" / "gfx1201" / "profile.json").read_text(encoding="utf-8"))
    current = profile["substrate"]["iu4_wmma"]["settlement"]["feedback_matched_fb1"]["best_config_tops"]
    assert numbers["before"]["raw_builtin"]["value"] == current
    assert numbers["before"]["raw_builtin"]["kind"] == "kernel_microbench"
    assert numbers["before"]["library_path"]["value"] == 36.295
    assert numbers["before"]["library_path"]["kind"] == "library_gemm"
    assert numbers["before"]["raw_builtin"]["boundary"]["device"].startswith(
        "gfx1201")
    assert numbers["after"]["wrapper_gemm"] == "not yet measured"
    dup = json.loads(
        (pack / "duplicate-search.json").read_text(encoding="utf-8"))
    assert dup["status"] == "placeholder"
    assert dup["ledger_id"] is None
    plan = json.loads(
        (pack / "regression-plan.json").read_text(encoding="utf-8"))
    assert "S2" in plan["sentinels"]
    hip = (pack / "kernel" / "int4_wmma_gfx1201.hip").read_text(encoding="utf-8")
    assert "__builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12" in hip
    assert "hipLaunchKernelGGL" in hip
    _scan_no_posting(pack)

    proc = subprocess.run(
        [sys.executable, str(pack / "cpu_reference.py")],
        capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "PASS" in proc.stdout

    gxx = shutil.which("g++")
    if gxx:
        exe = tmp_path / "cpu_reference"
        build = subprocess.run(
            [gxx, "-O0", "-std=c++17", str(pack / "cpu_reference.cpp"),
             "-o", str(exe)],
            capture_output=True, text=True)
        assert build.returncode == 0, build.stderr
        run = subprocess.run([str(exe)], capture_output=True, text=True)
        assert run.returncode == 0, run.stdout + run.stderr


def test_hip_kernel_syntax_with_stub(tmp_path):
    rec = generate_fixpack("v_wmma_iu4", root=ROOT, out_dir=tmp_path / "pack")
    hip = Path(rec["pack_dir"]) / "kernel" / "int4_wmma_gfx1201.hip"
    clang = shutil.which("clang++")
    if not clang:
        pytest.skip("clang++ required for ext_vector_type HIP syntax check")
    cmd = [clang, "-fsyntax-only", "-std=c++17", "-x", "c++",
           f"-I{HIP_STUB}"]
    cxx_inc = Path("/usr/include/c++/13")
    cxx_inc_arch = Path("/usr/include/x86_64-linux-gnu/c++/13")
    if cxx_inc.is_dir():
        cmd.extend(["-isystem", str(cxx_inc)])
    if cxx_inc_arch.is_dir():
        cmd.extend(["-isystem", str(cxx_inc_arch)])
    cmd.append(str(hip))
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_other_finding_types_generate(tmp_path):
    for fid, needle in (
            ("16604", "logic-table-gfx1201-fp16.yaml"),
            ("stock_fp16_library", "emulation-fallback.md"),
            ("docs-int4-wmma-library", "docs-patch.md"),
    ):
        rec = generate_fixpack(fid, root=ROOT, out_dir=tmp_path / fid)
        pack = Path(rec["pack_dir"])
        assert (pack / needle).is_file()
        assert DRAFT_MARK in (pack / "README.md").read_text(encoding="utf-8")
        _scan_no_posting(pack)
        numbers = json.loads(
            (pack / "numbers.json").read_text(encoding="utf-8"))
        blob = json.dumps(numbers)
        assert "BLOCKED" not in blob
        if fid == "16604":
            assert numbers["before"]["worst_shape"]["stock_tf"] == 45.6
            assert numbers["before"]["worst_shape"]["best_tf"] == 159.2
            yaml = (pack / needle).read_text(encoding="utf-8")
            assert "winner_sol: 85920" in yaml
            assert DRAFT_MARK in yaml
        if fid == "stock_fp16_library":
            assert numbers["after"]["from_source_rocblas_grid"]["value"] == 2.866
            assert "107/107" in numbers["before"]["stock_path"]["value"]
        if fid == "docs-int4-wmma-library":
            text = (pack / needle).read_text(encoding="utf-8")
            profile = json.loads((ROOT / "chips" / "amd" / "gfx1201" / "profile.json").read_text(encoding="utf-8"))
            current = profile["substrate"]["iu4_wmma"]["settlement"]["feedback_matched_fb1"]["best_config_tops"]
            assert f"{current} TOPS" in text
            assert "370.4" not in text
            assert "36.295 TOPS" in text


def test_cli_fixpack_fp16_tt_cliff(tmp_path):
    proc = subprocess.run(
        [sys.executable, str(ROOT / "anychip_cli.py"), "fixpack",
         "F-18669-fp16tt2048", "--out", str(tmp_path / "fp16-pack")],
        capture_output=True, text=True, cwd=str(ROOT))
    assert proc.returncode == 0, proc.stderr
    assert DRAFT_MARK in proc.stdout
    pack = tmp_path / "fp16-pack"
    assert DRAFT_MARK in (pack / "STATUS.txt").read_text(encoding="utf-8")
    numbers = json.loads((pack / "numbers.json").read_text(encoding="utf-8"))
    ledger = json.loads((ROOT / "findings-ledger.json").read_text(encoding="utf-8"))
    entry = next(e for e in ledger["entries"] if e["id"] == "F-18669-fp16tt2048")
    assert str(numbers["before"]["tt_2048"]["value"]) in entry["title"]
    assert str(numbers["before"]["nn_2048"]["value"]) in entry["title"]
    _scan_no_posting(pack)


def test_cli_fixpack_int4(tmp_path):
    proc = subprocess.run(
        [sys.executable, str(ROOT / "anychip_cli.py"), "fixpack",
         "v_wmma_iu4", "--out", str(tmp_path / "cli-pack")],
        capture_output=True, text=True, cwd=str(ROOT))
    assert proc.returncode == 0, proc.stderr
    assert DRAFT_MARK in proc.stdout
    assert "nothing posted upstream" in proc.stdout
    assert (tmp_path / "cli-pack" / "kernel" / "int4_wmma_gfx1201.hip").is_file()


def test_committed_int4_pack_is_draft():
    assert COMMITTED_PACK.is_dir()
    status = (COMMITTED_PACK / "STATUS.txt").read_text(encoding="utf-8")
    assert DRAFT_MARK in status
    readme = (COMMITTED_PACK / "README.md").read_text(encoding="utf-8")
    assert DRAFT_MARK in readme
    hip = (COMMITTED_PACK / "kernel" / "int4_wmma_gfx1201.hip").read_text(
        encoding="utf-8")
    assert "__builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12" in hip
    numbers = json.loads(
        (COMMITTED_PACK / "numbers.json").read_text(encoding="utf-8"))
    assert numbers["after"]["wrapper_gemm"] == "not yet measured"
    _scan_no_posting(COMMITTED_PACK)


def test_fixpacks_module_has_no_network_posting():
    module_dir = ROOT / "fixpacks"
    for path in module_dir.rglob("*"):
        if not path.is_file() or path.suffix in {".pyc", ".pyo"}:
            continue
        if "__pycache__" in path.parts:
            continue
        text = path.read_text(encoding="utf-8")
        assert "import urllib" not in text
        assert "import requests" not in text
        assert "from urllib" not in text
        if path.name != "generate.py":
            assert "http.client" not in text
        if path.name != "generate.py":
            lower = text.lower()
            for marker in POSTING_MARKERS:
                assert marker.lower() not in lower, f"{marker} in {path}"
    text = (module_dir / "generate.py").read_text(encoding="utf-8")
    assert "import urllib" not in text
    assert "import requests" not in text
    assert "subprocess" in text  # local draft generators only
