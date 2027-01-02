#!/usr/bin/env python3
"""Extract the shipped gfx1010 library modules + HIP kernel sources from the
Joe Link job scripts that built them, and verify SHA-256 against the library
catalog. Run once to build github-package/lib/.

Source of truth for expected hashes:
  ~/workspace/goals/rx-5700-xt-rocm-project/hidden_files/library-catalog.md
Job scripts (snapshots of the shipping jobs):
  ~/workspace/goals/rx-5700-xt-rocm-project/hidden_files/script-versions/
"""
import ast
import hashlib
import pathlib
import sys

BASE = pathlib.Path.home() / "workspace/goals/rx-5700-xt-rocm-project"
SNAP = BASE / "hidden_files/script-versions"
OUT = BASE / "files/github-package/lib"

JOBS = [
    # (snapshot script, expected module sha256 from the catalog)
    ("20261209-112351-int8-weight-path.py",
     "2f9f579ccd2938e601006beffd8a97613c8a7c712b331509dc598818c5d06452"),
    ("20261209-121730-bf16-shim.py",
     "acd35443cb4e028db273e74a3f721a5e715a5c79bf18949eb97f78390f801dd7"),
    ("20261209-123435-fused-attention.py",
     "ae9388993d5e1b87390dae98700b437a990cbfb1b60fc29592b1fe2d0d66ada2"),
    ("20261209-124442-int4-fused-gemm.py",
     "68daece238f52f57605412e45789a1c0ff8253a71cac70fbe804208a7d79e457"),
    ("20261209-150634-fused-attention-v2.py",
     "9fd789700c526c6e0052f978b09b221b1caf02770c6609e9f39b4655b7f21074"),
    ("20261209-152516-int4-fused-gemm-v2.py",
     "aa261f7b3da557969c4c22b179be64215f745c0c805024ebb9d2b03c4e6ff343"),
]


def string_consts(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            t = node.targets[0]
            if isinstance(t, ast.Name) and isinstance(node.value, ast.Constant) \
                    and isinstance(node.value.value, str):
                out[t.id] = node.value.value
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ok = True
    for script, expected in JOBS:
        path = SNAP / script
        consts = string_consts(path)
        module_name = consts.get("MODULE_NAME")
        module_code = consts.get("MODULE_CODE")
        if not module_name or module_code is None:
            print(f"FAIL {script}: MODULE_NAME/MODULE_CODE not found")
            ok = False
            continue
        data = module_code.encode("utf-8").replace(b"\n", b"\r\n")
        # The PC job wrote the module with Path.write_text in Windows text
        # mode, which translates \n to \r\n. The catalog SHA-256 is of the
        # CRLF file as shipped in the venv, so the package copy must be
        # byte-identical to that: CRLF, not LF.
        digest = hashlib.sha256(data).hexdigest()
        match = "MATCH" if digest == expected else "MISMATCH"
        if digest != expected:
            ok = False
        dest = OUT / module_name
        dest.write_bytes(data)
        print(f"{match} {module_name}: sha256={digest[:16]}... expected={expected[:16]}... "
              f"({len(data)} bytes, from {script})")
        kernel_name = consts.get("KERNEL_NAME")
        kernel_code = consts.get("KERNEL_CODE")
        if kernel_name and kernel_code is not None:
            kdata = kernel_code.encode("utf-8").replace(b"\n", b"\r\n")
            (OUT / kernel_name).write_bytes(kdata)
            kdigest = hashlib.sha256(kdata).hexdigest()
            print(f"      kernel {kernel_name}: sha256={kdigest} ({len(kdata)} bytes)")
        elif kernel_name:
            print(f"      NOTE {script}: KERNEL_NAME={kernel_name} but no KERNEL_CODE const")
    print("ALL MODULE HASHES MATCH CATALOG" if ok else "HASH MISMATCH PRESENT — DO NOT SHIP")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
