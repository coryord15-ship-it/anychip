#!/usr/bin/env python3
"""Assemble the card 6 job body (vkhost + splitacc main + SPIR-V blobs)."""
import base64, os
HERE = os.path.dirname(os.path.abspath(__file__))
def read(name):
    with open(os.path.join(HERE, name), "r", encoding="utf-8") as fh: return fh.read()
def read_bytes(name):
    with open(os.path.join(HERE, name), "rb") as fh: return fh.read()
parts = [
    "# AnyChip card 6 - assembled job body\n",
    read("vkhost.py"), "\n",
    'SPLITACC_SPV_B64 = "%s"\nGEMV_SPV_B64 = "%s"\n' % (
        base64.b64encode(read_bytes("splitacc.spv")).decode(),
        base64.b64encode(read_bytes("gemv.spv")).decode()),
    read("splitacc_main.py"),
]
code = "".join(parts)
out = os.path.join(HERE, "assembled_job6.py")
with open(out, "w", encoding="utf-8") as fh: fh.write(code)
print(f"wrote {out} ({len(code)} chars)")
