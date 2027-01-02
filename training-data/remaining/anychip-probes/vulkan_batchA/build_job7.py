#!/usr/bin/env python3
import base64, os
HERE = os.path.dirname(os.path.abspath(__file__))
def read(name):
    with open(os.path.join(HERE, name), "r", encoding="utf-8") as fh: return fh.read()
def read_bytes(name):
    with open(os.path.join(HERE, name), "rb") as fh: return fh.read()
parts = ["# AnyChip card 7 - assembled job body\n",
         read("fmtquant.py"), "\n", read("vkhost.py"), "\n", read("gguf.py"), "\n",
         'GEMV_SPV_B64 = "%s"\n' % base64.b64encode(read_bytes("gemv.spv")).decode(),
         read("sparsity_main.py")]
code = "".join(parts)
out = os.path.join(HERE, "assembled_job7.py")
with open(out, "w", encoding="utf-8") as fh: fh.write(code)
print(f"wrote {out} ({len(code)} chars)")
