#!/usr/bin/env python3
"""Replace the placeholder OpIMul %int in gemv_i8's SPIR-V with
OpSDotKHR (packed 4x8) and add the DotProduct capabilities +
SPV_KHR_integer_dot_product extension. glslang 15.1.0 cannot emit
sdot from GLSL; the device census says the hardware path exists."""
import re
import sys

src = open("gemv_i8_placeholder.spvasm").read()
lines = src.splitlines(True)

out = []
patched = 0
caps_done = False
for ln in lines:
    out.append(ln)
    if ln.strip() == "OpCapability Shader" and not caps_done:
        out.append("               OpCapability DotProductInput4x8BitPacked\n")
        out.append("               OpCapability DotProduct\n")
        out.append('               OpExtension "SPV_KHR_integer_dot_product"\n')
        caps_done = True
    m = re.match(r"^(\s*(%\d+) = )OpIMul %int (%\d+) (%\d+)\s*$", ln.rstrip("\n"))
    if m:
        indent = ln[: len(ln) - len(ln.lstrip())]
        out[-1] = (f"{indent}{m.group(2)} = OpSDotKHR %int {m.group(3)} "
                   f"{m.group(4)} PackedVectorFormat4x8\n")
        patched += 1
assert caps_done, "capability anchor not found"
assert patched == 1, f"expected exactly 1 OpIMul %int, patched {patched}"
open("gemv_i8.spvasm", "w").write("".join(out))
print(f"patched {patched} OpIMul -> OpSDotKHR; capabilities added")
