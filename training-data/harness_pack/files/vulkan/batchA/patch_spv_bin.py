#!/usr/bin/env python3
"""Binary-patch gemv_i8_placeholder.spv: replace the inner signed
OpIMul (the packed-word multiply) with OpSDotKHR in packed 4x8 form,
and inject the DotProduct capabilities + SPV_KHR_integer_dot_product
extension. glslang 15.1.0 cannot emit sdot from GLSL and this
spirv-as build rejects the PackedVectorFormat text token, so the
patch is done at the word level and verified with spirv-val/dis."""
import struct
import sys

SRC = "gemv_i8_placeholder.spv"
DST = "gemv_i8.spv"

data = open(SRC, "rb").read()
words = list(struct.unpack(f"<{len(data) // 4}I", data))
assert words[0] == 0x07230203, "bad magic"

# Walk instructions from word 5; record (offset, opcode, operands).
instrs = []
off = 5
type_int32_signed = None
while off < len(words):
    wc = words[off] >> 16
    op = words[off] & 0xFFFF
    assert wc > 0, f"bad word count at {off}"
    instrs.append((off, op, words[off + 1: off + wc]))
    if op == 21 and len(words[off + 1: off + wc]) >= 3:  # OpTypeInt
        _rid, width, signed = words[off + 1: off + wc][:3]
        if width == 32 and signed == 1:
            type_int32_signed = _rid
    off += wc
assert type_int32_signed is not None, "no int32 signed type found"

# Find OpIMul (opcode 132) whose result type is the signed int32 type
# and whose operands are NOT constants (the row-base IMul is %uint;
# the inner packed multiply is the only %int IMul).
targets = [(o, ops) for (o, op, ops) in instrs
           if op == 132 and ops[0] == type_int32_signed]
assert len(targets) == 1, f"expected 1 signed OpIMul, found {len(targets)}"
toff, tops = targets[0]
# OpSDotKHR = 4450; operands: result type, result id, A, B, PackedVectorFormat(0)
new_instr = [(6 << 16) | 4450, tops[0], tops[1], tops[2], tops[3], 0]
words = words[:toff] + new_instr + words[toff + 5:]

# Inject capabilities + extension after the last leading OpCapability.
# Re-walk to find the insertion point (end of the capability block,
# which precedes OpExtension/OpExtInstImport in the logical layout).
off = 5
insert_at = None
while off < len(words):
    wc = words[off] >> 16
    op = words[off] & 0xFFFF
    if op == 17:  # OpCapability
        insert_at = off + wc
    elif insert_at is not None:
        break
    off += wc
assert insert_at is not None
ext_name = b"SPV_KHR_integer_dot_product\x00"
ext_name += b"\x00" * ((-len(ext_name)) % 4)
ext_words = [(1 + len(ext_name) // 4) << 16 | 10]
ext_words += list(struct.unpack(f"<{len(ext_name) // 4}I", ext_name))
inject = [(2 << 16) | 17, 6018,   # OpCapability DotProductInput4x8BitPacked
          (2 << 16) | 17, 6019]   # OpCapability DotProduct
inject += ext_words
words = words[:insert_at] + inject + words[insert_at:]

open(DST, "wb").write(struct.pack(f"<{len(words)}I", *words))
print(f"patched OpIMul at word {toff} -> OpSDotKHR; injected "
      f"{len(inject)} words at {insert_at}; wrote {DST}")
