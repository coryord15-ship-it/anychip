#!/usr/bin/env python3
import importlib.util, re
D = '~/workspace/anychip-probes/fp8-2000-run'
spec = importlib.util.spec_from_file_location('bl', f'{D}/build_ledger.py')
bl = importlib.util.module_from_spec(spec); spec.loader.exec_module(bl)
txt = open(f'{D}/fp8run-LAYOUT.md').read()
verds = {}
for m in re.finditer(r'### #(\d+)\n\*\*Q:\*\* .+?\n\*\*Verdict:\*\* \*\*(.+?)\*\*', txt, re.S):
    verds[int(m.group(1))] = m.group(2)
assert len(verds) == 110, len(verds)
BLOCK = {447: "BLOCKED | no per-value FP8 conversion/GEMM entry point in the built Vulkan libraries (same missing piece as #270) - fp8run-LAYOUT.md#447",
         546: "BLOCKED | no FP8 entry point in the built Vulkan libraries (same missing piece as #270) - fp8run-LAYOUT.md#546",
         547: "BLOCKED | no FP8 entry point in the built Vulkan libraries (same missing piece as #270) - fp8run-LAYOUT.md#547"}
for n in range(441, 551):
    if n in BLOCK:
        bl.update_status(n, BLOCK[n]); continue
    slug = re.sub(r'\s+', ' ', verds[n]).strip().split('. ')[0]
    if len(slug) > 150: slug = slug[:147] + '...'
    bl.update_status(n, f"DONE | {slug} - fp8run-LAYOUT.md#{n}")
lines = open(f'{D}/LEDGER.md').read().splitlines()
assert len(lines) == 2000
from collections import Counter
c = Counter(l.split(' | ')[2].split()[0] for l in lines)
print('ledger counts:', dict(c), 'total', sum(c.values()))
