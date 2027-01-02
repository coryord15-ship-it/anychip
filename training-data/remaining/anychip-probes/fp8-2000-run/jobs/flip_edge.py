#!/usr/bin/env python3
import importlib.util, re, sys
D = '~/workspace/anychip-probes/fp8-2000-run'
spec = importlib.util.spec_from_file_location('bl', f'{D}/build_ledger.py')
bl = importlib.util.module_from_spec(spec); spec.loader.exec_module(bl)
spec2 = importlib.util.spec_from_file_location('me', f'{D}/jobs/make_edge_md.py')
# make_edge_md writes the file on import; instead parse the verdicts out of fp8run-EDGE.md
txt = open(f'{D}/fp8run-EDGE.md').read()
verds = {}
for m in re.finditer(r'### #(\d+)\n\*\*Q:\*\* .+?\n\*\*Verdict:\*\* \*\*(.+?)\*\*', txt, re.S):
    verds[int(m.group(1))] = m.group(2)
assert len(verds) == 90, len(verds)
for n in range(351, 441):
    if n == 354:
        bl.update_status(354, "BLOCKED | no per-value FP8 conversion/GEMM entry point in the built Vulkan libraries (same missing piece as #270) - fp8run-EDGE.md#354")
        continue
    slug = re.sub(r'\s+', ' ', verds[n]).strip()
    slug = slug.split('. ')[0]
    if len(slug) > 150: slug = slug[:147] + '...'
    bl.update_status(n, f"DONE | {slug} - fp8run-EDGE.md#{n}")
lines = open(f'{D}/LEDGER.md').read().splitlines()
assert len(lines) == 2000
from collections import Counter
c = Counter(l.split(' | ')[2].split()[0] for l in lines)
print('ledger counts:', dict(c), 'total', sum(c.values()))
