#!/usr/bin/env python3
import json, os, subprocess
R2 = json.load(open(os.path.expanduser('~/fp8-2000-run-out/state_torch2.json')))
print('s584 rounding:', R2['s584'].get('storage_rounding'))
print('s646:', json.dumps(R2['s646'])[:400])
R3 = json.load(open(os.path.expanduser('~/fp8-2000-run-out/state_torch3b.json')))
print('s648 rocprof:', json.dumps(R3['s648'].get('rocprof'))[:600])
print('s605 ldd_with:', R3['s605'].get('ldd_with_libdir'))
print('s605 ldd_sys:', R3['s605'].get('ldd_system'))
# does Prob support batchCount? grep the assembled statebench.cpp / fp8bench source
out = subprocess.run(['bash', '-c', 'grep -n "batchCount" ~/fp8-hammer/fp8bench.cpp | head -8'], capture_output=True, text=True)
print('batchCount grep:', out.stdout[:500])
out = subprocess.run(['bash', '-c', 'grep -n "int batch" ~/fp8-hammer/fp8bench.cpp | head -4'], capture_output=True, text=True)
print('batch field grep:', out.stdout[:300])
