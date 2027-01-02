#!/usr/bin/env python3
import json, os
R = json.load(open(os.path.expanduser('~/fp8-2000-run-out/state_bench1.json')))
def show(k, maxlen=2900):
    v = R.get(k)
    s = json.dumps(v)
    print(f'== {k} ({len(s)} chars) ==')
    print(s[:maxlen]); print()
show('batch552')
show('batch553', 2400)
show('wsmin566')
show('wsdirty')
