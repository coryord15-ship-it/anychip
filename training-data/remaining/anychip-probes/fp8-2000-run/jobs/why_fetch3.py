#!/usr/bin/env python3
import os, json
p = os.path.expanduser('~/fp8-2000-run-out/why_w3_wscurve.txt')
shape = None
rungs = []
def flush():
    if shape and rungs:
        first = rungs[0]
        flips = [r for r in rungs if r['pick'] != first['pick']]
        last = rungs[-1]
        msg = (f"{shape}: ws0 pick {first['pick']} {first['pick_ms']:.4f} ms | "
               f"final pick {last['pick']} {last['pick_ms']:.4f} ms | ratio {first['pick_ms']/last['pick_ms']:.2f}x")
        if flips:
            f0 = flips[0]
            msg += f" | first flip at ws={f0['ws']} -> pick {f0['pick']} (ws_req {f0['pick_ws']})"
        else:
            msg += ' | NO FLIP'
        print(msg, flush=True)
for ln in open(p):
    ln = ln.strip()
    if ln.startswith('SHAPE'):
        flush()
        shape = ln[6:]
        rungs = []
    elif ln.startswith('{"ws"'):
        rungs.append(json.loads(ln))
    elif ln.startswith('{"mode":"wscurve_full"'):
        d = json.loads(ln)
        wsmap = {c[0]: c[1] for c in d['cands']}
        print(f"  full-table: pick-candidate ws_req: "
              f"final-pick {rungs[-1]['pick']} req {wsmap.get(rungs[-1]['pick'])}", flush=True)
flush()
print('DONE', flush=True)
