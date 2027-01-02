import json, os
res = json.load(open(os.path.expanduser("~/battery-out/s5_1791.json")))
print("=== COOPMAT 9070 ===")
print(res.get('coopmat_9070'))
print("=== COOPMAT 5700 (tail) ===")
print((res.get('coopmat_5700') or '')[-800:])
