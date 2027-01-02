import os, re, statistics

BASE = r"D:\tools\llama-28867"
ROW = re.compile(r"FLASH_ATTN_EXT\(hsk=256,hsv=256,nh=4,nr23=\[6,1\],kv=(\d+),nb=(\d+),.*?type_K=(\w+),type_V=(\w+),.*?(\d+) runs - +([\d.]+) us/run")

def parse(fn):
    out = {}
    if not os.path.exists(fn):
        print("MISSING", fn)
        return out
    with open(fn, errors="replace") as f:
        for line in f:
            m = ROW.search(line)
            if m:
                kv, nb, tk, tv, nruns, us = int(m.group(1)), int(m.group(2)), m.group(3), m.group(4), int(m.group(5)), float(m.group(6))
                out[(kv, nb, tk)] = us
    return out

for tag in ("stock", "raised"):
    runs = [parse(os.path.join(BASE, f"bench-q8-{tag}-run{i}.txt")) for i in (1, 2, 3)]
    cold = parse(os.path.join(BASE, f"bench-q8-{tag}-cold.txt")) if tag == "stock" else {}
    keys = sorted(set().union(*[set(r.keys()) for r in runs]))
    print(f"===== {tag}: {len(keys)} custom cases =====")
    print("kv,nb,type_K | run1 run2 run3 | median | cold")
    for k in keys:
        vals = [r.get(k) for r in runs]
        med = statistics.median([v for v in vals if v is not None]) if any(v is not None for v in vals) else None
        print(k, vals, "MED", med, "COLD", cold.get(k))
print("PARSE DONE")
