import os
CONFIG = __CFG__
OUT = r"D:\our-exl3\doors\grade-door3"
for label in ("door3-shadow", "q4km"):
    p = os.path.join(OUT, f"ppl-{label}.log")
    print(f"===== ppl-{label}.log exists={os.path.exists(p)} =====", flush=True)
    if os.path.exists(p):
        print(open(p, encoding="utf-8", errors="replace").read(), flush=True)
print("=== PPL PROBE DONE (status=done) ===", flush=True)
