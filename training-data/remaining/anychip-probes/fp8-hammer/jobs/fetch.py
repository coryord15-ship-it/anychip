import sys, os
# usage via job name args not available; edit constants before submit
PATH = os.path.expanduser("~/fp8-hammer/results/f1.jsonl")
A, B = 0, 100
lines = open(PATH).read().splitlines()
print(f"TOTAL {len(lines)}", flush=True)
for ln in lines[A:B]:
    print(ln, flush=True)
print(f"CHUNK {A} {B} DONE", flush=True)
