import os
p = os.path.expanduser('~/wave4-results-s1b/results.jsonl')
for l in open(p):
    print(l.rstrip()[:1500], flush=True)
print("FETCH_DONE", flush=True)
