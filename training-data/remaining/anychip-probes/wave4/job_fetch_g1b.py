import json, collections
try:
    rows = [json.loads(l) for l in open('~/wave4-results-g1b/results.jsonl')]
except Exception as e:
    print("ERR", e); rows = []
bym = collections.Counter(r.get('mode') for r in rows)
print("rows:", len(rows), dict(bym), flush=True)
for r in rows:
    if r.get('mode') in ('cmp', 'cmpr', 'bp', '36', '36c', 'note', '37'):
        print({k: r.get(k) for k in ('mode','dtype','layout','M','N','K','idx_a','idx_b','bit_identical','n_diff','B','index','distinct_patterns','diff_from_first','stream1_diff_runs','stream2_diff_runs','cross_diff_runs','unique_picks','error') if k in r}, flush=True)
print("FETCH_DONE", flush=True)
