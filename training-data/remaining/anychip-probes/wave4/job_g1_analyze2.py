import json, collections

rows = [json.loads(l) for l in open('~/wave4-results-g1/results.jsonl')]
bym = collections.defaultdict(list)
for r in rows: bym[r.get('mode')].append(r)
print("modes:", {k: len(v) for k, v in bym.items()}, flush=True)

print("\n== P17 proper series ==", flush=True)
m34 = [r for r in bym['34'] if 'pick_ms' in r]
def show(label, rs, dimkey):
    rs = sorted(rs, key=lambda r: r[dimkey])
    out = []
    prev = None
    for r in rs:
        note = ''
        if prev is not None and prev['pick_ms'] > 0:
            step = r['pick_ms'] / prev['pick_ms']
            if step >= 1.5: note = f' <== pick_ms step {step:.2f}x'
        out.append(f"{r[dimkey]}:{r['pick_ms']*1000:.1f}us/r{r.get('ratio',-1):.2f}{note}")
        prev = r
    print(label, ' '.join(out), flush=True)
show("M bf16 NN N128 K4096", [r for r in m34 if r['dtype']=='bf16' and r['layout']=='NN' and r['N']==128 and r['K']==4096], 'M')
show("M fp16 NN N128 K4096", [r for r in m34 if r['dtype']=='fp16' and r['layout']=='NN' and r['N']==128 and r['K']==4096], 'M')
show("K bf16 NT 128x128", [r for r in m34 if r['dtype']=='bf16' and r['layout']=='NT' and r['M']==128 and r['N']==128 and r['K']>1000 and r['K']<20000], 'K')
show("N bf16 TN M128 K4096", [r for r in m34 if r['dtype']=='bf16' and r['layout']=='TN' and r['M']==128 and r['K']==4096], 'N')

print("\n== all mode cmp rows (any phase) ==", flush=True)
for r in bym['cmp']:
    print(r['dtype'], r['layout'], f"{r['M']}x{r['N']}x{r['K']}", "idx", r.get('idx_a'), r.get('idx_b'),
          "bit_identical=", r.get('bit_identical'), "n_diff=", r.get('n_diff'), "/", r.get('n_elem'),
          "max_abs_diff=", r.get('max_abs_diff'), "found_a=", r.get('found_a'), "found_b=", r.get('found_b'), flush=True)
print("\n== cmpA/cmpB rel_l2 ==", flush=True)
for r in bym['cmpA'] + bym['cmpB']:
    print(r['mode'], r['dtype'], r['layout'], f"{r['M']}x{r['N']}x{r['K']}", "idx", r.get('idx'), "rel_l2=", r.get('rel_l2'), flush=True)
print("\n== bcmp rows ==", flush=True)
for r in bym['bcmp']: print(r, flush=True)
print("\n== bp rows ==", flush=True)
for r in bym['bp']:
    print("B=", r.get('B'), "pick=", r.get('index'), "hash=", r.get('hash'), r.get('error', ''), flush=True)
print("\n== mode 36 rows ==", flush=True)
for r in bym['36']:
    print(r['dtype'], r['layout'], f"{r['M']}x{r['N']}x{r['K']}", "patterns=", r.get('distinct_patterns'),
          "diffs=", r.get('diff_from_first'), "runs=", r.get('runs'), flush=True)
print("\n== mode 36c rows ==", flush=True)
for r in bym['36c']:
    print(r['dtype'], r['layout'], f"{r['M']}x{r['N']}x{r['K']}", "s1=", r.get('stream1_diff_runs'),
          "s2=", r.get('stream2_diff_runs'), "cross=", r.get('cross_diff_runs'), flush=True)
print("ANALYZE2_DONE", flush=True)
