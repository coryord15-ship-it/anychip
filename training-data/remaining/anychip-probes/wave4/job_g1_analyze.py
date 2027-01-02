import json, collections

rows = [json.loads(l) for l in open('~/wave4-results-g1/results.jsonl')]
by = collections.defaultdict(list)
for r in rows: by[r.get('phase')].append(r)
print("phases:", {k: len(v) for k, v in by.items()}, flush=True)

# ---- p17 cliffs: group by (dtype, layout, swept dim) using shape identity ----
print("\n== P17 series (pick_ms / ratio) ==", flush=True)
def series(keyfn, label):
    groups = collections.defaultdict(list)
    for r in by['p17']:
        if 'pick_ms' in r: groups[keyfn(r)].append(r)
    for g, rs in sorted(groups.items(), key=lambda kv: str(kv[0])):
        rs.sort(key=lambda r: r['M'] + r['N'] + r['K'])
        pts = []
        prev = None
        for r in rs:
            dim = r['M'] if g[2] == 'M' else (r['K'] if g[2] == 'K' else r['N'])
            flag = ''
            if prev and prev[1] > 0 and r['pick_ms'] / prev[1] >= 1.5 and r['pick_ms'] > prev[1] * 1.5:
                flag = ' <== CLIFF vs prev dim'
            pts.append(f"{dim}:{r['pick_ms']:.3f}ms/r{r.get('ratio', -1):.2f}{flag}")
            prev = (dim, r['pick_ms'])
        print(label, g, ' '.join(pts), flush=True)
series(lambda r: (r['dtype'], r['layout'], 'M'), 'Msweep')
series(lambda r: (r['dtype'], r['layout'], 'K'), 'Ksweep')
series(lambda r: (r['dtype'], r['layout'], 'N'), 'Nsweep')

print("\n== P18 orientation (pick_ms per layout, same logical shape) ==", flush=True)
g18 = collections.defaultdict(dict)
for r in by['p18']:
    if 'pick_ms' in r: g18[(r['dtype'], r['M'], r['N'], r['K'])][r['layout']] = (r['pick_ms'], r.get('ratio'))
for k, v in sorted(g18.items()):
    best = min(v.items(), key=lambda kv: kv[1][0])
    worst = max(v.items(), key=lambda kv: kv[1][0])
    print(k, {lay: f"{ms:.3f}ms(r{ra:.2f})" for lay, (ms, ra) in sorted(v.items())},
          f"best={best[0]} worst/best={worst[1][0]/best[1][0]:.2f}x", flush=True)
print("\n== P18p padded LD (pick_ms / ratio) ==", flush=True)
for r in by['p18p']:
    print(r['dtype'], r['layout'], f"{r['M']}x{r['N']}x{r['K']}", "pad", r.get('pad'),
          f"pick_ms={r.get('pick_ms')} ratio={r.get('ratio')}", flush=True)

print("\n== P46 neighbourhood ==", flush=True)
rec = {2: 0, 3: 0, 5: 0, 8: 0, 16: 0}; tot = 0; gaps = 0
dist = []
for r in by['p46']:
    cs = r.get('candidates') or []
    if not cs or 'pick_ms' not in r: continue
    tot += 1
    pick_ms = r['pick_ms']; best_ms = r['best_ms']
    if r.get('ratio', 1) >= 1.5: gaps += 1
    ranked = sorted(cs, key=lambda c: c['ms'])
    best_rank = [c['index'] for c in ranked].index(r['best_index']) + 1
    dist.append((r['best_index'] - r['pick_index'], best_rank, r.get('ratio', 1),
                 r['dtype'], r['layout'], r['M'], r['N'], r['K']))
    for W in rec:
        win = min(c['ms'] for c in cs[:W])
        if best_ms > 0 and win <= best_ms * 1.05: rec[W] += 1
print(f"shapes={tot} with_pick_gap>=1.5x={gaps}", flush=True)
print("window recovery (best within 5% using only first W returned candidates):", rec, flush=True)
print("index distance pick->best (dist, timerank, ratio, shape):", flush=True)
for d in sorted(dist, key=lambda x: -x[2])[:20]: print("  ", d, flush=True)

print("\n== P48 workspace cmp ==", flush=True)
for r in by['p48cmp']:
    if r.get('mode') == 'cmp':
        print(r['dtype'], r['layout'], f"{r['M']}x{r['N']}x{r['K']}", "idx", r.get('idx_a'), r.get('idx_b'),
              "bit_identical=", r.get('bit_identical'), "n_diff=", r.get('n_diff'), "/", r.get('n_elem'),
              "max_abs_diff=", r.get('max_abs_diff'), r.get('error', ''), flush=True)
    elif r.get('mode') in ('cmpA', 'cmpB'):
        print("   ", r['mode'], "idx", r.get('idx'), "rel_l2=", r.get('rel_l2'), flush=True)
print("\n== P48 batch ==", flush=True)
for r in by['p48b']: print(r, flush=True)
for r in by['p48bp']: print("bp B=", r.get('B'), "pick=", r.get('index'), r.get('error', ''), flush=True)

print("\n== P3 determinism ==", flush=True)
for r in by['p3rep']:
    print("rep", r['dtype'], r['layout'], f"{r['M']}x{r['N']}x{r['K']}", "patterns=", r.get('distinct_patterns'),
          "diffs=", r.get('diff_from_first'), r.get('error', ''), flush=True)
for r in by['p3conc']:
    print("conc", r['dtype'], r['layout'], f"{r['M']}x{r['N']}x{r['K']}", "s1=", r.get('stream1_diff_runs'),
          "s2=", r.get('stream2_diff_runs'), "cross=", r.get('cross_diff_runs'), r.get('error', ''), flush=True)
hh = collections.defaultdict(dict)
for r in by['p3hash']:
    hh[(r['dtype'], r['layout'], r['M'], r['N'], r['K'])][(r['stack'], r['process_rep'])] = (r.get('out_hash'), r.get('pick_index'))
for k, v in sorted(hh.items()):
    print("hash", k, v, flush=True)

print("\n== P27 sentinel ==", flush=True)
for sname in ('system', 'base2', 'pr2'):
    rs = [r for r in by['p27'] if r.get('stack') == sname]
    have_old = sum(1 for r in rs if r.get('wave3_picks'))
    same = sum(1 for r in rs if r.get('same_as_wave3'))
    flips = sum(1 for r in rs if r.get('flip'))
    print(sname, "rows=", len(rs), "with_wave3_record=", have_old, "same_as_wave3=", same, "flip_shapes=", flips, flush=True)
diffs = [r for r in by['p27'] if r.get('wave3_picks') and not r.get('same_as_wave3')]
for r in diffs[:20]:
    print("  DIFF", r.get('stack'), r['dtype'], r['layout'], f"{r['M']}x{r['N']}x{r['K']}",
          "wave3=", r.get('wave3_picks'), "now=", tuple(p['index'] for p in r.get('picks', [])), flush=True)

print("\n== P2 peak ==", flush=True)
for r in by['p2peak']:
    print(r['dtype'], f"{r['M']}x{r['N']}x{r['K']}", "pick_tf=", r.get('pick_tflops'), "best_tf=", r.get('best_tflops'),
          "ratio=", r.get('ratio'), flush=True)
print("ANALYZE_DONE", flush=True)
