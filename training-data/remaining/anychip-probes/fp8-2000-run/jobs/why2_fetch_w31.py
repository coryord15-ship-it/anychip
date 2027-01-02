import json, os, statistics as st
d = json.load(open(os.path.expanduser('~/fp8-2000-run-out/why2_w31w32.json')))
print('smi_card:', d['smi_card'], '| rocprof:', d['rocprof'][:120])
for arm in ('fp8_gemm', 'bf16_gemm', 'copy', 'shader_alu'):
    seg = d[arm]['samples']
    mk = [s['mclk_mhz'] for s in seg if s['mclk_mhz']]
    pw = [s['power_w'] for s in seg if s['power_w']]
    tj = [s['junc_c'] for s in seg if s['junc_c']]
    half = len(mk)//2
    print(f'{arm}: n={len(seg)} mclk first-half med {st.median(mk[:half])} second-half med {st.median(mk[half:])} max {max(mk)} | power med {st.median(pw)} | junc max {max(tj)} last {tj[-1]}')
print('DONE')
