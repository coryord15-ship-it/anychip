import json, os
res = json.load(open(os.path.expanduser("~/battery-out/s5_5700b.json")))
print("bench ROCm1:", res['llama_bench_rocm1']['out'][-600:])
print("pow_med_w:", res['llama_bench_rocm1']['pow_med_w'],
      "sclk samples:", res['llama_bench_rocm1']['sclk_samples'][:20])
print("ppl ROCm1:", res['llama_ppl_rocm1']['out'][-350:])
