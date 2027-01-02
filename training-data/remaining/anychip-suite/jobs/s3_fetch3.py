import os, sys
_VENV = os.path.expanduser("~/torch211-venv/bin/python")
if "torch211-venv" not in sys.executable and os.path.exists(_VENV):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)] + sys.argv[1:])
import json, subprocess
r = json.load(open(os.path.expanduser('~/battery-out/s3_c1.json')))
print("354:", json.dumps({k: r['i354'][k] for k in ('vulkan_vs_definition_mismatch','torch_gpu_vs_definition_mismatch')}), flush=True)
print("354 vk codes:", r['i354']['vulkan_codes'], flush=True)
print("354 def codes:", r['i354']['definition_codes'], flush=True)
print("354 torch codes:", r['i354']['torch_gpu_codes'], flush=True)
print("354 probes:", [round(p, 8) for p in r['i354']['probes']], flush=True)
print("1916:", json.dumps(r['i1916']), flush=True)
print("447:", json.dumps(r['i447']), flush=True)
print("547:", json.dumps(r['i547']), flush=True)
print("546:", json.dumps(r['i546']), "misalign:", json.dumps(r.get('i546_misalign')), "health:", json.dumps(r.get('post_misalign_health')), flush=True)
print("1754:", json.dumps(r['i1754']), flush=True)
print("1792:", json.dumps(r['i1792']), flush=True)
print("1860:", json.dumps(r['i1860']), flush=True)
print("1793 gemm top:", r['i1793_1700']['fp8_gemm']['top_ops'][:400], flush=True)
print("1793 coopmat:", {k: v['coopmat_mentions'] for k, v in r['i1793_1700'].items()}, flush=True)
print("compile fails:", json.dumps(r.get('shader_compile_fail', {})), flush=True)
# diagnose one 2048^3 run
p = subprocess.run("./vk_lab gemm gemm_nn.spv 2048 2048 2048 1 0 - 0 0 0",
                   shell=True, capture_output=True, text=True, timeout=180,
                   cwd=os.path.expanduser('~/battery-out/s3/c1work'))
print("2048 diag rc:", p.returncode, flush=True)
print("2048 diag out:", (p.stdout + p.stderr)[-800:], flush=True)
