import json, os, subprocess
OUT = os.path.expanduser("~/battery-out")
MM = os.path.join(OUT, "s5", "mm")
res = json.load(open(os.path.join(OUT, 's5_mm.json')))
print("BUILD:", res.get('harness_build'))
print("LIBS:", res.get('libs'))
for dev in ("ROCm0", "Vulkan0", "CPU"):
    print(f"== {dev}:", str(res.get('harness_runs', {}).get(dev))[:300])
man = os.path.join(MM, "manifest_CPU.txt")
head = open(man).read().splitlines()[:1]
open(os.path.join(MM, "manifest_one.txt"), 'w').write("\n".join(head) + "\n")
r = subprocess.run(f"{MM}/ggml_mm_test CPU {MM}/manifest_one.txt",
                   shell=True, capture_output=True, text=True, timeout=120)
print("ONE-CASE rc:", r.returncode)
print((r.stdout + r.stderr)[:1500])
