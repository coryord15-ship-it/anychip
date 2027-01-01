# Phase 11 AI boxes — live commands

CI has no Strix Halo, DGX Spark, or Apple Silicon box. These commands
are the owner step. Dry-run and fixture harnesses invent no
measurements. Every row stays UNVERIFIED until a live run. BLOCKED is
not a status. Kernel-bench TF/TOPS stay separate from real-generation
tok/s.

Cory's Strix Halo becomes the first in-house box once bought.

## Catalog, harness, scheduler, report

```bash
anychip ai-boxes list
python3 -m ai_boxes list
python3 -m ai_boxes harness --family all --box strix-halo
python3 -m ai_boxes harness --family all --box dgx-spark
python3 -m ai_boxes harness --family all --box apple-m4-max
python3 -m ai_boxes report --box all --out /tmp/ai-box-cards
python3 battery_scheduler.py --dry-run --catalog ai-boxes --plan-only --out /tmp/aibox-plan
python3 battery_scheduler.py --dry-run --catalog ai-boxes --out /tmp/aibox-dry --seed 1
anychip inventory --class soc-unified --fixtures tests/fixtures/inventory/strix-halo.json
anychip inventory --system --dry-run --fixtures tests/fixtures/inventory/apple-silicon.json
```

Fixture files under `tests/fixtures/ai_boxes/` and adapter fixtures
are labelled FIXTURE DATA.

## Community path (Phase 10 signing)

```bash
anychip ai-boxes community
anychip export --sign --device gfx1151 --sku strix-halo --out submissions/strix-halo.json
anychip verify submissions/strix-halo.json
python3 matrix-repo-template/build_matrix.py --fixtures --out /tmp/matrix-site
```

Do not paste fixture numbers into a live submission. Post nothing
upstream.

## Strix Halo (ROCm + Vulkan)

Identify with the Phase 1 adapters, then run each family.

```bash
anychip detect --adapter rocm
anychip detect --adapter vulkan
anychip inventory --class soc-unified
rocminfo | head
vulkaninfo --summary
python3 -m ai_boxes live --family unified_memory --box strix-halo --out probes/records
python3 -m ai_boxes live --family bandwidth_roofline --box strix-halo --out probes/records
python3 -m ai_boxes live --family prefill_vs_decode --box strix-halo --out probes/records
python3 -m ai_boxes live --family long_context_falloff --box strix-halo --out probes/records
python3 -m ai_boxes live --family backend_shootout --box strix-halo --out probes/records
python3 -m ai_boxes live --family npu_reality --box strix-halo --out probes/records
python3 -m ai_boxes live --family native_vs_emulated_formats --box strix-halo --out probes/records
python3 -m ai_boxes live --family small_chassis_thermals --box strix-halo --out probes/records
python3 -m ai_boxes live --family two_box_clustering --box strix-halo --out probes/records
python3 -m ai_boxes live --family sharing_the_box --box strix-halo --out probes/records
python3 -m ai_boxes live --family perf_per_watt_idle --box strix-halo --out probes/records
python3 -m ai_boxes live --family non_chat_workloads --box strix-halo --out probes/records
python3 -m ai_boxes live --family all --box strix-halo --out probes/records
```

Unified memory: read BIOS / Variable Graphics Memory split and the
GTT limit (`mem_info_gtt_total`, `mem_info_vram_total`). Record
GPU-usable bytes vs advertised. Then load the largest model that
actually fits.

Bandwidth: measure STREAM-like device bandwidth, compare with the
claimed 256 GB/s, and report decode tok/s as a percent of the
bandwidth bound. Reuse `dtype_matrix.strix_halo`. Keep any kernel
TF/TOPS in a separate column.

Backend shootout: ROCm vs Vulkan. Record wrong-kernel-pick findings
the same way as the 9070 XT registry.

NPU: AMD XDNA 2 (`amdxdna`). What runs, and whether shipping apps
use it.

Formats: reuse the Phase 13 dtype matrix (`--catalog dtype-matrix`)
for FP16, BF16, FP8, INT8, INT4 native vs emulated.

Thermals: 30-minute sustained runs at each power mode; record
throttle onset.

Clustering: two boxes over USB4 or Ethernet; pipeline vs tensor
split; scaling efficiency.

## DGX Spark (CUDA)

```bash
anychip detect --adapter cuda
nvidia-smi
nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv
python3 -m ai_boxes live --family unified_memory --box dgx-spark --out probes/records
python3 -m ai_boxes live --family bandwidth_roofline --box dgx-spark --out probes/records
python3 -m ai_boxes live --family prefill_vs_decode --box dgx-spark --out probes/records
python3 -m ai_boxes live --family long_context_falloff --box dgx-spark --out probes/records
python3 -m ai_boxes live --family backend_shootout --box dgx-spark --out probes/records
python3 -m ai_boxes live --family npu_reality --box dgx-spark --out probes/records
python3 -m ai_boxes live --family native_vs_emulated_formats --box dgx-spark --out probes/records
python3 -m ai_boxes live --family small_chassis_thermals --box dgx-spark --out probes/records
python3 -m ai_boxes live --family two_box_clustering --box dgx-spark --out probes/records
python3 -m ai_boxes live --family sharing_the_box --box dgx-spark --out probes/records
python3 -m ai_boxes live --family perf_per_watt_idle --box dgx-spark --out probes/records
python3 -m ai_boxes live --family non_chat_workloads --box dgx-spark --out probes/records
python3 -m ai_boxes live --family all --box dgx-spark --out probes/records
```

Backend shootout on Spark is CUDA (the published stack). Clustering
uses ConnectX-7 or 10 GbE. Thermals: `nvidia-smi -q -d PERFORMANCE`
for SW/HW thermal slowdown. NPU reality check records the wall that
DGX Spark publishes no discrete NPU.

## Apple Silicon / Mac (Metal)

```bash
anychip detect --adapter metal
anychip ids collect --platform apple
sysctl hw.model machdep.cpu.brand_string
system_profiler SPHardwareDataType SPDisplaysDataType -json
ioreg -l -w 0 | grep -E 'gpu-core-count|ANE|Neural'
sudo powermetrics -n 1 --samplers cpu_power,gpu_power,ane_power,thermal
python3 -c "import mlx.core as mx; print(mx.default_device())"
python3 -m ai_boxes live --family unified_memory --box apple-m4-max --out probes/records
python3 -m ai_boxes live --family bandwidth_roofline --box apple-m4-max --out probes/records
python3 -m ai_boxes live --family prefill_vs_decode --box apple-m4-max --out probes/records
python3 -m ai_boxes live --family long_context_falloff --box apple-m4-max --out probes/records
python3 -m ai_boxes live --family backend_shootout --box apple-m4-max --out probes/records
python3 -m ai_boxes live --family npu_reality --box apple-m4-max --out probes/records
python3 -m ai_boxes live --family native_vs_emulated_formats --box apple-m4-max --out probes/records
python3 -m ai_boxes live --family small_chassis_thermals --box apple-m4-max --out probes/records
python3 -m ai_boxes live --family two_box_clustering --box apple-m4-max --out probes/records
python3 -m ai_boxes live --family sharing_the_box --box apple-m4-max --out probes/records
python3 -m ai_boxes live --family perf_per_watt_idle --box apple-m4-max --out probes/records
python3 -m ai_boxes live --family non_chat_workloads --box apple-m4-max --out probes/records
python3 -m ai_boxes live --family all --box apple-m4-max --out probes/records
```

Unified memory: read the macOS wired-memory limit
(`sysctl iogpu.wired_limit_mb` where present) and the largest model
that actually loads. Identity keys: `hw.model`, chip brand, IORegistry
GPU cores / ANE, Metal GPU family.

Backend shootout: MLX vs llama.cpp Metal. Record wrong-kernel-pick
findings. NPU: Apple Neural Engine — what runs, and whether shipping
apps use it.

Clustering: Thunderbolt or Ethernet.

## Report cards

```bash
anychip report strix-halo --format both --out /tmp/cards
anychip report dgx-spark --format both --out /tmp/cards
anychip report apple-m4-max --format both --out /tmp/cards
anychip report --system --inventory-fixtures tests/fixtures/inventory/strix-halo.json --out /tmp/system-halo
```
