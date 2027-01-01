# Live GPU probe commands — RX 9070 XT (gfx1201)

These commands are the owner's / Joe's step. CI has no GPU. A missing
tool or device is a recorded wall. Do not paste fixture numbers into
live records.

Identify the card first (Phase 1 Vulkan adapter):

```bash
anychip detect --adapter vulkan
vulkaninfo --summary
```

Then run one family, or all six:

```bash
python3 -m gpu_probes live --family graphics_pipeline --device gfx1201 --out probes/records
python3 -m gpu_probes live --family frame_time --device gfx1201 --out probes/records
python3 -m gpu_probes live --family ray_tracing --device gfx1201 --out probes/records
python3 -m gpu_probes live --family video_codec --device gfx1201 --out probes/records
python3 -m gpu_probes live --family fp64_math --device gfx1201 --out probes/records
python3 -m gpu_probes live --family memory_model --device gfx1201 --out probes/records
python3 -m gpu_probes live --family all --device gfx1201 --out probes/records
```

Equivalent: `anychip gpu-probes live --family all --device gfx1201 --out probes/records`

## Graphics pipeline (Vulkan)

Uses `adapters.vulkan` plus vulkaninfo. Compile the host probe when
the Vulkan loader and headers are present:

```bash
gcc -O2 gpu_probes/live/vk_graphics_probe.c -lvulkan \
    -o gpu_probes/live/vk_graphics_probe
RADV_DEBUG=shaderstats ./gpu_probes/live/vk_graphics_probe --device 0
```

Shader-compiler quality (ISA size, VGPR, spills) is parsed from
`RADV_DEBUG=shaderstats` lines. Texture-filter samples are scored
against a CPU reference pair list when the probe writes them.

## Frame-time consistency

Percentiles are nearest-rank p50 / p99 / p99.9. Averages are not the
score. Causes: shader compile (first submit), paging, clock change,
steady.

```bash
gcc -O2 gpu_probes/live/vk_frame_time.c -lvulkan \
    -o gpu_probes/live/vk_frame_time
./gpu_probes/live/vk_frame_time --device 0 --frames 1000
```

Paging: rerun after forcing a working set larger than VRAM (document
the allocation in the record `shape`). Clock change: sample
`rocm-smi` clocks across the same submit loop.

## Ray tracing by scene type

```bash
gcc -O2 gpu_probes/live/vk_ray_tracing.c -lvulkan \
    -o gpu_probes/live/vk_ray_tracing
./gpu_probes/live/vk_ray_tracing --device 0
vulkaninfo | grep -E 'rayTracing|accelerationStructure|VK_KHR_ray'
```

Scene types: primary, shadow, reflection, path. Hardware RT rows stay
empty (UNVERIFIED) until a bound RT pipeline dispatch writes MRay/s.
A software ray loop is not entered on those rows.

## Video encode/decode

Linux path: `vainfo` and ffmpeg VAAPI / Vulkan Video. Windows AMF is
noted and left unmeasured on this Linux probe.

```bash
vainfo
ffmpeg -hide_banner -hwaccels
ffmpeg -hide_banner -encoders
ffmpeg -hide_banner -decoders
```

Hardware vs claimed: a codec is hardware only when vainfo lists the
VAAPI entrypoint or ffmpeg lists a `*_vaapi` / `*_vulkan` codec.
Software decode/encode is `no` for the hardware row.

Fixed-bitrate quality (VMAF / PSNR when those filters exist):

```bash
ffmpeg -vaapi_device /dev/dri/renderD128 -f lavfi \
  -i testsrc=size=1920x1080:rate=30:duration=2 \
  -vf 'format=nv12,hwupload' -c:v hevc_vaapi -b:v 8M /tmp/hevc8m.mp4
ffmpeg -vaapi_device /dev/dri/renderD128 -f lavfi \
  -i testsrc=size=1920x1080:rate=30:duration=2 \
  -vf 'format=nv12,hwupload' -c:v av1_vaapi -b:v 8M /tmp/av18m.mp4
ffmpeg -i /tmp/hevc8m.mp4 -i ref.mkv -lavfi libvmaf -f null -
ffmpeg -i /tmp/hevc8m.mp4 -i ref.mkv -lavfi psnr -f null -
```

Windows AMF (noted, not this Linux run):

```text
ffmpeg -c:v h264_amf / hevc_amf / av1_amf
```

## FP64 / scientific math

Kernel microbenchmark. Not mixed with the library GEMM FP64 row.

```bash
hipcc --offload-arch=gfx1201 gpu_probes/live/fp64_math.hip -o /tmp/fp64_math
/tmp/fp64_math
```

ULP error is binary64 distance of device `div` / `sqrt` / `sin` vs
the CPU reference printed beside each sample.

## Memory-model litmus

```bash
hipcc --offload-arch=gfx1201 gpu_probes/live/memory_litmus.hip \
    -o /tmp/memory_litmus
/tmp/memory_litmus
```

Tests: message passing (MP), store buffer (SB), IRIW, atomic-add
coherence. Forbidden outcome counts are results.

## After the live run

```bash
anychip report gfx1201 --format both --out reports
```

Rows with no live field stay UNVERIFIED. Fixture files under
`tests/fixtures/gpu_probes/` are labelled FIXTURE DATA and are not
copied onto the report card.
