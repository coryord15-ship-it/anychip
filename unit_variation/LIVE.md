# Live Phase 9 commands — owner rig

RX 9070 XT (gfx1201), RX 5700 XT (gfx1010), Ryzen 9 9900X3D.
These commands are the owner's / Joe's step. CI has no owner GPU.
A missing tool or sensor is a recorded wall. Do not paste fixture
numbers into live records.

**Read-only.** No unlocking, flashing, register writes, or
voltage/clock changes. Do not run `rocm-smi --set*` or write
`pp_dpm_*` / `pp_od_clk_voltage`.

Owner standing rule: for any chip, a function it lacks natively gets
an emulation path (probe, test, build, emulate), packaged through the
Phase 4 fix-pack system for the relevant upstream repo. Nothing posts
without owner approval. If a census or sensor path is missing, record
a wall and use a fallback reader when a legitimate read-only
alternative exists.

## Expected 9070 XT census

Owner expectation: **full Navi 48, 64 CUs**. Live confirmation is the
owner's step. `specs/rx-9070-xt.json` claims 64 Compute Units from
AMD's product page and leaves `navi_codename` null.

## Identify, then census (read-only)

```bash
anychip detect
rocminfo | grep -E 'Name:|Marketing Name:|Compute Unit:|SIMDs per CU:|Shader Engines:|Shader Arrs'
ls /sys/class/kfd/kfd/topology/nodes
for n in /sys/class/kfd/kfd/topology/nodes/*; do echo "== $n"; cat $n/properties; done
for c in /sys/class/drm/card[0-9]*; do echo "== $c"; cat $c/device/vbios_version $c/device/unique_id 2>/dev/null; done
vulkaninfo | grep -E 'shaderEngineCount|shaderArraysPerEngineCount|computeUnitsPerShaderArray|simdPerComputeUnit'
```

`unique_id` is hashed to `serial_hash` before any record is written.
Raw serials and unique ids are never stored.

5700 XT uses the same readers with `--device gfx1010`.

CPU / 9900X3D:

```bash
grep -E 'processor|physical id|core id|cpu cores' /proc/cpuinfo
cat /sys/devices/system/cpu/present /sys/devices/system/cpu/online /sys/devices/system/cpu/possible
for c in /sys/devices/system/cpu/cpu[0-9]*; do echo -n "$c L3 "; cat $c/cache/index3/shared_cpu_list $c/cache/index3/size 2>/dev/null; echo; done
```

## Multi-sample sensors (read-only)

Clock from the current `pp_dpm_sclk` line (the `*` entry). Voltage
from hwmon `in*_input` when present. Leakage proxy is power at that
observed clock and voltage (`power1_average` or `power1_input`).
Throughput comes from a same-session measurement the owner records;
this census does not invent one.

```bash
cat /sys/class/drm/card*/device/pp_dpm_sclk
for n in /sys/class/hwmon/hwmon*; do echo "== $n $(cat $n/name 2>/dev/null)"; ls $n/in*_input $n/power* 2>/dev/null; done
```

## Suite commands

```bash
python3 -m unit_variation census --device gfx1201
python3 -m unit_variation live --device gfx1201 --out samples/records
python3 -m unit_variation live --device gfx1010 --out samples/records
python3 -m unit_variation live --device 9900x3d --out samples/records
python3 -m unit_variation stats --device gfx1201
anychip census --device gfx1201
anychip samples live --device gfx1201 --out samples/records
anychip report gfx1201 --format both --out reports
```

CI / GPU-less smoke (host census, not an owner-rig measurement):

```bash
python3 -m unit_variation smoke --device gfx1201 --out /tmp/phase9-smoke
python3 -m unit_variation census --fixture tests/fixtures/unit_variation/census-gfx1201.json
```

Fallback order for GPU CUs: rocminfo, KFD topology, Vulkan shader-core
properties. DRM sysfs supplies VBIOS and a hashed unique id. If every
CU reader walls, the record says so and names a Phase 4 fix-pack draft
as the next packaging step — still not posted.
