# Live platform probe commands — owner rig

RX 9070 XT (gfx1201), RX 5700 XT (gfx1010), Ryzen 9 9900X3D.
These commands are the owner's / Joe's step. CI has no GPU, no NVMe,
and may have no hwmon. A missing tool or device is a recorded wall.
Do not paste fixture numbers into live records.

The ASRock RX 9070 XT Taichi uses a 12V-2x6 connector. Power-transient
rows are relevant to connector stress only when the sensor update
interval recorded by the probe is itself millisecond-scale.

On the owner's Windows driver, ADL PMLog power was not exposed on the
9070 XT. The Linux live run records whichever hwmon power nodes exist
(`power1_average`, `power1_input`).

Identify devices first:

```bash
anychip detect
lspci -vv | sed -n '/VGA\|Display\|Non-Volatile\|USB4\|Thunderbolt/,+20p'
ls /sys/class/hwmon
```

Then run one family, or all six:

```bash
python3 -m platform_probes live --family pcie_dma --device gfx1201 --out probes/records
python3 -m platform_probes live --family nvme_usb4 --device gfx1201 --out probes/records
python3 -m platform_probes live --family power_transients --device gfx1201 --out probes/records
python3 -m platform_probes live --family thermals --device gfx1201 --out probes/records
python3 -m platform_probes live --family error_recovery --device gfx1201 --out probes/records
python3 -m platform_probes live --family perf_per_watt --device gfx1201 --out probes/records
python3 -m platform_probes live --family all --device gfx1201 --out probes/records
```

Equivalent: `anychip platform-probes live --family all --device gfx1201 --out probes/records`

5700 XT: `--device gfx1010`. Host/CPU card: `--device 9900x3d`.

CI / GPU-less smoke (host census, not an owner-rig measurement):

```bash
python3 -m platform_probes smoke --out /tmp/platform-smoke
python3 battery_scheduler.py --dry-run --catalog platform-probes --out /tmp/platform-dry
```

## PCIe / DMA

Link gen/width from sysfs (`current_link_speed`, `current_link_width`)
and `lspci -vv` (`LnkSta` / `LnkCap`). DMA copies need HIP:

```bash
cat /sys/bus/pci/devices/*/current_link_speed
cat /sys/bus/pci/devices/*/current_link_width
hipcc platform_probes/live/pcie_dma.hip -o /tmp/pcie_dma && /tmp/pcie_dma
```

Pinned vs pageable host memory, H2D and D2H, plus 4 KiB latency.
Theoretical PCIe payload bandwidth is labelled theoretical and is not
mixed with measured DMA.

## NVMe and USB4

fio is used only in read-only / temp-file mode. The default live path
creates a temporary file and runs `fio --readonly --rw=read`. Raw
`/dev/nvme*` writes are refused.

```bash
fio --name=anychip-read --filename=/tmp/anychip-fio.bin --readonly \
    --rw=read --bs=1M --size=64M --direct=1 --output-format=json
ls /sys/block
ls /sys/bus/thunderbolt/devices
```

USB4 throughput stays UNVERIFIED / wall when no USB4 or Thunderbolt
device is present.

## Power transients

```bash
# list power nodes; record the real update interval
for n in /sys/class/hwmon/hwmon*; do
  echo "== $n $(cat $n/name 2>/dev/null)"
  ls $n/power* $n/temp* 2>/dev/null
done
python3 -m platform_probes live --family power_transients --device gfx1201
```

The harness polls the chosen sensor and records the observed update
interval. If the value does not change at millisecond scale, the
record says so and does **not** claim ms-scale sampling. Idle draw
and ramp need a same-session load; without that load those fields
stay UNVERIFIED.

## Thermals

```bash
for n in /sys/class/hwmon/hwmon*; do
  echo "== $n $(cat $n/name 2>/dev/null)"
  grep -H . $n/temp*_label $n/temp*_input 2>/dev/null
done
cat /sys/class/drm/card*/device/gpu_busy_percent
cat /sys/class/drm/card*/device/pp_dpm_sclk
```

Edge, junction/hotspot, and memory temperatures are taken from
labelled hwmon nodes. Unlabelled sensors are not assigned a role.
Throttle onset needs a load that raises temperature; without those
samples the throttle row stays UNVERIFIED.

## Error and recovery

Default path is non-destructive: RAS/reset sysfs census plus a search
for an existing hang repro.

```bash
python3 -m platform_probes live --family error_recovery --device gfx1201
hipcc platform_probes/live/recovery_check.hip -o /tmp/recovery_check && /tmp/recovery_check
```

`grep` of this tree found **no** `hipMemcpy2DAsync` hang repro. If one
is added later, the recovery family will pick it up by search.

Destructive / hang tests are **opt-in and default off**:

```bash
# WARNING: can hang the GPU, trigger a driver reset, or require a reboot
# Phase 14: a human must first run `anychip confirm --action destructive`
# on the local terminal and pass the one-time --confirm-token.
python3 -m platform_probes live --family error_recovery --device gfx1201 \
    --allow-destructive --confirm-token <code>
```

## Performance per watt

```bash
python3 -m platform_probes live --family perf_per_watt --device gfx1201 --out probes/records
anychip report gfx1201 --format both --out reports
```

The report card compute table gains a Perf/W column. A value is filled
only when both the format throughput and a same-kind power reading
exist. Otherwise the cell is UNVERIFIED. The Dec 26 Windows PMLog
record left 9070 XT power unmeasured; that is not treated as zero.
