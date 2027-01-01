# CPU probes (Phase 7)

C/asm microbenchmarks plus the Python harness in `cpu_probe.py`.

Smoke mode is the CI path. Live measurements on the Ryzen 9 9900X3D
are the owner's step. Numbers from smoke or from a non-9900X3D host
are not 9900X3D measurements.

## Linux (owner rig)

```bash
python3 cpu_probe.py --smoke --out /tmp/cpu-smoke
python3 cpu_probe.py --live --out /tmp/cpu-live-9900x3d
# after a live 9900X3D run, copy the record into the repo profile:
# cp /tmp/cpu-live-9900x3d/cpu-probes.json profiles/cpu-probes-9900x3d.json
python3 gen_llvm_znver5_sched.py --from profiles/cpu-probes-9900x3d.json
anychip report 9900x3d --format both --out reports
python3 battery_scheduler.py --cpu-probes --out /tmp/cpu-probe-battery
```

Mitigation cost compare (two recorded runs, e.g. default mitigations
then a reboot with a different cmdline — owner step):

```bash
python3 cpu_probe.py --compare-mitigations run-a/cpu-probes.json run-b/cpu-probes.json
```

## Windows limits

- `/sys/devices/system/cpu/vulnerabilities` is unread; mitigation
  state is a recorded wall.
- CCD topology from L3 `shared_cpu_list` / `size` is unread.
- `scaling_cur_freq` clock samples are unread.
- `c2c_lat` and `mitigation_cost` record a wall on Windows.
- Pinning uses `SetThreadAffinityMask` where the C probes run.

Use the Linux path on the owner rig for the full Phase 7 battery.
