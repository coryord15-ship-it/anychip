# amd/cpu-igpu-9900

Identity for this chip folder. chip-id is a hardware ID, never a marketing name.

- Vendor: `amd`
- chip-id: `cpu-igpu-9900`
- Adapter name (not the chip-id): `CPU+iGPU combo (pair profile)`
- Arch: `cpu+igpu9900`
- PCI: `0000:0c:00.0`
- PCI vendor:device: `None`
- Owner unit id: `cpu:package:0+pci:0000:0c:00.0`
- Legacy profile path: `profiles/cpu+igpu9900.json`

## How identified

combo profile measured as its own device; not a substitute for the CPU or iGPU folders

Provenance: committed profiles, `upstream.lock.json`, `ids/known-devices.json`,
and inventory PCI addresses from the owner-rig fixture.
